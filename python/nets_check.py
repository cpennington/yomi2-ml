"""Hub vs PyTorch: the same rows through the hub's C# network (Hub.forward, src/Yomi.Headless/Gpu.cs) and
nets.Net, for a checkpoint as a plain MLP and with each optional part (move-feature head, character adapters, both),
the parts given random weights where the checkpoint has none, so each is exercised. Logits and the value must agree.
Replaces act_head_check.py and char_adapter_check.py. Run it after any change to nets.py or the hub's network.

  python python/nets_check.py --init R.pt [--rows 512]      (YOMI_EXE picks the engine, as everywhere)
"""
import argparse, os, struct, sys, tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import Net, load_sd, is_ln, shape_of, net_kwargs, widen_ln
from hub import Hub


def rows(NF, n, seed=0):
    """Random rows shaped like the encoder's: one character and one gem per player (the slots the move-feature
    head and the adapters read), then ~3% of the other inputs on."""
    from char_adapter import keys
    nc, ng = keys()
    rng = np.random.default_rng(seed)
    x = np.zeros((n, NF), np.float32); r = np.arange(n)
    x[r, rng.integers(0, nc, n)] = 1; x[r, nc + rng.integers(0, nc, n)] = 1
    x[r, 2 * nc + rng.integers(0, ng, n)] = 1; x[r, 2 * nc + ng + rng.integers(0, ng, n)] = 1
    o = 2 * nc + 2 * ng
    on = rng.random((n, NF - o)) < 0.03; x[:, o:][on] = rng.random(on.sum()).astype(np.float32)
    return x


def check(hub, net, x, d, tol=1e-3):
    n, NF = x.shape; NA = net.pi.out_features
    rowptr = np.concatenate([[0], np.cumsum((x != 0).sum(1))]).astype(np.int32)
    cols = np.nonzero(x)[1].astype(np.int32); vals = x[x != 0].astype(np.float32)
    inp, out = os.path.join(d, "in.bin"), os.path.join(d, "out.bin")
    with open(inp, "wb") as f:
        f.write(struct.pack("<ii", n, NF)); f.write(rowptr.tobytes()); f.write(cols.tobytes()); f.write(vals.tobytes())
    hub.forward(net.state_dict(), inp, out)
    g = np.fromfile(out, "<f4").reshape(n, NA + 1)
    with torch.no_grad():
        xt = torch.from_numpy(x)
        logits, _ = net(xt, torch.ones(n, NA, dtype=torch.bool))
        v = net.v(net.last_h).squeeze(-1)   # the hub returns the value before tanh
    el = np.abs(g[:, :NA] - logits.numpy()).max(); ev = np.abs(g[:, NA] - v.numpy()).max()
    return el, ev, el < tol and ev < tol, logits.numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--init", required=True); ap.add_argument("--rows", type=int, default=512)
    a = ap.parse_args()
    hub = Hub(); NF, NA = hub.F, hub.A
    sd = {k: v for k, v in load_sd(a.init, NF, "cpu").items() if not k.startswith("bel.")}
    hidden, layers, _, _ = shape_of(sd)
    x = rows(NF, a.rows); d = tempfile.mkdtemp(); ok = True; base = None
    try:
        for ln, act, ad in [(False, a_, d_) for a_, d_ in ((False, False), (True, False), (False, True), (True, True))] + [(True, False, False), (True, False, True), (True, True, True),
                                 (True, False, dict(rc=256, rg=0, first=2)), (False, False, dict(rc=8, rg=2, first=1))]:   # adapter options: big character experts on the last layer only, no gem slots
            torch.manual_seed(0)
            net = Net(NF, NA, hidden, layers, act=act, ad=ad, ln=ln).eval()
            if ln and is_ln(sd):   # the checkpoint is a LayerNorm net: use its weights
                net.load_state_dict({k: v for k, v in sd.items() if k in net.state_dict()}, strict=False)
            elif ln:   # a LayerNorm net with no checkpoint here: random weights, and scale/shift that are not the identity
                for m_ in net.body:
                    if isinstance(m_, torch.nn.LayerNorm):
                        torch.nn.init.normal_(m_.weight, 1.0, 0.2); torch.nn.init.normal_(m_.bias, 0.0, 0.2)
            elif not is_ln(sd):
                net.load_state_dict({k: v for k, v in sd.items() if k in net.state_dict()}, strict=False)
            if act and "act.T" not in sd:
                for p in net.act.parameters(): torch.nn.init.normal_(p, std=0.05)
            if ad and ("ad.dims" not in sd or all(float(B.detach().abs().max()) == 0 for B in net.ad.B)):
                for B in net.ad.B: torch.nn.init.normal_(B, std=0.05)
            el, ev, good, lg = check(hub, net, x, d)
            ok &= good
            base = lg if base is None else base   # how much the part moves the logits, so a check of a no-op is visible
            print(f"{('layernorm ' if ln else '') + ('plain' if not (act or ad) else '+'.join(n for n, f in (('act', act), ('adapters', ad)) if f)):24s} "
                  f"max |hub - torch| logits {el:.2e}, value {ev:.2e}  {'ok' if good else 'MISMATCH'}"
                  f"  (mean change vs plain {np.abs(lg - base).mean():.3f})", flush=True)
        # widened LayerNorm nets (nets.widen_ln: new units are a LayerNorm group of their own) and adapter options
        # (--adapter-rank, --adapter-first); these need a LayerNorm checkpoint to widen, so a plain init skips them
        if is_ln(sd):
            for name, wide, ad in (("widened", 1536, False), ("widened+adapters", 1536, True),
                                   ("widened twice+adapters", 1792, True), ("adapters rank 256, last layer only", 0, {"rc": 256, "rg": 4, "first": layers - 1})):
                torch.manual_seed(0)
                net0 = Net(NF, NA, hidden, layers, ad=ad, ln=True).eval(); net0.load_state_dict({k: v for k, v in sd.items() if k in net0.state_dict()}, strict=False)
                if ad:
                    for B in net0.ad.B: torch.nn.init.normal_(B, std=0.05)
                sd0 = net0.state_dict()
                if wide:
                    sd0 = widen_ln(sd0, 1536)
                    if wide > 1536: sd0 = widen_ln(sd0, wide)
                    # the new units read and write something: give the zero weights leaving them a value
                    g = torch.Generator().manual_seed(1)
                    sd0 = {k: (v + 0.05 * torch.randn(v.shape, generator=g) if (k in ("pi.weight", "v.weight") or k.startswith("body.") and k.endswith(".weight") and v.dim() == 2) else v)
                           if wide else v for k, v in sd0.items()}
                    net = Net(NF, NA, **net_kwargs(sd0)).eval(); net.load_state_dict(sd0)
                else:
                    net = Net(NF, NA, **net_kwargs(sd0)).eval(); net.load_state_dict(sd0)
                el, ev, good, lg = check(hub, net, x, d)
                ok &= good
                print(f"{name:24s} max |hub - torch| logits {el:.2e}, value {ev:.2e}  {'ok' if good else 'MISMATCH'}"
                      f"  (groups {net_kwargs(sd0)['groups']}, adapters {net_kwargs(sd0)['ad']})", flush=True)
    finally:
        hub.close()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
