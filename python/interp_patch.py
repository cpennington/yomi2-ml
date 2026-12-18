"""Interpretability, experiment 4 (plan: https://claude.ai/artifact/39RyD8Xf2QLdEXUCwXtNVe): activation patching.

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 python python/interp_patch.py --net data/full/fresh/r16-reader-main/best.pt --tag r16 \
      --sae data/full/exp/interp/sae-r17-l10.01.pt --out data/full/exp/interp

Each "fact" is an edit of one public input on recorded positions (opponent's life -20, my life -20, opponent's hand +2,
the edge flipped, opponent knocked down flipped, a Throw revealed in the opponent's hand). The edit is synthetic: other
inputs that would change with it in a real game are left alone. For positions where the edit moves the policy
(KL(clean || edited) > --min-kl), the clean activations of the k units of one layer that changed most are copied into the
edited run, and the rest of the net runs from there. Restoration = 1 - KL(clean || patched) / KL(clean || edited):
1 means those k units carry all of the fact's effect on the move. In an MLP, patching a whole layer restores
everything, so the question is how few units (or SAE features, on the last layer) it takes.
Writes <out>/patch-<tag>.txt.
"""
import argparse, os, sys
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interp_probes import collect, P, OPP_REVEALED

FACTS = {
    "opp life -20": lambda x: x[:, P + 10].sub_(0.2).clamp_(min=0.01),
    "my life -20": lambda x: x[:, P].sub_(0.2).clamp_(min=0.01),
    "opp hand +2": lambda x: x[:, P + 16].add_(0.2),
    "edge flipped": lambda x: x[:, P + 2].copy_(1 - x[:, P + 2].clamp(0, 1)),
    "opp knockdown flipped": lambda x: x[:, P + 13].copy_(1 - x[:, P + 13]),
    "opp reveals a Throw": lambda x: x[:, OPP_REVEALED + 8].add_(0.25),
}


def layers(net):
    """Body modules grouped per hidden layer (Linear [, LayerNorm], ReLU)."""
    out, cur = [], []
    for m in net.body:
        cur.append(m)
        if isinstance(m, nn.ReLU):
            out.append(cur); cur = []
    return out


def run_from(net, groups, h, j, x, mask):
    """Masked log-policy from layer j's activation h onward (the same as Net.forward)."""
    for g in groups[j + 1:]:
        for m in g:
            h = m(h)
    logits = net.pi(h)
    if hasattr(net, "act"):
        t = net.act(h, x)
        logits = torch.cat([logits[:, :t.shape[1]] + t.to(logits.dtype), logits[:, t.shape[1]:]], 1)
    return torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)


def all_acts(groups, x):
    out, h = [], x
    for g in groups:
        for m in g:
            h = m(h)
        out.append(h)
    return out


def kl(lp, lq, mask):
    return (lp.exp() * (lp - lq)).masked_fill(~mask, 0).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sae", default="", help="SAE checkpoint from interp_sae.py (last layer)")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--rows", type=int, default=20_000)
    ap.add_argument("--ks", default="5,20,50,200")
    ap.add_argument("--min-kl", type=float, default=0.02)
    ap.add_argument("--out", default="data/full/exp/interp")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    c = SimpleNamespace(games=a.games, self_games=a.games, rows=a.rows, workers=16, seed=7_500_000)
    net, orc, X, M, act, n_all = collect(a.net, c, dev)
    assert not hasattr(net, "ad"), "patching walks the plain body; nets with adapters are not supported"
    x0 = X[:, :orc].float().contiguous(); del X
    groups = layers(net); ks = [int(k) for k in a.ks.split(",")]
    sae = None
    if a.sae:
        from interp_sae import SAE
        ck = torch.load(a.sae, map_location=dev)
        sae = SAE(ck["sd"]["We"].shape[0], ck["sd"]["We"].shape[1]).to(dev); sae.load_state_dict(ck["sd"]); scale = ck["scale"]
    lines = [f"{a.tag}: {a.net}, {len(x0):,} positions; restoration by patching the k most-changed units per layer"
             + (f" or k SAE features ({os.path.basename(a.sae)})" if sae else "")]
    hdr = f"  {'fact':<24} {'moved':>6} {'KL':>6}  " + "  ".join(f"L{j} k={k:<4}" for j in range(len(groups)) for k in ks)
    if sae:
        hdr += "  " + "  ".join(f"SAE k={k:<3}" for k in ks)
    lines.append(hdr)
    with torch.no_grad():
        for name, edit in FACTS.items():
            res = {}; moved = 0; kls = []
            nums = {}
            for i in range(0, len(x0), 4096):
                xc = x0[i:i + 4096]; m = M[i:i + 4096]
                xe = xc.clone(); edit(xe)
                ac = all_acts(groups, xc); ae = all_acts(groups, xe)
                lc = run_from(net, groups, ac[-1], len(groups) - 1, xc, m)
                le = run_from(net, groups, ae[-1], len(groups) - 1, xe, m)
                base = kl(lc, le, m); sel = base > a.min_kl
                if not sel.any():
                    continue
                moved += int(sel.sum()); kls.append(base[sel])
                for j in range(len(groups)):
                    d = (ac[j] - ae[j]).abs()
                    for k in ks:
                        idx = torch.topk(d, min(k, d.shape[1]), dim=1).indices
                        hp = ae[j].clone(); hp.scatter_(1, idx, ac[j].gather(1, idx))
                        r = 1 - kl(lc, run_from(net, groups, hp, j, xe, m), m)[sel] / base[sel]
                        nums.setdefault((j, k), []).append(r)
                if sae is not None:
                    fc = sae.encode(ac[-1] / scale); fe = sae.encode(ae[-1] / scale)
                    df = fc - fe
                    for k in ks:
                        idx = torch.topk(df.abs(), k, dim=1).indices
                        dd = torch.zeros_like(df).scatter_(1, idx, df.gather(1, idx))
                        hp = ae[-1] + (dd @ sae.Wd) * scale
                        r = 1 - kl(lc, run_from(net, groups, hp, len(groups) - 1, xe, m), m)[sel] / base[sel]
                        nums.setdefault(("sae", k), []).append(r)
            if not moved:
                lines.append(f"  {name:<24} {0:>6}"); continue
            med = lambda key: float(torch.cat(nums[key]).clamp(-1, 1).median())
            row = f"  {name:<24} {moved / len(x0):>6.1%} {float(torch.cat(kls).mean()):>6.3f}  " + "  ".join(
                f"{med((j, k)):>9.2f}" for j in range(len(groups)) for k in ks)
            if sae is not None:
                row += "  " + "  ".join(f"{med(('sae', k)):>9.2f}" for k in ks)
            lines.append(row)
            print(row, flush=True)
    lines.append("  moved: share of positions where the edit moves the policy by KL > %.2f; KL: their mean; cells: median restoration" % a.min_kl)
    os.makedirs(a.out, exist_ok=True)
    txt = "\n".join(lines) + "\n"
    open(os.path.join(a.out, f"patch-{a.tag}.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
