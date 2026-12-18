"""Hand guesser for search (a first step toward ReBeL-style beliefs): predict the opponent's hidden hand at a combat
opener from public features, so OpenerSearch can sample likely hands instead of uniform ones.

The model gives a logit correction z[rank] on top of uniform dealing: a hidden card of rank r is drawn with weight
exp(z[r]) per copy left unseen. z = 0 is exactly today's uniform redraw, so the loss reduction over z = 0 says how
much the guesser knows (cross-entropy of the actual hidden hand, per card, against the predicted mix).

  YOMI_ORACLE=1 python python/belief.py collect --net R.pt --games 4000 --workers 8 --out data/full/belief/rows.npz
  python python/belief.py train --data data/full/belief/rows.npz --out data/full/belief/net.bin
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLIC = 2503            # public features (the oracle block, when present, starts here)
NR = 57
NC, NG = 22, 6
OFF_ZONES = 2 * NC + 2 * NG + 20
OFF_PHASE = OFF_ZONES + 15 * NR
OFF_UNSEEN = 1413
OPP_REVEALED = OFF_ZONES + 8 * NR


def opener_cols():
    ph = sorted(json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["phases"])
    return OFF_PHASE + ph.index("25"), OFF_PHASE + ph.index("26")


def collect(a):
    """Rows at combat openers from the net's games against itself, played on the GPU hub. The net sees the public
    features only (the hub's feature limit); the recorded rows keep the hidden hand for the target."""
    from nets import load_net
    from hub import Hub, densify
    from hub_eval import split
    assert os.environ.get("YOMI_ORACLE") == "1", "collect needs YOMI_ORACLE=1 (the hidden hand is the target)"
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.set_num_threads(a.threads)
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")   # takes no remote workers
    hub = Hub(); NF, NA = hub.F, hub.A
    orc = NF - (4 * NR + 46)
    assert orc == PUBLIC, (NF, orc)
    net = load_net(a.net, NF, NA, dev)
    p25, p26 = opener_cols()
    keep = {"rowptr": [0], "col": [], "val": [], "hidden": [], "unseen": [], "first": []}
    g = torch.Generator(device=dev).manual_seed(a.seed)

    def take(rows):
        rowptr, col, val = rows["fs"]
        hit = torch.zeros(len(rowptr) - 1, dtype=torch.bool, device=dev)   # rows at an opener (either phase column on)
        on = (col == p25) | (col == p26)
        hit[torch.searchsorted(rowptr, torch.nonzero(on).squeeze(1), right=True) - 1] = True
        sel = torch.nonzero(hit).squeeze(1)
        sel = sel[torch.rand(len(sel), device=dev, generator=g) < a.frac]
        f = densify(rows["fs"], sel, NF).cpu().numpy()
        for x in f:
            hand = np.rint(4 * x[orc:orc + NR]); table = np.rint(x[orc + NR:orc + 2 * NR])
            revealed = np.rint(4 * x[OPP_REVEALED:OPP_REVEALED + NR])
            first = x[p25] > 0
            # at the defender's opener the attacker's face-down card goes back into the hand the search redraws
            hidden = np.maximum(hand + (0 if first else table) - revealed, 0)
            pub = x[:PUBLIC]; nz = np.nonzero(pub)[0]
            keep["col"].append(nz.astype(np.uint16)); keep["val"].append(pub[nz].astype(np.float16))
            keep["rowptr"].append(keep["rowptr"][-1] + len(nz))
            keep["hidden"].append(hidden.astype(np.int8))
            keep["unseen"].append(np.rint(4 * x[OFF_UNSEEN + NR:OFF_UNSEEN + 2 * NR]).astype(np.int8))
            keep["first"].append(first)

    t0 = time.time(); done = 0
    try:
        while done < a.games:
            n = min(a.chunk, a.games - done)
            seed = a.seed * 1_000_000 + done
            specs, _ = split([("net", "net", n, seed, 1.0)], a.workers)
            try:
                _, rows = hub.play(net, specs, [-1] * len(specs), [None] * len(specs), k=32, record=True,
                                   feature_limit=PUBLIC, record_limit=0, dense=False, seed=seed)
                take(rows)
            except RuntimeError as e:   # a rare engine error: drop this chunk
                print(f"chunk at {done}: {e}", flush=True)
            done += n
            print(f"{done} games, {len(keep['hidden'])} rows  [{time.time() - t0:.0f}s]", flush=True)
    finally:
        hub.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, rowptr=np.array(keep["rowptr"], np.int64), col=np.concatenate(keep["col"]),
             val=np.concatenate(keep["val"]), hidden=np.stack(keep["hidden"]), unseen=np.stack(keep["unseen"]),
             first=np.array(keep["first"]))


class BeliefNet(nn.Module):
    """MLP body (Linear + ReLU) and a per-rank head; from_policy: the body starts as a policy checkpoint's body."""
    def __init__(self, nf=PUBLIC, widths=(256, 256), from_policy=""):
        super().__init__()
        sd = None
        if from_policy:
            sd = torch.load(from_policy, map_location="cpu")
            widths = [sd[f"body.{2 * i}.weight"].shape[0] for i in range(sum(1 for k in sd if k.startswith("body.") and k.endswith(".weight")))]
        mods, w = [], nf
        for h in widths:
            mods += [nn.Linear(w, h), nn.ReLU()]; w = h
        self.body = nn.Sequential(*mods); self.out = nn.Linear(w, NR)
        if sd is not None:
            body = {k[len("body."):]: v for k, v in sd.items() if k.startswith("body.")}
            body["0.weight"] = body["0.weight"][:, :nf]
            self.body.load_state_dict(body)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.body(x))


def loss_fn(z, hidden, unseen):
    """Cross-entropy per hidden card: each hidden card is of rank r with probability unseen_r e^z_r / sum."""
    logp = torch.log_softmax(z + torch.log(unseen.clamp_min(1e-9)) + (unseen <= 0) * -1e9, -1)
    return -(hidden * logp).sum() / hidden.sum().clamp_min(1)


def load_rows(paths, limit=0):
    """Dense public features X, hidden hand H and unseen counts U from collect files (the first `limit` usable rows)."""
    Xs, Hs, Us = [], [], []
    for path in paths:
        d = np.load(path)
        rp, col, val = d["rowptr"], d["col"].astype(np.int64), d["val"].astype(np.float32)
        n = len(rp) - 1
        X = torch.zeros(n, PUBLIC)
        X[np.repeat(np.arange(n), np.diff(rp)), col] = torch.from_numpy(val)
        H = torch.from_numpy(d["hidden"].astype(np.float32)); U = torch.from_numpy(d["unseen"].astype(np.float32))
        ok = (H <= U).all(1) & (H.sum(1) > 0)
        Xs.append(X[ok]); Hs.append(H[ok]); Us.append(U[ok])
    X, H, U = torch.cat(Xs), torch.cat(Hs), torch.cat(Us)
    if limit:
        X, H, U = X[:limit], H[:limit], U[:limit]
    return X, H, U


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    X, H, U = load_rows(a.data, a.train_rows)
    print(f"{len(X)} training rows; hidden cards per row {H.sum(1).mean():.2f}")
    g = torch.Generator().manual_seed(0)
    if a.val:   # held-out games (a separate collect file), so no game is in both sets
        Xv, Hv, Uv = load_rows([a.val])
        X, H, U = torch.cat([X, Xv]), torch.cat([H, Hv]), torch.cat([U, Uv])
        tr = torch.arange(len(X) - len(Xv)); va = torch.arange(len(X) - len(Xv), len(X))
    else:
        perm = torch.randperm(len(X), generator=g)
        nv = len(X) // 10; va, tr = perm[:nv], perm[nv:]
    net = BeliefNet(from_policy=a.from_policy).to(dev)
    opt = torch.optim.Adam([{"params": net.body.parameters(), "lr": a.lr * (a.body_lr if a.from_policy else 1)},
                            {"params": net.out.parameters()}], lr=a.lr, weight_decay=1e-5)

    def evaluate(idx):
        tot = cnt = 0.0
        net.eval()
        with torch.no_grad():
            for b in range(0, len(idx), 8192):
                j = idx[b:b + 8192]; z = net(X[j].to(dev)); h = H[j].to(dev)
                tot += loss_fn(z, h, U[j].to(dev)).item() * h.sum().item(); cnt += h.sum().item()
        return tot / cnt
    base = evaluate(va)
    print(f"uniform redraw (z = 0): {base:.4f} nats per hidden card")
    best = base
    from hub import save_weights
    for ep in range(a.epochs):
        net.train()
        tr = tr[torch.randperm(len(tr), generator=g)]
        for b in range(0, len(tr), a.batch):
            j = tr[b:b + a.batch]
            loss = loss_fn(net(X[j].to(dev)), H[j].to(dev), U[j].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(va)
        print(f"epoch {ep + 1}: validation {v:.4f} ({(base - v) / base:+.1%} vs uniform)", flush=True)
        if v < best:
            best = v
            save_weights({k: t.cpu() for k, t in net.state_dict().items()}, a.out)
    print(f"best {best:.4f}: {(base - best) / base:.1%} fewer nats per hidden card than uniform; saved {a.out}")


def from_replays(a):
    """Rows written by `Yomi.Headless replay-openers` (YOMI_ORACLE=1) to a collect-style file."""
    raw = open(a.rows, "rb").read()
    n, nf = np.frombuffer(raw[:8], "<i4")
    rec = np.frombuffer(raw[8:], dtype=np.dtype([("file", "<i4"), ("x", "<f4", (nf,))]))
    orc = nf - (4 * NR + 46); assert orc == PUBLIC, (nf, orc)
    p25, p26 = opener_cols()
    keep = {"rowptr": [0], "col": [], "val": [], "hidden": [], "unseen": [], "first": [], "file": []}
    for r in rec:
        x = r["x"]
        hand = np.rint(4 * x[orc:orc + NR]); table = np.rint(x[orc + NR:orc + 2 * NR])
        revealed = np.rint(4 * x[OPP_REVEALED:OPP_REVEALED + NR]); first = x[p25] > 0
        pub = x[:PUBLIC]; nz = np.nonzero(pub)[0]
        keep["col"].append(nz.astype(np.uint16)); keep["val"].append(pub[nz].astype(np.float16))
        keep["rowptr"].append(keep["rowptr"][-1] + len(nz))
        keep["hidden"].append(np.maximum(hand + (0 if first else table) - revealed, 0).astype(np.int8))
        keep["unseen"].append(np.rint(4 * x[OFF_UNSEEN + NR:OFF_UNSEEN + 2 * NR]).astype(np.int8))
        keep["first"].append(first); keep["file"].append(r["file"])
    np.savez(a.out, rowptr=np.array(keep["rowptr"], np.int64), col=np.concatenate(keep["col"]),
             val=np.concatenate(keep["val"]), hidden=np.stack(keep["hidden"]), unseen=np.stack(keep["unseen"]),
             first=np.array(keep["first"]), src=np.array(keep["file"]))
    print(f"{len(rec)} rows -> {a.out}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--net", required=True); c.add_argument("--games", type=int, default=4000)
    c.add_argument("--workers", type=int, default=2); c.add_argument("--threads", type=int, default=2)
    c.add_argument("--chunk", type=int, default=200); c.add_argument("--frac", type=float, default=0.5)
    c.add_argument("--seed", type=int, default=21); c.add_argument("--cpu", action="store_true")
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, nargs="+"); t.add_argument("--out", required=True)
    t.add_argument("--from-policy", default="", help="start the body from this policy checkpoint (transfer)")
    t.add_argument("--body-lr", type=float, default=0.3, help="with --from-policy: the body's learning rate, relative")
    t.add_argument("--val", default="", help="collect file of held-out games for validation")
    t.add_argument("--train-rows", type=int, default=0, help="use only the first N training rows (learning curves)")
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--cpu", action="store_true")
    r = sub.add_parser("replays"); r.add_argument("--rows", required=True); r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": collect, "train": train, "replays": from_replays}[a.cmd](a)


if __name__ == "__main__":
    main()
