"""Imitation warm start: train a policy/value net to copy Hard AI's moves (and predict the game result) from
Hard vs Hard games written by `Yomi.Headless imitate-dump --sparse` (shard*.spc/.spi/.spv/.mask/.meta/.res).

  python python/imitate.py --data data/full/imit --out data/full/imitln/net.pt --ln --hidden 1024 --layers 3 \
      --epochs 8 --value-weight 0.05 --features 2515

The live version of python/attic/full_imitate.py (that one needs the removed full_bridge). The net sees only the first
--features inputs (2515: the public inputs the league's nets use; the oracle columns after them are dropped, as the
league does when it saves a checkpoint). --ln: LayerNorm between each Linear and its ReLU (nets.Net ln=True; needs
python/nets.py with LN support). The last shard of the data folder is held out whole (whole games). No grading here:
score the net on the panel (python/panel.py) after publishing an engine that runs it.
"""
import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import Net


def load(prefix, NA):
    """One shard: features as CSR (counts, columns, values), masks, action labels, returns for the actor."""
    meta = np.fromfile(prefix + ".meta", dtype="<i4").reshape(-1, 3)
    n = len(meta)
    cnt = np.fromfile(prefix + ".spc", dtype="<i4")
    col = np.fromfile(prefix + ".spi", dtype="<u2"); val = np.fromfile(prefix + ".spv", dtype="<f2")
    mask = np.fromfile(prefix + ".mask", dtype=np.uint8).reshape(n, NA)
    res = np.fromfile(prefix + ".res", dtype="<i4").reshape(-1, 8)
    winner = res[:, 2][meta[:, 0]]
    ret = np.where(winner == meta[:, 1], 1.0, np.where((winner == 0) | (winner == 1), -1.0, 0.0)).astype(np.float32)
    return (cnt, col, val), mask, meta[:, 2].astype(np.int64), ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full/imit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ln", action="store_true")
    ap.add_argument("--features", type=int, default=2515, help="inputs the net sees (the first N encoder columns)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-weight", type=float, default=0.05)
    ap.add_argument("--shards", type=int, default=0, help="use only this many shards (the last is always held out)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from hub import Hub
    hub = Hub(); NF, NA = hub.F, hub.A; hub.close()   # the published engine's input and action counts
    paths = sorted(p[:-5] for p in glob.glob(os.path.join(a.data, "shard*.meta")))
    held = paths[-1]
    shards = paths[:-1][:a.shards - 1] if a.shards else paths[:-1]
    parts = [load(p, NA) for p in shards + [held]]
    val, train = parts[-1], parts[:-1]

    def csr(ps):
        cnt = np.concatenate([p[0][0] for p in ps]).astype(np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        return (torch.from_numpy(cnt).to(dev), torch.from_numpy(off).to(dev),
                torch.from_numpy(np.concatenate([p[0][1] for p in ps]).astype(np.int16)).to(dev),
                torch.from_numpy(np.concatenate([p[0][2] for p in ps])).to(dev))

    def dense(F_, i):
        """Dense float32 rows i of a CSR feature set (the first a.features columns), built on the GPU."""
        cnt, off, col, vals = F_
        c = cnt[i]; tot = int(c.sum())
        rowid = torch.repeat_interleave(torch.arange(len(i), device=dev), c)
        pos = torch.arange(tot, device=dev) + torch.repeat_interleave(off[i] - (torch.cumsum(c, 0) - c), c)
        x = torch.zeros(len(i), NF, device=dev)
        x[rowid, col[pos].long()] = vals[pos].float()
        return x[:, :a.features].contiguous()

    X = csr(train)
    M = torch.from_numpy(np.concatenate([p[1] for p in train]).astype(bool)).to(dev)
    A = torch.from_numpy(np.concatenate([p[2] for p in train])).to(dev)
    G = torch.from_numpy(np.concatenate([p[3] for p in train])).to(dev)
    Xv = csr([val]); Mv = torch.from_numpy(val[1].astype(bool)).to(dev)
    Av = torch.from_numpy(val[2]).to(dev); Gv = torch.from_numpy(val[3]).to(dev)
    n = len(A)
    print(f"{len(shards) + 1} shards, {n:,} training rows, {len(Av):,} held out, inputs {a.features} of {NF}, ln {a.ln}, device {dev}", flush=True)

    net = Net(a.features, NA, a.hidden, a.layers, **({"ln": True} if a.ln else {})).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    def holdout():
        net.eval(); nll = acc = mse = 0.0
        with torch.no_grad():
            for b in range(0, len(Av), 16384):
                idx = torch.arange(b, min(b + 16384, len(Av)), device=dev)
                logits, v = net(dense(Xv, idx), Mv[b:b + 16384])
                y = Av[b:b + 16384]
                nll += F.cross_entropy(logits, y, reduction="sum").item()
                acc += (logits.argmax(-1) == y).sum().item()
                mse += ((v - Gv[b:b + 16384]) ** 2).sum().item()
        net.train(); m = len(Av)
        return nll / m, acc / m, mse / m

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, device=dev)
        for b in range(0, n, a.batch):
            i = perm[b:b + a.batch]
            logits, v = net(dense(X, i), M[i])
            loss = F.cross_entropy(logits, A[i]) + a.value_weight * F.mse_loss(v, G[i])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        nll, acc, mse = holdout()
        print(f"epoch {ep}: held-out move accuracy {acc:.3f}, nll {nll:.3f}, value mse {mse:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(net.state_dict(), a.out)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
