"""Warm start: train the full-game network to copy Hard AI's moves (and predict the result) from
Hard vs Hard games written by `Yomi.Headless imitate-dump`, then grade it against Hard AI.

  python python/full_imitate.py --data data/full/imit --out data/full/imit/net.pt
"""
import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import Net
from full_stream import games_summary
from runlog import RunLog


def load(prefix, NF, NA):
    """One shard: features as CSR (counts, columns, values), masks, labels, returns, results.
    Reads the sparse files (.spc/.spi/.spv) or converts a dense .feat."""
    meta = np.fromfile(prefix + ".meta", dtype="<i4").reshape(-1, 3)
    n = len(meta)
    if os.path.exists(prefix + ".spc"):
        cnt = np.fromfile(prefix + ".spc", dtype="<i4")
        col = np.fromfile(prefix + ".spi", dtype="<u2"); val = np.fromfile(prefix + ".spv", dtype="<f2")
    else:
        dense = np.memmap(prefix + ".feat", dtype="<f2", mode="r", shape=(n, NF))
        cnt, col, val = [], [], []
        for b in range(0, n, 65536):
            d = np.asarray(dense[b:b + 65536]); r, c = np.nonzero(d)
            cnt.append(np.bincount(r, minlength=len(d)).astype(np.int32)); col.append(c.astype(np.uint16)); val.append(d[r, c])
        cnt, col, val = np.concatenate(cnt), np.concatenate(col), np.concatenate(val)
    feat = (cnt, col, val)
    mask = np.fromfile(prefix + ".mask", dtype=np.uint8).reshape(n, NA)
    res = np.fromfile(prefix + ".res", dtype="<i4").reshape(-1, 8)
    winner = res[:, 2][meta[:, 0]]
    ret = np.where(winner == meta[:, 1], 1.0, np.where((winner == 0) | (winner == 1), -1.0, 0.0)).astype(np.float32)
    return feat, mask, meta[:, 2].astype(np.int64), ret, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/full/imit"],
                    help="shard folders; the last shard of the first folder is held out")
    ap.add_argument("--out", default="data/full/imit/net.pt")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--shards", type=int, default=0, help="use only this many shards (the last is always held out)")
    ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    first = sorted(p[:-5] for p in glob.glob(os.path.join(a.data[0], "shard*.meta")))
    held = first[-1]                            # hold out whole games (the last shard of the first folder)
    shards = first[:-1] + [p[:-5] for d in a.data[1:] for p in sorted(glob.glob(os.path.join(d, "shard*.meta")))]
    if a.shards:
        shards = shards[:a.shards - 1]
    shards.append(held)
    parts = [load(p, NF, NA) for p in shards]
    val, train = parts[-1], parts[:-1]

    def csr(ps):
        cnt = np.concatenate([p[0][0] for p in ps]).astype(np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        return (torch.from_numpy(cnt).to(dev), torch.from_numpy(off).to(dev),
                torch.from_numpy(np.concatenate([p[0][1] for p in ps]).astype(np.int16)).to(dev),
                torch.from_numpy(np.concatenate([p[0][2] for p in ps])).to(dev))

    def dense(F_, i):
        """Dense float32 rows i of a CSR feature set, built on the GPU."""
        cnt, off, col, vals = F_
        c = cnt[i]; tot = int(c.sum())
        rowid = torch.repeat_interleave(torch.arange(len(i), device=dev), c)
        pos = torch.arange(tot, device=dev) + torch.repeat_interleave(off[i] - (torch.cumsum(c, 0) - c), c)
        x = torch.zeros(len(i), NF, device=dev)
        x[rowid, col[pos].long()] = vals[pos].float()
        return x

    X = csr(train)
    M = torch.from_numpy(np.concatenate([p[1] for p in train]).astype(bool)).to(dev)
    A = torch.from_numpy(np.concatenate([p[2] for p in train])).to(dev)
    G = torch.from_numpy(np.concatenate([p[3] for p in train])).to(dev)
    Xv = csr([val]); Mv = torch.from_numpy(val[1].astype(bool)).to(dev)
    Av = torch.from_numpy(val[2]).to(dev); Gv = torch.from_numpy(val[3]).to(dev)
    n = len(A)
    print(f"{len(shards)} shards, {n:,} training rows, {len(Av):,} held out, device {dev}", flush=True)
    log = RunLog(os.path.dirname(a.out), config=vars(a), game="full")
    log.log(0, games=games_summary([dict(zip(fb.RESULT_FIELDS, r)) for p in parts for r in p[4]], "hard vs hard",
                                   n + len(Av)))

    net = Net(NF, NA, a.hidden, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    def holdout():
        net.eval(); nll = acc = mse = 0.0
        with torch.no_grad():
            for b in range(0, len(Av), 16384):
                logits, v = net(dense(Xv, torch.arange(b, min(b + 16384, len(Av)), device=dev)), Mv[b:b + 16384])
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
        log.log(ep, holdout_nll=nll, holdout_acc=acc, holdout_value_mse=mse)
        print(f"epoch {ep}: held-out move accuracy {acc:.3f}, nll {nll:.3f}, value mse {mse:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    torch.save(net.state_dict(), a.out)
    del X, M, A, G

    if a.no_eval:
        return
    net.eval(); rates = []
    for seat in (0, 1):
        def pol(f, m, meta):
            with torch.no_grad():
                logits, _ = net(torch.from_numpy(np.ascontiguousarray(f)).to(dev), torch.from_numpy(m).to(dev))
                return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
        res = fb.run(pol, a.workers, a.k, a.eval_games, seed=1_000_000,
                     agent0="net" if seat == 0 else "builtin", agent1="builtin" if seat == 0 else "net")
        rates.append(float(np.mean(np.array([r["winner"] for r in res]) == seat)))
    vs = sum(rates) / 2
    log.log(a.epochs, vs_hard=vs, vs_hard_p0=rates[0], vs_hard_p1=rates[1])
    print(f"imitation net vs Hard AI {vs:.3f} (P0 {rates[0]:.3f}, P1 {rates[1]:.3f})", flush=True)


if __name__ == "__main__":
    main()
