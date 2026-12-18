"""How well do simple state signals (life, hand size, meter) predict who wins? Logistic fits on Hard vs Hard
decisions (data/full/imit), scored on the held-out last shard, next to the network's value head.

  python python/value_signals.py [--net data/full/imitw/net.pt]
"""
import argparse, glob, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up

NF = 1413
# FullEncoder layout: 22+22 character one-hots, 6+6 gem one-hots, then 10 scalars for me and 10 for the opponent.
CH0, GEM0, ME, OPP = 0, 44, 56, 66
COL = {"life": 0, "meter": 1, "edge": 2, "knocked down": 3, "gem storm used": 4, "reshuffles": 5,
       "hand": 6, "deck": 7, "table": 8, "shenanigans": 9}


def dense(prefix, n, upto=NF):
    """Dense float32 rows from the sparse shard files (.spc/.spi/.spv), columns [0, upto)."""
    cnt = np.fromfile(prefix + ".spc", dtype="<i4"); col = np.fromfile(prefix + ".spi", dtype="<u2")
    val = np.fromfile(prefix + ".spv", dtype="<f2").astype(np.float32)
    row = np.repeat(np.arange(n), cnt); keep = col < upto
    X = np.zeros((n, upto), np.float32); X[row[keep], col[keep]] = val[keep]
    return X


def load(prefix):
    meta = np.fromfile(prefix + ".meta", dtype="<i4").reshape(-1, 3)
    X = dense(prefix, len(meta), 80)
    res = np.fromfile(prefix + ".res", dtype="<i4").reshape(-1, 8)
    w = res[:, 2][meta[:, 0]]
    keep = (w == 0) | (w == 1)
    y = (w == meta[:, 1]).astype(np.float32)
    return X[keep], y[keep], prefix, keep


def fit(Xtr, ytr, Xte, yte, steps=300):
    Xtr, Xte = torch.from_numpy(Xtr), torch.from_numpy(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Xtr.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    yt = torch.from_numpy(ytr)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, yt) + 1e-4 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        p = torch.sigmoid(Xte @ w + b).numpy()
    return score(p, yte)


def score(p, y):
    """MSE of the value 2p-1 against the result +-1 (same scale as the value head), and sign accuracy."""
    return float(np.mean((2 * p - 1 - (2 * y - 1)) ** 2)), float(np.mean((p > 0.5) == (y > 0.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="data/full/imitw/net.pt")
    a = ap.parse_args()
    shards = sorted(p[:-5] for p in glob.glob("data/full/imit/shard*.meta"))
    parts = [load(p) for p in shards]
    Xtr = np.concatenate([p[0] for p in parts[:-1]]); ytr = np.concatenate([p[1] for p in parts[:-1]])
    Xte, yte, held, keep = parts[-1]
    d = lambda c: ((Xtr[:, ME + COL[c]] - Xtr[:, OPP + COL[c]])[:, None], (Xte[:, ME + COL[c]] - Xte[:, OPP + COL[c]])[:, None])
    sets = {
        "life difference": ["life"],
        "hand size difference": ["hand"],
        "meter difference": ["meter"],
        "life + hand": ["life", "hand"],
        "life + hand + meter": ["life", "hand", "meter"],
    }
    print(f"{len(ytr):,} training decisions, {len(yte):,} held out (whole games). Always-0 baseline: MSE 1.000")
    print(f"{'signals':48s} {'MSE':>6s} {'acc':>6s}")
    for name, cs in sets.items():
        tr = np.hstack([d(c)[0] for c in cs]); te = np.hstack([d(c)[1] for c in cs])
        print(f"{name:48s} {fit(tr, ytr, te, yte)[0]:6.3f} {fit(tr, ytr, te, yte)[1]:6.3f}")
    allsc = list(range(ME, ME + 10)) + list(range(OPP, OPP + 10))
    print(f"{'all 20 scalars (both players)':48s} " + "%6.3f %6.3f" % fit(Xtr[:, allsc], ytr, Xte[:, allsc], yte))
    cols = list(range(0, 56)) + allsc
    print(f"{'all scalars + characters + gems':48s} " + "%6.3f %6.3f" % fit(Xtr[:, cols], ytr, Xte[:, cols], yte))
    if a.net and os.path.exists(a.net):
        from nets import Net
        net = Net(NF, 257, 512); net.load_state_dict(torch.load(a.net, map_location="cpu")); net.eval()
        meta = np.fromfile(held + ".meta", dtype="<i4").reshape(-1, 3)
        F = dense(held, len(meta))
        M = np.fromfile(held + ".mask", dtype=np.uint8).reshape(len(meta), 257).astype(bool)
        vs = []
        with torch.no_grad():
            for b in range(0, len(meta), 16384):
                vs.append(net(torch.from_numpy(np.asarray(F[b:b + 16384], dtype=np.float32)), torch.from_numpy(M[b:b + 16384]))[1].numpy())
        v = np.concatenate(vs)[keep]
        print(f"{'value head (' + a.net + ')':48s} " + "%6.3f %6.3f" % score((v + 1) / 2, yte))


if __name__ == "__main__":
    main()
