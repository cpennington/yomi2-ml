"""Train a standalone value network on positions from value_record.py, and compare it on held-out games with
(a) a logistic fit on the 80 scalar/character/gem columns (life, hand, meter... plus matchup) and
(b) the policy network's own value head.

  python python/value_train.py --data data/full/value --hidden 1024 --layers 4 --out data/full/value/vnet.pt

MSE is of the value in [-1, 1] against the result (+-1), so always predicting 0 scores 1.000.
"""
import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
from nets import load_net
from runlog import RunLog

NA = 257


class ValueNet(nn.Module):
    def __init__(self, nf, hidden=1024, layers=4):
        super().__init__()
        mods, w = [], nf
        for _ in range(layers):
            mods += [nn.Linear(w, hidden), nn.ReLU()]; w = hidden
        self.body = nn.Sequential(*mods)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        return torch.tanh(self.v(self.body(x))).squeeze(-1)


def load_value_net(path, device):
    sd = torch.load(path, map_location=device)
    layers = sum(1 for k in sd if k.startswith("body.") and k.endswith(".weight"))
    m = ValueNet(sd["body.0.weight"].shape[1], sd["v.weight"].shape[1], layers).to(device)
    m.load_state_dict(sd)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full/value")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--policy-net", default="data/full/league2/r04-main/best.pt", help="its value head is compared")
    ap.add_argument("--features", type=int, default=0,
                    help="use only the first N feature columns (ablation: 1413 = original encoder, 2229 = + card "
                         "counts and history, 2413 = + card properties); 0 = all")
    ap.add_argument("--out", default="data/full/value/vnet.pt")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = sorted(glob.glob(os.path.join(a.data, "shard*.npz")))
    parts = [dict(np.load(p)) for p in shards]
    NF = int(parts[0].get("nf", 1413))
    if a.features:
        NF = min(NF, a.features)

    def csr(ps):
        keep = [p["y"] != 0 for p in ps]               # drop unfinished games
        for p in ps:                                   # drop unused columns before they reach the GPU
            k = p["col"] < NF
            if not k.all():
                p["cnt"] = np.bincount(np.repeat(np.arange(len(p["cnt"])), p["cnt"])[k], minlength=len(p["cnt"])).astype(np.int32)
                p["col"], p["val"] = p["col"][k], p["val"][k]
        cnt = np.concatenate([p["cnt"] for p in ps]).astype(np.int64)
        off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        kc = np.concatenate(keep)
        y = torch.from_numpy(np.concatenate([p["y"] for p in ps])[kc].astype(np.float32)).to(dev)
        return (torch.from_numpy(cnt[kc]).to(dev), torch.from_numpy(off[kc]).to(dev),
                torch.from_numpy(np.concatenate([p["col"] for p in ps]).astype(np.int16)).to(dev),
                torch.from_numpy(np.concatenate([p["val"] for p in ps])).to(dev)), y

    def dense(F_, i, upto=NF):
        cnt, off, col, vals = F_
        c = cnt[i]; tot = int(c.sum())
        rowid = torch.repeat_interleave(torch.arange(len(i), device=dev), c)
        pos = torch.arange(tot, device=dev) + torch.repeat_interleave(off[i] - (torch.cumsum(c, 0) - c), c)
        x = torch.zeros(len(i), NF, device=dev)
        cc = col[pos].long(); k = cc < NF
        x[rowid[k], cc[k]] = vals[pos][k].float()
        return x[:, :upto]

    X, Y = csr(parts[:-1]); Xv, Yv = csr(parts[-1:])
    del parts
    n, nv = len(Y), len(Yv)
    print(f"{len(shards)} shards, {n:,} training positions, {nv:,} held out (whole games)", flush=True)
    log = RunLog(os.path.dirname(a.out), config=vars(a), game="full")

    def batches(m):
        for b in range(0, m, 32768):
            yield torch.arange(b, min(b + 32768, m), device=dev)

    # Baselines on the held-out set.
    with torch.no_grad():
        base = {}
        # (a) logistic on the first 80 columns, fit on a 1M-row sample of the training set
        idx = torch.randperm(n, device=dev)[:1_000_000]
        Xs = torch.cat([dense(X, i, 80) for i in idx.split(32768)])
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    wl = torch.zeros(80, device=dev, requires_grad=True); bl = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([wl, bl], max_iter=300, line_search_fn="strong_wolfe")
    ys = (Y[idx] + 1) / 2
    Xn = (Xs - mu) / sd

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xn @ wl + bl, ys) + 1e-4 * (wl ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        se = sum((((2 * torch.sigmoid(((dense(Xv, i, 80) - mu) / sd) @ wl + bl) - 1) - Yv[i]) ** 2).sum().item()
                 for i in batches(nv))
        base["scalars + matchup (logistic)"] = se / nv
        if a.policy_net and os.path.exists(a.policy_net):
            pn = load_net(a.policy_net, NF, NA, dev)
            ones = torch.ones(1, NA, dtype=torch.bool, device=dev)
            se = sum(((pn(dense(Xv, i), ones.expand(len(i), NA))[1] - Yv[i]) ** 2).sum().item() for i in batches(nv))
            base["policy value head (" + os.path.basename(os.path.dirname(a.policy_net)) + ")"] = se / nv
    del Xs, Xn
    for k, v in base.items():
        print(f"baseline {k}: held-out MSE {v:.4f}", flush=True)

    net = ValueNet(NF, a.hidden, a.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    def holdout():
        net.eval()
        with torch.no_grad():
            se = sum(((net(dense(Xv, i)) - Yv[i]) ** 2).sum().item() for i in batches(nv))
        net.train(); return se / nv

    t0 = time.time(); best = 9.0
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, device=dev); tl = 0.0; nb = 0
        for b in range(0, n, a.batch):
            i = perm[b:b + a.batch]
            loss = F.mse_loss(net(dense(X, i)), Y[i])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item(); nb += 1
        mse = holdout()
        log.log(ep, train_value_mse=tl / nb, holdout_value_mse=mse, **{"baseline_" + k.split(" ")[0]: v for k, v in base.items()})
        print(f"epoch {ep}: train MSE {tl / nb:.4f}, held-out MSE {mse:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        if mse < best:
            best = mse; torch.save(net.state_dict(), a.out)
    print(f"best held-out MSE {best:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
