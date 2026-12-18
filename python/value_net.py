"""A standalone value net on the current encoder, against the league nets' own value heads (step 1b of the search test, 2026-12-17, Cale).

python/value_check.py showed the policy value heads are weak early in a game (MSE 0.9 in the first fifth, 0.7 overall, predicting 0 scores 1.0), as the earlier
standalone value net was (0.687). Does a value net trained on many games of the current strong nets, with the current inputs, do better than the head that
comes with the policy? Hold out whole games; the head's own prediction is stored with every position so both are scored on the same rows.

  python python/value_net.py record --nets E=data/full/seedE/r20-reader-main/best.pt D=... --games 4096 --rounds 10 --out data/full/value2
  python python/value_net.py train  --data data/full/value2 --out data/full/value2/vnet.pt

record: every round plays each net against Hard AI and the other nets (the opponent plays its own weights; only the learner's positions are kept) and writes
<out>/shardNN.npz: cnt/col/val (sparse public features), y (result for the mover, +1 win, -1 loss or no winner), v (the policy head's prediction), game (key),
frac (position within the mover's decisions in its game, 0 to 1). Env as the panel's: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50.
train: MLP on the features (--hidden, --layers), whole-game held-out last shard; prints held-out MSE overall and by fifth of the game for the new net, the policy head, and the
head after a linear recalibration fitted on the training shards.
"""
import argparse, glob, json, os, sys, tempfile, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def record(a):
    from hub import Hub
    from hub_eval import plan
    from nets import load_net
    hub = Hub(workdir=tempfile.mkdtemp(prefix="valrec-"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = dict(x.split("=", 1) for x in a.nets)
    loaded = {k: load_net(p, hub.F, hub.A, dev) for k, p in nets.items()}
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    per = max(2, a.games // (len(nets) * (len(nets) + 1)) // 2 * 2)   # games per (learner, opponent, seat) cell
    for r in range(a.rounds):
        out = os.path.join(a.out, f"shard{r:02d}.npz")
        if os.path.exists(out):
            continue
        cols, cnts, vals, ys, vs, gs, fr = [], [], [], [], [], [], []
        for li, (name, net) in enumerate(loaded.items()):
            opps = ["builtin"] + [p for k, p in nets.items() if k != name]
            seed0 = a.seed + r * 10_000_000 + li * 1_000_000
            matches = [(o, seat, per, seed0 + 10_000 * (2 * i + seat)) for i, o in enumerate(opps) for seat in (0, 1)]
            specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
            res, rows = hub.play(net, specs, lseat, opp, k=a.k, record=True, seed=seed0, dense=False)
            winner = {x["worker"] * 1_000_000 + x["game"]: x["winner"] for x in res}
            key = np.asarray(rows["key"]); actor = np.asarray(rows["actor"]); v = rows["v"].float().cpu().numpy()
            wv = np.array([winner.get(k, -1) for k in key])
            y = np.where(wv == actor, 1, -1).astype(np.int8)
            order = np.lexsort((np.arange(len(key)), actor, key)); frac = np.zeros(len(key), np.float32)
            gk = np.stack([key[order], actor[order]], 1); st = np.r_[0, np.nonzero((gk[1:] != gk[:-1]).any(1))[0] + 1]; ct = np.diff(np.r_[st, len(order)])
            frac[order] = (np.arange(len(order)) - np.repeat(st, ct)) / np.repeat(np.maximum(ct, 1), ct)
            rowptr, col, val = (t.cpu().numpy() for t in rows["fs"])
            cnts.append(np.diff(rowptr).astype(np.int32)); cols.append(col.astype(np.uint16)); vals.append(val.astype(np.float16))
            ys.append(y); vs.append(v.astype(np.float32)); fr.append(frac)
            gs.append(key.astype(np.int64) + (li << 50) + (r << 40))   # unique per game across nets and rounds
            del rows
        np.savez(out, cnt=np.concatenate(cnts), col=np.concatenate(cols), val=np.concatenate(vals), y=np.concatenate(ys), v=np.concatenate(vs),
                 game=np.concatenate(gs), frac=np.concatenate(fr))
        print(f"round {r}: {sum(len(c) for c in cnts):,} positions  [{time.time() - t0:.0f}s]", flush=True)
    hub.close()


class ValueNet(nn.Module):
    def __init__(self, nf, hidden, layers):
        super().__init__()
        mods, w = [], nf
        for _ in range(layers):
            mods += [nn.Linear(w, hidden), nn.LayerNorm(hidden), nn.ReLU()]; w = hidden
        self.body = nn.Sequential(*mods); self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        return torch.tanh(self.v(self.body(x))).squeeze(-1)


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(glob.glob(os.path.join(a.data, "shard*.npz")))
    parts = [dict(np.load(f)) for f in files]
    NF = int(max(int(p["col"].max()) for p in parts)) + 1

    def pack(ps):
        cnt = np.concatenate([p["cnt"] for p in ps]).astype(np.int64)
        return dict(cnt=torch.from_numpy(cnt).to(dev), off=torch.from_numpy(np.r_[0, np.cumsum(cnt)[:-1]]).to(dev),
                    col=torch.from_numpy(np.concatenate([p["col"] for p in ps]).astype(np.int32)).to(dev), val=torch.from_numpy(np.concatenate([p["val"] for p in ps])).to(dev),
                    y=torch.from_numpy(np.concatenate([p["y"] for p in ps]).astype(np.float32)).to(dev), v=np.concatenate([p["v"] for p in ps]),
                    frac=np.concatenate([p["frac"] for p in ps]), game=np.concatenate([p["game"] for p in ps]))

    def dense(D, i):
        c = D["cnt"][i]; tot = int(c.sum())
        rid = torch.repeat_interleave(torch.arange(len(i), device=dev), c)
        pos = torch.arange(tot, device=dev) + torch.repeat_interleave(D["off"][i] - (torch.cumsum(c, 0) - c), c)
        x = torch.zeros(len(i), NF, device=dev); x[rid, D["col"][pos].long()] = D["val"][pos].float()
        return x

    # hold out whole games: the last shard, or a tenth of the games when there is one shard
    if len(parts) > 1:
        tr, te = pack(parts[:-1]), pack(parts[-1:])
    else:
        al = pack(parts); keep = (al["game"] % 10) != 0
        raise SystemExit("record at least two rounds (the last is the held-out shard)")
    n, nv = len(tr["y"]), len(te["y"])
    print(f"{n:,} training positions, {nv:,} held out (whole games), {NF} features", flush=True)

    def by_fifth(pred, D):
        y = D["y"].cpu().numpy(); b = np.minimum((D["frac"] * 5).astype(int), 4)
        return float(np.mean((pred - y) ** 2)), [round(float(np.mean((pred[b == i] - y[b == i]) ** 2)), 3) for i in range(5)]
    rep = {}
    rep["policy head"] = by_fifth(te["v"], te)
    A = np.polyfit(tr["v"], tr["y"].cpu().numpy(), 1); rep["policy head, linear recalibration"] = by_fifth(np.clip(np.polyval(A, te["v"]), -1, 1), te)
    rep["predict 0"] = by_fifth(np.zeros(nv), te)
    for k, (m, f) in rep.items():
        print(f"{k:36s} held-out MSE {m:.4f}   by fifth {f}", flush=True)

    net = ValueNet(NF, a.hidden, a.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((n + a.batch - 1) // a.batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    def predict(D):
        net.eval(); out = []
        with torch.no_grad():
            for b in range(0, len(D["y"]), 16384):
                out.append(net(dense(D, torch.arange(b, min(b + 16384, len(D["y"])), device=dev))).cpu().numpy())
        net.train(); return np.concatenate(out)
    best = 9.0; t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(n, device=dev); tl = 0.0; nb = 0
        for b in range(0, n, a.batch):
            i = perm[b:b + a.batch]
            loss = F.mse_loss(net(dense(tr, i)), tr["y"][i])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tl += loss.item(); nb += 1
        m, f = by_fifth(predict(te), te)
        print(f"epoch {ep}: train MSE {tl / nb:.4f}, held-out MSE {m:.4f}  by fifth {f}  [{time.time() - t0:.0f}s]", flush=True)
        if m < best:
            best = m; torch.save(net.state_dict(), a.out); rep["value net"] = (m, f)
    json.dump({k: dict(mse=m, by_fifth=f) for k, (m, f) in rep.items()}, open(a.out.replace(".pt", ".json"), "w"), indent=1)
    print(f"best held-out MSE {best:.4f} (policy head {rep['policy head'][0]:.4f}) -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--nets", nargs="+", required=True, help="name=path")
    r.add_argument("--games", type=int, default=4096, help="about this many games per learner net per round")
    r.add_argument("--rounds", type=int, default=10); r.add_argument("--workers", type=int, default=16); r.add_argument("--k", type=int, default=64)
    r.add_argument("--seed", type=int, default=95_000_000); r.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--hidden", type=int, default=1024); t.add_argument("--layers", type=int, default=3); t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=4096); t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    record(a) if a.cmd == "record" else train(a)


if __name__ == "__main__":
    main()
