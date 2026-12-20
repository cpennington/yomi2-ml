"""Can a small separate model learn the branched option scores? (2026-12-20)

Reads the branched dataset (selfplay-serve --cf-data lines: game, phase, chosen, "action:score ...", sparse features), splits by game (last 10%),
fits per phase (12 main, 31 combo) a linear model and a one-hidden-layer MLP on CPU that predict each measured option's score relative to the decision's mean option,
and reports held-out R2 (over measured options) and how often the model's top option is the measured best (random choice for comparison).
usage: python python/cf_small.py data/full/exp/cf/data-E.tsv [--hidden 128] [--wd 1e-3]
"""
import argparse
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-rows", type=int, default=0, help="train on this many rows per phase only")
ap.add_argument("--pick", default="spread", help="with --train-rows: spread = random rows from all games, clump = whole games (all rows of a game, by the seed in field 8) until the rows are used")
ap.add_argument("--labels", default="full", help="full, m8 or m4: train on the option scores from all, the first 8 or the first 4 repeats (data files written with the extra fields); held-out scoring is always against the full scores")
a = ap.parse_args()
torch.manual_seed(a.seed)
rows = []
for line in open(a.path):
    f = line.rstrip("\n").split("\t")
    if len(f) < 5 or f[1] not in ("12", "31"): continue
    opts = [(int(x), float(v)) for x, v in (t.split(":") for t in f[3].split())]
    if len(opts) < 2: continue
    ij = [t.split(":") for t in f[4].split()]
    train_opts = opts
    if a.labels != "full":
        if len(f) < 7: continue
        extra = f[5] if a.labels == "m4" else f[6]
        train_opts = [(int(x), float(v)) for x, v in (t.split(":") for t in extra.split())]
        if len(train_opts) < 2: continue
    gk = f[7] if len(f) > 7 else f"x{len(rows)}"   # field 8 (the game's seed) identifies the game; field 1 is only a slot number within a batch, so without field 8 every line counts as its own game
    rows.append((f[1], int(f[0]), opts, [int(i) for i, _ in ij], [float(v) for _, v in ij], train_opts, gk))
NA = max(x for r in rows for x, _ in r[2]) + 1
NF = max(i for r in rows for i in r[3]) + 1
games = sorted({r[6] for r in rows}); held = set(games[int(len(games) * 0.9):])
print(f"{len(rows)} rows, {NA} actions, {NF} features, held-out games {len(held)} of {len(games)}")


def build(rs, train=False):
    X = np.zeros((len(rs), NF), np.float32); Y = np.zeros((len(rs), NA), np.float32); M = np.zeros((len(rs), NA), bool)
    for k, (_, _, opts, ci, cv, topts, _r) in enumerate(rs):
        X[k, ci] = cv
        if train: opts = topts
        mean = np.mean([s for _, s in opts])
        for x, s in opts: Y[k, x] = (s - mean) / 10; M[k, x] = True
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


def fit(Xtr, Ytr, Mtr, hidden):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    net = torch.nn.Sequential(torch.nn.Linear(NF, NA)) if hidden == 0 else torch.nn.Sequential(torch.nn.Linear(NF, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, NA))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=a.wd)
    n = len(Xtr)
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            p = net((Xtr[b] - mu) / sd)
            loss = (((p - Ytr[b]) ** 2) * Mtr[b]).sum() / Mtr[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda X: net((X - mu) / sd).detach()


def score(pred, Y, M):
    err = (((pred - Y) ** 2) * M).sum().item(); tot = ((Y ** 2) * M).sum().item()   # the target is already relative to the mean, so the baseline "all options equal" predicts 0
    hit, rnd = 0, 0.0
    for k in range(len(Y)):
        idx = M[k].nonzero().squeeze(1)
        top = idx[pred[k][idx].argmax()]
        hit += float(Y[k][top] >= Y[k][idx].max() - 1e-9); rnd += 1 / len(idx)
    return 1 - err / tot, hit / len(Y), rnd / len(Y)


for ph, name in (("12", "main"), ("31", "combo")):
    tr = [r for r in rows if r[0] == ph and r[6] not in held]; te = [r for r in rows if r[0] == ph and r[6] in held]
    if a.train_rows and len(tr) > a.train_rows:
        rg = np.random.default_rng(a.seed)
        if a.pick == "spread":
            tr = [tr[i] for i in rg.choice(len(tr), a.train_rows, replace=False)]
        else:
            byrun = {}
            for r in tr: byrun.setdefault(r[6], []).append(r)
            order = list(byrun); rg.shuffle(order); tr = []
            for k in order:
                if len(tr) >= a.train_rows: break
                tr += byrun[k]
        print(f"{name}: {len(tr)} train rows from {len({r[6] for r in tr})} games ({a.pick})", flush=True)
    Xtr, Ytr, Mtr = build(tr, train=True); Xte, Yte, Mte = build(te); _, Ytf, Mtf = build(tr)
    for hidden in (0, a.hidden):
        f = fit(Xtr, Ytr, Mtr, hidden)
        r2, hit, rnd = score(f(Xte), Yte, Mte)
        r2t, hitt, _ = score(f(Xtr), Ytf, Mtf)
        print(f"{name} {'linear' if hidden == 0 else f'mlp{hidden}'}: train {len(tr)} held-out {len(te)}  held-out R2 {r2:+.3f}, picks the best {hit:.1%} (random {rnd:.1%}); train R2 {r2t:+.3f}, picks {hitt:.1%}", flush=True)
