"""Solve the head-to-head table of a ladder (python/ladder.py output) as a symmetric zero-sum game: the mixture over the nets that
guarantees the most against the best reply drawn from the same set, next to every single net's worst case.

  python python/payoff_mix.py data/full/exp/mix/ladder.json [--out mix.json]
Entry A[i][j] = win rate of net i against net j (seats balanced; 0.5 on the diagonal). A mixture x guarantees min_j sum_i x_i A[i][j]; the
game's value is 0.5 for a symmetric game, so a mixture's guarantee below 0.5 is its exploitability inside the set. Solved by
multiplicative weights (no scipy). The set is only the nets given, so the numbers bound exploitability from below: an opponent outside
the set may do better."""
import argparse, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.db import get_blob, put_blob
ap = argparse.ArgumentParser(); ap.add_argument("ladder"); ap.add_argument("--out", default=""); ap.add_argument("--iters", type=int, default=200000)
a = ap.parse_args()
o = get_blob(a.ladder); h2h = o["h2h"]   # a ladder is a row of the database (python/ladder.py --out names it)
names = list(o["hard"])
n = len(names); ix = {k: i for i, k in enumerate(names)}
A = np.full((n, n), 0.5)
for k, v in h2h.items():
    x, y = k.split(" vs "); A[ix[x], ix[y]] = v; A[ix[y], ix[x]] = 1 - v
# row player maximises, column player minimises: multiplicative weights on both sides, average strategies
x = np.ones(n) / n; y = np.ones(n) / n; xs = np.zeros(n); ys = np.zeros(n); eta = 0.05
for t in range(a.iters):
    gx = A @ y; gy = A.T @ x
    x = x * np.exp(eta * (gx - gx.max())); x /= x.sum(); y = y * np.exp(-eta * (gy - gy.min())); y /= y.sum()
    xs += x; ys += y
xs /= xs.sum(); ys /= ys.sum()
guar = (xs @ A).min(); ceil = (A @ ys).max()
print(f"{n} nets. Mixture guarantee {guar:.3f} (row), opponent mixture holds the mixture to {ceil:.3f}; value 0.5 minus these gaps = {0.5 - guar:.3f} / {ceil - 0.5:.3f}")
print(f"{'net':14s} {'weight':>7s} {'worst case':>10s} {'vs Hard':>8s}  (worst case = lowest win rate against any net in the set)")
rows = []
for i in np.argsort(-xs):
    rows.append(dict(net=names[i], weight=float(xs[i]), worst=float(np.delete(A[i], i).min()), hard=o["hard"][names[i]]))
    print(f"{names[i]:14s} {xs[i]:7.3f} {rows[-1]['worst']:10.3f} {o['hard'][names[i]]:8.3f}")
best = max(range(n), key=lambda i: np.delete(A[i], i).min())
print(f"best single net by worst case: {names[best]} {np.delete(A[best], best).min():.3f}; mixture guarantee {guar:.3f}; mixture's expected win rate vs Hard AI about {float(xs @ np.array([o['hard'][k] for k in names])):.3f}")
if a.out:
    put_blob(a.out, dict(names=names, mixture=xs.tolist(), guarantee=float(guar), matrix=A.tolist(), rows=rows))
