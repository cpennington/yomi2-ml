"""Nash mixture over the latest island mains (2026-12-17, Cale: can mixing nets beat the best single net?). Test 1 of two (test 2, per-decision ensembling, needs a hub change).

  python python/mix_nash.py --nets D=...best.pt E=... F=... --games 256 --out data/full/mixnash.json

Every pair plays --games per seat (head to head, the panel's env), every net also plays Hard AI. The table A[i][j] (i's win rate against j, 0.5 on the diagonal) is solved as a symmetric
zero-sum game by multiplicative weights (python/payoff_mix.py's method). A mixture drawn at game start wins exactly the weighted mean of its members' results against any fixed
opponent, so the table is the whole test: the mixture's guarantee min_j sum_i x_i A[i][j] against the best single net's worst case min_j A[i][j], and the mixture's mean win rate against Hard AI.
Env: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50."""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import Hub
from hub_eval import plan
from nets import load_net

ap = argparse.ArgumentParser(); ap.add_argument("--nets", nargs="+", required=True); ap.add_argument("--games", type=int, default=256); ap.add_argument("--out", required=True)
a = ap.parse_args()
P = dict(x.split("=", 1) for x in a.nets); names = list(P); n = len(names)
hub = Hub(workdir=tempfile.mkdtemp(prefix="mixnash-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nets = {k: load_net(p, hub.F, hub.A, dev) for k, p in P.items()}


def rate(net, o, seed0):
    matches = [(o, seat, a.games, seed0 + 10_000 * seat) for seat in (0, 1)]
    specs, lseat, opp, wjob = plan(matches, 16, 4.0, is_net=lambda x: x.endswith(".pt"))
    res, _ = hub.play(net, specs, lseat, opp, k=64, record=False, seed=seed0)
    return float(np.mean([r["winner"] == matches[wjob[r["worker"]]][1] for r in res]))


A = np.full((n, n), 0.5); hard = {}; t0 = time.time()
for i in range(n):
    hard[names[i]] = rate(nets[names[i]], "builtin", 51_000_000)
    for j in range(i + 1, n):
        w = rate(nets[names[i]], P[names[j]], 52_000_000 + 1000 * i + j); A[i, j] = w; A[j, i] = 1 - w
    print(f"{names[i]}: Hard {hard[names[i]]:.3f}, row {np.round(A[i], 3).tolist()}  [{time.time() - t0:.0f}s]", flush=True)
x = np.ones(n) / n; y = x.copy(); xs = np.zeros(n); eta = 0.05
for t in range(200000):
    gx = A @ y; gy = A.T @ x
    x = x * np.exp(eta * (gx - gx.max())); x /= x.sum(); y = y * np.exp(-eta * (gy - gy.min())); y /= y.sum(); xs += x
mix = xs / xs.sum()
worst = A.min(1)   # a net's worst case in the set (the diagonal 0.5 is included, so it is capped at 0.5)
off = np.where(np.eye(n, dtype=bool), 9, A).min(1)
guar = float((mix @ A).min())
out = dict(names=names, A=A.tolist(), hard=hard, mix=dict(zip(names, mix.tolist())), mix_guarantee=guar, single_worst=dict(zip(names, off.tolist())), mix_vs_hard=float(mix @ np.array([hard[k] for k in names])), games=a.games)
json.dump(out, open(a.out, "w"), indent=1)
print("table (row beats column):"); print(" ".join(f"{k:>6s}" for k in [""] + names))
for i in range(n): print(" ".join([f"{names[i]:>6s}"] + [f"{A[i, j]:6.3f}" for j in range(n)]))
print("Nash mix:", {k: round(v, 3) for k, v in out["mix"].items()}, f"guarantee {guar:.3f} (value 0.5), mean vs Hard {out['mix_vs_hard']:.3f}")
print("best single net's worst case:", max(out["single_worst"].items(), key=lambda kv: kv[1]), "all:", {k: round(v, 3) for k, v in out["single_worst"].items()})
