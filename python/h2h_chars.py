"""Head to head of two nets, by character: net A plays net B in both seats on fixed seeds; the win rate of A by its own character,
by B's character, and the full matchup table (A's character x B's character), with the games behind each cell.

  python python/h2h_chars.py --a D=data/full/fresh/r29-reader-main/ema.pt --b F=data/full/zero/r11-reader-main/ema.pt --games 8192 --out out.json
Run with YOMI_ORACLE= (as panel.py/ladder.py are run). The games play on the GPU hub (python/hub_eval.py)."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_eval

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--games", type=int, default=4096, help="per seat"); ap.add_argument("--out", default="")
a = ap.parse_args()
na, pa = a.a.split("=", 1); nb, pb = a.b.split("=", 1)
ev = hub_eval.HubEval()
try:
    res = ev.play((pa, 0), [((pb, 0), s, a.games, 13_000_000) for s in (0, 1)])
finally:
    ev.close()
chars = json.load(open("data/full/vocab.json"))["characters"]; nc = len(chars)
rows = np.array([(r[f"c{seat}"], r[f"c{1 - seat}"], r["winner"] == seat) for seat in (0, 1) for r in res[seat]], dtype=np.int64)
W = np.zeros((nc, nc)); G = np.zeros((nc, nc))
for i, j, w in rows:
    W[i, j] += w; G[i, j] += 1
print(f"{na} vs {nb}: {na} wins {rows[:, 2].mean():.3f} of {len(rows)} games (se {np.sqrt(0.25 / len(rows)):.3f})")
mine = {chars[i]: (W[i].sum() / max(G[i].sum(), 1), int(G[i].sum())) for i in range(nc)}
theirs = {chars[j]: (W[:, j].sum() / max(G[:, j].sum(), 1), int(G[:, j].sum())) for j in range(nc)}
print(f"{'character':12s} {na + ' plays it':>12s} {nb + ' plays it (' + na + ' wins)':>26s}")
for c in sorted(mine, key=lambda c: mine[c][0]):
    print(f"{c:12s} {mine[c][0]:12.3f} {theirs[c][0]:26.3f}")
if a.out:
    json.dump(dict(a=na, b=nb, chars=chars, wins=W.tolist(), games=G.tolist(), overall=float(rows[:, 2].mean())), open(a.out, "w"))
