"""Pool per-net matchup files (python/char_breakdown.py --out, which now carries `pairs`) into one table: the win rate of
a net playing character i against Hard AI's character j, pooled over the nets given, with the games behind each cell.

  python python/matchups.py --out data/full/exp/matchups/pooled.json data/full/exp/matchups/D-r27.json ...
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("files", nargs="+")
a = ap.parse_args()
W = G = None
for f in a.files:
    p = json.load(open(f))["pairs"]
    chars = p["chars"]; w = np.array(p["wins"]); g = np.array(p["games"])
    W = w if W is None else W + w; G = g if G is None else G + g
rate = W / np.maximum(G, 1)
se = np.sqrt(np.maximum(rate * (1 - rate), 1e-9) / np.maximum(G, 1))
out = dict(chars=chars, rate=rate.tolist(), games=G.tolist(), se=se.tolist(), nets=a.files, overall=float(W.sum() / G.sum()),
           mine=[float(W[i].sum() / max(G[i].sum(), 1)) for i in range(len(chars))], theirs=[float(W[:, j].sum() / max(G[:, j].sum(), 1)) for j in range(len(chars))])
json.dump(out, open(a.out, "w"), indent=1)
print(f"{len(a.files)} nets, {int(G.sum())} games, overall {out['overall']:.3f}, mean cell se {se.mean():.3f}")
