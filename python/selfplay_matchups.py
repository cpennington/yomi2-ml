"""Character matchup table from the league's own games, split by game type (needs rounds trained after full_stream.py started
logging `matchups_by`, 2026-12-11): win rate of the row character against the column character, pooled over the runs given.

  python python/selfplay_matchups.py --label "net vs net" --out data/full/exp/matchups/selfplay-E.json data/full/seedE/r07-reader-main ...
Labels: "net vs net" (the net against itself, both seats), "net vs past net", "net vs hard".
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--label", default="net vs net"); ap.add_argument("--out", required=True); ap.add_argument("--source", default="db", choices=["db", "files"]); ap.add_argument("runs", nargs="+")
a = ap.parse_args()
M = {}
if a.source == "db":   # the database (python/yomidb.py), brought up to date first
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from yomi import db as yomidb
    yomidb.connect(); db = yomidb.connect()
    for run in a.runs:
        for k, v in yomidb.stage_cells(db, run, a.label).items():
            c = M.setdefault(k, [0, 0, 0, 0])
            for i in range(4):
                c[i] += v[i]
else:
  for run in a.runs:
    for line in open(os.path.join(run, "metrics.jsonl")):
        if '"matchups_by"' not in line:
            continue
        for k, v in json.loads(line)["matchups_by"].get(a.label, {}).items():
            c = M.setdefault(k, [0, 0, 0, 0])
            for i in range(4):
                c[i] += v[i]
chars = sorted({c for k in M for c in k.split("|")}); ix = {c: i for i, c in enumerate(chars)}; n = len(chars)
W = np.zeros((n, n)); G = np.zeros((n, n))
for k, (g, x0, x1, d) in M.items():
    i, j = (ix[c] for c in k.split("|")); W[i, j] += x0; W[j, i] += x1; G[i, j] += x0 + x1; G[j, i] += x0 + x1
rate = np.where(G > 0, W / np.maximum(G, 1), np.nan)
json.dump(dict(chars=chars, label=a.label, rate=np.where(np.isnan(rate), None, rate).tolist(), games=G.tolist(), runs=a.runs,
               rowavg={c: float(W[i].sum() / max(G[i].sum(), 1)) for i, c in enumerate(chars)}), open(a.out, "w"), indent=1)
print(f"{len(a.runs)} runs, {int(G.sum() / 2)} '{a.label}' games, {n} characters")
