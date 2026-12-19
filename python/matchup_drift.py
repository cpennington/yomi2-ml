"""How much an island's character matchup table changes from one round to the next, compared with pure sampling noise.

For each cell (row character, column character) the win rate p of round r and p0 of round r-1 have binomial errors; z = (p - p0) / sqrt(se^2 + se0^2).
If the table did not change, z has variance 1 and the mean of z^2 over cells is 1 (give or take sqrt(2 / cells)). The root of the excess of the
mean squared difference over the noise is the real average change per cell: drift = sqrt(max(0, mean(d^2) - mean(se^2 + se0^2))).
An island has plateaued when its drift falls to about 0.

  python python/matchup_drift.py data/full/fresh data/full/seedE data/full/zero [--label all]
Uses each round's main metrics.jsonl. Label 'all' pools every game type of the round (all rounds have it); a game type ("net vs net", ...)
comes from the matchups_by field, logged from 2026-12-11.
"""
import argparse, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--label", default="all"); ap.add_argument("--json", default=""); ap.add_argument("--source", default="db", choices=["db", "files"])
a = ap.parse_args()


def round_tables_db(d, label):
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from yomi import db as yomidb
    db = yomidb.connect(); out = {}
    for r, rel in yomidb.main_stages(db, d):
        M = out.setdefault(r, {})
        for k, v in yomidb.stage_cells(db, rel, label).items():
            c = M.setdefault(k, [0, 0]); c[0] += v[1]; c[1] += v[2]
    return {r: M for r, M in out.items() if M}


def round_tables(d, label):
    out = {}
    for run in sorted(glob.glob(os.path.join(d, "r*-*-main"))):
        r = registry.round_of(run); M = out.setdefault(r, {})
        for line in open(os.path.join(run, "metrics.jsonl")):
            if '"step"' not in line:
                continue
            o = json.loads(line)
            if label == "all":
                for k, v in o.get("games", {}).get("matchups", {}).items():   # [games, wins of A, wins of B, draws]
                    c = M.setdefault(k, [0, 0]); c[0] += v[1]; c[1] += v[2]
            else:
                for k, v in o.get("matchups_by", {}).get(label, {}).items():
                    c = M.setdefault(k, [0, 0]); c[0] += v[1]; c[1] += v[2]
    return {r: M for r, M in out.items() if M}


def table(M, chars):
    ix = {c: i for i, c in enumerate(chars)}; n = len(chars); W = np.zeros((n, n)); G = np.zeros((n, n))
    for k, (x0, x1) in M.items():
        i, j = (ix[c] for c in k.split("|")); W[i, j] += x0; W[j, i] += x1; G[i, j] += x0 + x1; G[j, i] += x0 + x1
    return W, G


res = {}
for d in a.dirs:
    if a.source == "db":
        from yomi import db as yomidb; yomidb.connect()
    T = round_tables_db(d, a.label) if a.source == "db" else round_tables(d, a.label)
    chars = sorted({c for M in T.values() for k in M for c in k.split("|")})
    prev = None; rows = []
    for r in sorted(T):
        W, G = table(T[r], chars)
        if prev is not None and r - 1 == prev[0]:
            W0, G0 = prev[1], prev[2]
            m = (G > 30) & (G0 > 30); m = np.triu(m, 1)    # each unordered pair once
            p, p0 = W[m] / G[m], W0[m] / G0[m]
            v = p * (1 - p) / G[m] + p0 * (1 - p0) / G0[m]
            z2 = (p - p0) ** 2 / v
            drift = float(np.sqrt(max(0.0, np.mean((p - p0) ** 2) - np.mean(v))))
            rows.append(dict(round=r, cells=int(m.sum()), mean_z2=float(z2.mean()), noise_sd=float(np.sqrt(np.mean(v))), drift=drift,
                             tol=float(np.sqrt(2.0 / m.sum()))))
        prev = (r, W, G)
    res[os.path.basename(d.rstrip("/"))] = rows
    print(f"== {d}")
    for x in rows:
        print(f"  round {x['round']:3d}: mean z2 {x['mean_z2']:.2f} (noise alone: 1.00 +- {x['tol']:.2f}), real change per cell {x['drift']:.3f} (noise sd {x['noise_sd']:.3f})")
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
