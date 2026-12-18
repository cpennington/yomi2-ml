"""Dry run: which pool nets would a near-duplicate rule thin out? Read-only (changes nothing in training).

A main's behavior is its panel row (win rate against the 9 panel opponents, 512 games each, noise about 0.022 a cell) from the run database.
Newest first, a main is kept when its row differs from every kept main's by at least --thr in mean absolute win rate; otherwise it is a near-duplicate of
a newer kept one. The newest --keep-last rounds, other islands' champions and guests are never thinned. Nets without a panel row count as kept (unknown).
  python python/pool_thin_dryrun.py [--thr 0.035] [--keep-last 3]"""
import argparse, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry
from yomi.db import connect

ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=0.035); ap.add_argument("--keep-last", type=int, default=3)
a = ap.parse_args()
db = connect()
rows = {}
for pid, path in db.execute("select id, path from panel where path is not null"):
    v = {o: w for o, w in db.execute("select opp, win from panel_opp where panel_id=?", (pid,))}
    if len(v) >= 8:
        rows[os.path.normpath(path).replace("\\", "/")] = v   # a later panel of the same net overwrites an earlier one
opps = sorted({o for v in rows.values() for o in v})
def vec(p):
    v = rows.get(os.path.normpath(p).replace("\\", "/"))
    return None if v is None or any(o not in v for o in opps) else np.array([v[o] for o in opps])
def rnd(p):
    m = re.search(r"/r(\d+)-", p.replace("\\", "/")); return int(m.group(1)) if m else 0

print(f"threshold {a.thr} mean abs win-rate difference over {len(opps)} panel opponents; newest {a.keep_last} rounds kept")
tot = [0, 0]
for I, me in registry.ISLANDS.items():
    last = 1 + max([rnd(p) for p in registry.finished_rounds(me["dir"], 999)] or [0])
    pool = registry.pool_for(I, last)
    guests = set(registry.guests(I, last)); base = set(registry.BASE)
    own = [p for p in pool if p not in guests and p not in base and rnd(p) and me["dir"] in p.replace("\\", "/")]
    top = max((rnd(p) for p in own), default=0)
    kept, thinned, unknown, prot = [], [], 0, 0
    for p in sorted(own, key=rnd, reverse=True):
        v = vec(p)
        if rnd(p) > top - a.keep_last or "exploiter" in p: prot += 1; kept.append((p, v)); continue
        if v is None: unknown += 1; kept.append((p, v)); continue
        if any(w is not None and np.abs(v - w).mean() < a.thr for _, w in kept): thinned.append(p)
        else: kept.append((p, v))
    n = len(pool)
    print(f"{I}: pool {n} ({len(own)} own mains; {prot} protected, {unknown} without a panel row); would thin {len(thinned)} -> {n - len(thinned)}"
          + (f"; thinned rounds {sorted(rnd(p) for p in thinned)}" if thinned and len(thinned) < 40 else ""))
    tot[0] += n; tot[1] += len(thinned)
print(f"all islands: {tot[0]} pool slots, {tot[1]} would be thinned")
