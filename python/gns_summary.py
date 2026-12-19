"""Summarize gradient noise scale runs (queue job 0140): median B_simple per run, policy term (pg) and whole loss (all).

  python python/gns_summary.py data/mini/sweep-gns-h3 data/mini/sweep-gns-h5 data/full/exp/gns-probe.log
Mini folders: every gns.jsonl below them (mini_selfplay.py --gns). Full game: the arm's log (full_stream.py --gns lines).
Compare B_simple with the decisions per update: well below it, bigger batches waste games; above it, steps are noisy and a
lower learning rate (or a bigger batch) should help. The ratio between full game and mini says how far the mini's best
step size has to shrink (or its batch grow) to carry over.
"""
import glob, json, os, re, statistics, sys

skip = 5   # the first updates after a warm start are not typical
for p in sys.argv[1:]:
    if os.path.isdir(p):
        for f in sorted(glob.glob(os.path.join(p, "**", "gns.jsonl"), recursive=True)):
            rows = [json.loads(l) for l in open(f)][skip:]
            if not rows:
                continue
            med = lambda k: statistics.median(r[k] for r in rows if k in r)
            print(f"{os.path.relpath(os.path.dirname(f), p):40s} pg {med('gns_pg_B'):>12,.0f}  all {med('gns_all_B'):>12,.0f}"
                  f"  decisions/update {med('decisions'):>10,.0f}  minibatch {med('gns_all_minibatch'):,.0f}")
    else:
        pg, al, dec = [], [], []
        for l in open(p, errors="replace"):
            m = re.search(r"iter \d+: ([\d,]+) decisions.*noise scale pg ([\d,.a-z]+) all ([\d,.a-z]+)", l)
            if m:
                dec.append(float(m[1].replace(",", ""))); pg.append(float(m[2].replace(",", ""))); al.append(float(m[3].replace(",", "")))
        if pg[skip:]:
            print(f"{p:40s} pg {statistics.median(pg[skip:]):>12,.0f}  all {statistics.median(al[skip:]):>12,.0f}"
                  f"  decisions/update {statistics.median(dec[skip:]):>10,.0f}")
