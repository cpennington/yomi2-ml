"""Summarise `Yomi.Headless counterfactual` output (see src/Yomi.Headless/Counterfactual.cs): per in-between decision, how far apart are the options' mean
damage (dealt minus taken over the next combat) compared with the repeat-to-repeat noise.  python python/cf_analyse.py cf.tsv"""
import sys, collections
import numpy as np

blocks = []; cur = None
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split("\t")
    game, turn, phase, n, opt, rep = f[0], f[1], f[2], int(f[3]), f[4], int(f[5])
    l0, l1, a0, a1, reached = float(f[6]), float(f[7]), float(f[8]), float(f[9]), f[10] == "1"
    key = (game, turn, phase, n)
    if cur is None or cur["key"] != key or (rep == 0 and opt == cur["first"] and len(cur["rows"]) > 0 and cur["rows"][-1][0] != opt and opt in cur["seen"]):
        cur = {"key": key, "first": opt, "rows": [], "seen": set()}; blocks.append(cur)
    cur["seen"].add(opt)
    if reached:
        cur["rows"].append((opt, (l1 - a1) - (l0 - a0)))
by = collections.defaultdict(list)
allmean = []
for b in blocks:
    o = collections.defaultdict(list)
    for opt, v in b["rows"]: o[opt].append(v)
    o = {k: v for k, v in o.items() if len(v) >= 2}
    if len(o) < 2: continue
    means = np.array([np.mean(v) for v in o.values()]); noise = np.mean([np.var(v, ddof=1) / len(v) for v in o.values()])
    between = float(np.var(means, ddof=1))
    by[b["key"][2]].append((len(o), float(means.max() - means.min()), between, noise))
print(f"{sum(len(v) for v in by.values())} decisions; damage = my life taken off them minus mine, over the next combat")
print("phase  decisions  options  spread(best-worst)  between-option var  noise var  excess  share where spread > 2 sd of noise")
tot = []
for ph, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    a = np.array(v)
    big = np.mean(a[:, 1] > 2 * np.sqrt(a[:, 3] * 2))
    print(f"{ph:>5}  {len(v):9d}  {a[:,0].mean():7.1f}  {a[:,1].mean():18.2f}  {a[:,2].mean():18.2f}  {a[:,3].mean():9.2f}  {a[:,2].mean()-a[:,3].mean():6.2f}  {big:6.0%}")
    tot.extend(v)
a = np.array(tot)
print(f"all: spread {a[:,1].mean():.2f} life points, between var {a[:,2].mean():.2f} vs noise {a[:,3].mean():.2f}; spread clearly above noise in {np.mean(a[:,1] > 2*np.sqrt(a[:,3]*2)):.0%}")

# which option types help: mean advantage over the decision's average, per option name (phase 12 is the main phase; others listed by phase)
adv = collections.defaultdict(list)
for b in blocks:
    o = collections.defaultdict(list)
    for opt, v in b["rows"]: o[opt].append(v)
    o = {k: v for k, v in o.items() if len(v) >= 2}
    if len(o) < 2: continue
    base = np.mean([np.mean(v) for v in o.values()])
    for k, v in o.items():
        name = k.split(" ")[0] if k.startswith(("play", "click")) else k
        adv[(b["key"][2], name)].append(np.mean(v) - base)
print("\nmean damage advantage of an option over the average option at its decision (life points), by phase and option type")
for (ph, name), v in sorted(adv.items(), key=lambda kv: -len(kv[1]))[:22]:
    print(f"phase {ph:>3} {name:22s} n={len(v):5d}  {np.mean(v):+.2f}  (sd {np.std(v):.2f})")
