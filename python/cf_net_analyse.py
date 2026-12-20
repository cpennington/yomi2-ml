"""A net's in-between choices against the other options (see src/Yomi.Headless/Counterfactual.cs; rows from selfplay-serve --cf-out).
Per branched decision: mean damage (dealt minus taken, to the end of the next combat, builtin-AI continuation) of each option; compare the option the net chose
with the average option and the best one. Also what the choice leaves in hand at the next reveal (blocks + dodges).   python python/cf_net_analyse.py cfnet-E.tsv [more.tsv ...]"""
import sys, collections
import numpy as np


def load(path):
    blocks = []; cur = None
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 16 or f[10] != "1": continue
        key = (f[0], f[1], f[2], f[3], f[15])
        if cur is None or cur["key"] != key or (f[5] == "0" and f[4] in cur["opts"] and cur["last"] != f[4]):
            cur = {"key": key, "opts": {}, "last": None, "phase": f[2]}; blocks.append(cur)
        cur["last"] = f[4]
        o = cur["opts"].setdefault(f[4], {"dmg": [], "bd": []})
        o["dmg"].append((float(f[7]) - float(f[9])) - (float(f[6]) - float(f[8]))); o["bd"].append(int(f[11]) + int(f[12]))
    return blocks


for path in sys.argv[1:]:
    B = load(path); rows = []
    for b in B:
        o = {k: (np.mean(v["dmg"]), np.mean(v["bd"])) for k, v in b["opts"].items() if len(v["dmg"]) >= 3}
        ch = b["key"][4]
        if len(o) < 2 or ch not in o: continue
        d = np.array([v[0] for v in o.values()]); bd = np.array([v[1] for v in o.values()])
        rows.append((b["phase"], o[ch][0] - d.mean(), d.max() - o[ch][0], float(o[ch][0] >= d.max() - 1e-9), o[ch][1] - bd.mean(), bd.max() - bd.min(), len(o)))
    R = np.array([r[1:] for r in rows], float); ph = np.array([r[0] for r in rows])
    print(f"\n{path}: {len(rows)} decisions with a chosen option and 2+ options")
    print(f"  chosen option vs the average option: {R[:,0].mean():+.2f} life; shortfall to the best option {R[:,1].mean():.2f}; chose the best {R[:,2].mean():.0%} (random choice would be {np.mean(1/R[:,5]):.0%})")
    print(f"  blocks+dodges in hand at the next reveal: chosen vs average option {R[:,3].mean():+.2f} cards (best-to-worst option differ by {R[:,4].mean():.2f} cards)")
    for p in sorted(set(ph), key=lambda x: -np.sum(ph == x))[:7]:
        m = ph == p
        print(f"  phase {p:>3} n={m.sum():5d}: chosen vs average {R[m,0].mean():+.2f}, shortfall {R[m,1].mean():.2f}, chose best {R[m,2].mean():.0%} (random {np.mean(1/R[m,5]):.0%}), blodge {R[m,3].mean():+.2f}")
