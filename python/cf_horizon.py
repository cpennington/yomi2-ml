"""Which horizon of the counterfactual rollouts predicts winning? Per branched decision, option means of the damage balance after 1, 2, 3, 4 combats (cumulative) and of
the rollout's win; correlation of each score with the win across options within a decision (decision mean removed).   python python/cf_horizon.py cfnet-E.tsv ..."""
import sys, collections
import numpy as np

S = {k: [] for k in ("h1", "h2", "h3", "h4", "d2", "d3", "d4", "win")}
for path in sys.argv[1:]:
    cur = None; dec = collections.defaultdict(lambda: collections.defaultdict(list))
    blocks = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 20 or f[10] != "1" or f[19] == "-1" or "x" in f[16:19]: continue
        key = (f[0], f[1], f[2], f[3], f[15])
        if cur is None or cur[0] != key or (f[5] == "0" and f[4] in cur[1] and cur[2] != f[4]):
            cur = [key, {}, None]; blocks.append(cur)
        cur[2] = f[4]
        h1 = (float(f[7]) - float(f[9])) - (float(f[6]) - float(f[8]))
        cur[1].setdefault(f[4], []).append((h1, float(f[16]), float(f[17]), float(f[18]), float(f[19])))
    for b in blocks:
        o = {k: np.mean(v, 0) for k, v in b[1].items() if len(v) >= 3}
        if len(o) < 2: continue
        M = np.array(list(o.values())); M = M - M.mean(0)
        for i in range(len(M)):
            h1, h2, h3, h4, w = M[i]
            S["h1"].append(h1); S["h2"].append(h2); S["h3"].append(h3); S["h4"].append(h4); S["win"].append(w)
            S["d2"].append(h2 - h1); S["d3"].append(h3 - h2); S["d4"].append(h4 - h3)
n = len(S["win"])
print(f"{n} (decision, option) points over {len(sys.argv)-1} files; correlation with the rollout's win, option means within a decision")
for k in ("h1", "h2", "h3", "h4", "d2", "d3", "d4"):
    print(f"  {k}: {np.corrcoef(S[k], S['win'])[0,1]:+.3f}")
X = np.array([S["h1"], S["d2"], S["d3"], S["d4"]]).T; y = np.array(S["win"])
w, *_ = np.linalg.lstsq(X, y, rcond=None)
print("regression of win on per-combat damage (combats 1..4): weights", np.round(w, 4), " ratio to combat 1:", np.round(w / w[0], 2), f" R^2 {1 - ((y - X @ w) ** 2).sum() / (y ** 2).sum():.3f}")
