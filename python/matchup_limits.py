"""Limits on the true value of every character matchup, from exploiters (2026-12-24, Cale: "use per-character or per-matchup exploiter win rates (compared to net win rates) to put
wider confidence intervals on uncertain matches").

Character A's chance against B under optimal play on both sides lies between what our net still wins with A when the exploiter plays B (a lower limit: a perfect opponent would leave our net
no more than A is worth) and what an exploiter wins with A when our net plays B (an upper limit). Both hold for a perfect exploiter; a real one leaves the range too narrow, never too wide
(apart from chance). So a favorite that holds over the range holds against these exploiters, not for certain. Any net can set a limit. Of several exploiters of one net the one that wins more counts, cell by cell; of several nets the tightest limit counts.

With gems (Cale, the same day): both characters and both gems make 17,424 cells, about 11 deals each, so the exploiter's win rate is fitted over all of them: a logistic model with an effect for
each character and gem, and for every pair of the four, the pairs shrunk (how much is chosen on held-out deals). The limits then hold for every pairing with gems, and a character matchup's own
range is the value of the 6x6 gem game (both pick without seeing the other's gem, python/gem_chart.py solve) on the lower and on the upper table: its value rises with every cell, so it stays between.

  python python/matchup_limits.py --out matchup-limits T8=swap-map-t8-e,swap-map-t8-f D56=swap-map-d56-e,swap-map-d56-f     # names of swap_test.py --map results
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def design(cells, n, k):
    """The 0/1 columns of cells (rows c, o, g, h): one constant, the four main effects, then the six pairs. Returns (rows x 11: the columns that are 1, the group of each column: -1 constant,
    0 main, 1 character pair, 2 pairs with a gem)."""
    c, o, g, h = np.asarray(cells, int).T; ix, group = [np.zeros(len(c), int)], [-1]
    for at, size, kind in ((c, n, 0), (o, n, 0), (g, k, 0), (h, k, 0), (c * n + o, n * n, 1), (c * k + g, n * k, 2), (o * k + h, n * k, 2), (c * k + h, n * k, 2), (o * k + g, n * k, 2), (g * k + h, k * k, 2)):
        ix.append(at + len(group)); group += [kind] * size
    return np.stack(ix, 1), np.array(group)


def predict(X, b):
    return 1 / (1 + np.exp(-b[X].sum(1)))


def fit(X, group, deals, wins, pull, iters=8):
    """The coefficients of a logistic model with a ridge per group (pull: main effects, character pairs, pairs with a gem). wins may hold halves (draws)."""
    P, m = len(group), X.shape[1]; lam = np.where(group < 0, 1e-6, np.take(pull, np.maximum(group, 0))); b = np.zeros(P)
    cell = (X[:, :, None] * P + X[:, None, :]).reshape(-1)   # every pair of a row's columns, for the sums of the normal equations
    for _ in range(iters):
        p = predict(X, b); w = deals * np.maximum(p * (1 - p), 1e-4)
        H = np.bincount(cell, np.repeat(w, m * m), P * P).reshape(P, P); H[np.diag_indices(P)] += lam
        step = np.linalg.solve(H, np.bincount(X.reshape(-1), np.repeat(wins - deals * p, m), P) - lam * b); b = b + step
        if np.abs(step).max() < 1e-4:
            break
    return b


def loss(p, deals, wins):
    return float(-(wins * np.log(p) + (deals - wins) * np.log(1 - p)).sum() / deals.sum())


def choose_pull(X, group, deals, wins, grid=(10.0, 30.0, 100.0, 300.0), seed=1):
    """The two pulls that predict best on a random half of the deals held out (the main effects keep 1)."""
    rng = np.random.default_rng(seed); w = np.round(wins).astype(int); d = deals.astype(int)
    d1 = rng.binomial(d, 0.5); w1 = np.array([rng.hypergeometric(a, b - a, m) if m else 0 for a, b, m in zip(w, d, d1)])
    keep = d1 > 0; test = d - d1 > 0; out = {}
    for a in grid:
        for g in grid:
            p = predict(X[test], fit(X[keep], group, d1[keep], w1[keep], (1.0, a, g))); out[a, g] = loss(p, (d - d1)[test], (w - w1)[test])
    best = min(out, key=out.get); flat = loss(np.full(test.sum(), w1.sum() / d1.sum()), (d - d1)[test], (w - w1)[test])
    print(f"pull on character pairs {best[0]:g}, on gem pairs {best[1]:g}: held-out log-loss {out[best]:.4f} (one win rate for all: {flat:.4f}; no gem pairs, nearly: {fit_free(X, group, d1, w1, d - d1, w - w1, best[0]):.4f})")
    return 1.0, *best


def fit_free(X, group, d1, w1, d2, w2, a):
    keep, test = d1 > 0, d2 > 0
    return loss(predict(X[test], fit(X[keep], group, d1[keep], w1[keep], (1.0, a, 1e6))), d2[test], w2[test])


def gem_limits(maps, pull, n, k):
    """maps: the "cells" of one net's exploiters. (low, high), arrays [a, b, gem of a, gem of b] of a's chance: high = the best exploiter's with a, low = what it leaves with b."""
    every = np.array([(c, o, g, h) for c in range(n) for o in range(n) for g in range(k) for h in range(k)]); X, _ = design(every, n, k); best = None
    for cells in maps:
        v = np.array(cells, float); Xc, group = design(v[:, :4], n, k)
        p = predict(X, fit(Xc, group, v[:, 4], v[:, 6], pull)).reshape(n, n, k, k); best = p if best is None else np.maximum(best, p)
    return 1 - best.transpose(1, 0, 3, 2), best


def gem_values(W):
    """a's value when both pick their gem at once, for a stack of tables [table, gem of a, gem of b]. The solver's two bounds are under 0.002 apart (2026-12-24: 1,000 steps of the slow solver
    were not enough, its lower bound was up to 0.04 low)."""
    from gem_chart import solve_batch
    return solve_batch(np.asarray(W, float), iters=6000, eta=0.5)[0]


def net_limits(maps):
    """maps: [{"A vs B": [deals, the net's own win rate with A against itself, gain, se]}], one an exploiter of the same net.
    {(A, B): (point, low, high)} for every ordered pair; point: the net against itself, both ways."""
    win = lambda a, b: max(m[f"{a} vs {b}"][1] + m[f"{a} vs {b}"][2] for m in maps)   # an exploiter with a, the net with b
    own = lambda a, b: maps[0][f"{a} vs {b}"][1]
    pairs = [tuple(k.split(" vs ")) for k in maps[0]]
    return {(a, b): ((own(a, b) + 1 - own(b, a)) / 2, 1 - win(b, a), win(a, b)) for a, b in pairs if f"{b} vs {a}" in maps[0]}


def combine(nets):
    """nets: {name: net_limits(...)}. {(A, B): (mean point, highest low, lowest high)}."""
    L = list(nets.values())
    return {k: (sum(n[k][0] for n in L) / len(L), max(n[k][1] for n in L), min(n[k][2] for n in L)) for k in L[0]}


def report(name, lim, se):
    v = [(a, b, *x) for (a, b), x in lim.items() if a < b]; w = sorted(x[4] - x[3] for x in v)
    lop = [x for x in v if abs(x[2] - 0.5) > 0.1]; sure = [x for x in v if x[3] > 0.5 + 2 * se or x[4] < 0.5 - 2 * se]
    print(f"{name}: {len(v)} matchups, range {sum(w) / len(w):.3f} wide on average ({w[len(w) // 10]:.3f} to {w[-len(w) // 10]:.3f}); {len(lop)} look lopsided (over 60:40), "
          f"in {len(sure)} the favorite holds over the whole range (2 se = {2 * se:.3f})")
    return v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
    from yomi.db import connect, put_blob
    db = connect(); nets, raw, se = {}, {}, 0.0
    for spec in a.nets:
        n, names = spec.split("=", 1); maps = []
        for m in names.split(","):
            j = json.loads(db.execute("SELECT body FROM blobs WHERE name=?", (f"full/exp/{m}.json",)).fetchone()[0]); maps.append(j["map"]["matchup"])
            if "cells" in j:
                raw.setdefault(n, []).append(j["cells"]); chars, gems = j["chars"], j["gems"][:6]
        d = [x[0] for x in maps[0].values()]; se = max(se, 0.5 / math.sqrt(sum(d) / len(d)))
        nets[n] = net_limits(maps); report(n, nets[n], se)
    both = combine(nets); v = sorted(report("together", both, se), key=lambda x: x[4] - x[3])
    for x in v[:12] + v[-12:]:
        print(f"  {x[0] + ' vs ' + x[1]:28} net {x[2]:.2f}  between {x[3]:.2f} and {x[4]:.2f}")
    extra = {}
    if raw:   # the same with gems, by the fitted model
        nc, ng = len(chars), len(gems); v = np.array(next(iter(raw.values()))[0], float); X, group = design(v[:, :4], nc, ng); pull = choose_pull(X, group, v[:, 4], v[:, 6])
        lim = [gem_limits(m, pull, nc, ng) for m in raw.values()]; low, high = np.max([l for l, _ in lim], 0), np.min([h for _, h in lim], 0)
        width = (high - low)[np.triu_indices(nc, 1)]; print(f"with gems: a pairing's range {width.mean():.3f} wide on average; the gem moves a matchup's middle by {np.std((high + low) / 2, axis=(2, 3)).mean():.3f} (standard deviation)")
        ix = [(i, j) for i in range(nc) for j in range(nc) if i != j]; lo, hi = (gem_values([t[p] for p in ix]) for t in (low, high))
        best = {f"{chars[i]} vs {chars[j]}": (float(l), float(h)) for (i, j), l, h in zip(ix, lo, hi)}
        w = [h - l for l, h in best.values()]; print(f"with the best gems on both sides: range {np.mean(w):.3f} wide on average; {sum(l > 0.5 for l, _ in best.values())} of {len(best) // 2} matchups where a favorite holds over the whole range, {sum(l > 0.55 for l, _ in best.values())} with 0.05 to spare")
        extra = dict(chars=chars, gems=gems, low=np.round(low, 4).tolist(), high=np.round(high, 4).tolist(), best_gems=best)
    put_blob(f"data/full/exp/{a.out}.json", dict(extra, se=se, nets={n: {f"{k[0]} vs {k[1]}": x for k, x in l.items()} for n, l in nets.items()}, together={f"{k[0]} vs {k[1]}": x for k, x in both.items()}))


if __name__ == "__main__":
    main()
