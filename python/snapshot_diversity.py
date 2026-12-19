"""How different are the nets of a league from each other? A cross-play table among the given nets, and what it says:

  transitivity   the share of the table's win-rate structure a single strength rating explains (Bradley-Terry fit of the logits). The rest is
                 the cyclic part: A beats B beats C beats A. A pool of one style is all rating; a pool with several styles has a cyclic part.
  cycles         the number of triples A > B > C > A (each win rate above 0.55): the intransitive structure itself.
  game length    mean turns of its games.
(Characters are dealt by the game seed, not chosen, so they say nothing about style: no character statistics here.)

  python python/snapshot_diversity.py name=path ... [--games 256] [--out data/full/diversity.json]

The same games, seeds and seats for every pair (both seats, `--games` each). Written 2026-12-14 for the question whether the plateaus come from
too few styles in the pool (exploiter snapshots, random-start exploiters).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_eval


def bt_fit(P, iters=500):
    """Bradley-Terry strengths from a win-rate table P (P[i][j] = i's win rate against j), by the standard MM updates."""
    n = len(P)
    W = np.nan_to_num(np.asarray(P, float)); np.fill_diagonal(W, 0)
    s = np.ones(n)
    for _ in range(iters):
        new = np.empty(n)
        for i in range(n):
            den = sum((W[i, j] + W[j, i]) / (s[i] + s[j]) for j in range(n) if j != i)
            new[i] = max(W[i].sum(), 1e-9) / max(den, 1e-12)
        s = new / np.exp(np.mean(np.log(new)))
    return np.log(s)


def cycles(P, thr=0.55):
    n = len(P); c = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if i < j and i < k and len({i, j, k}) == 3 and P[i][j] > thr and P[j][k] > thr and P[k][i] > thr:
                    c += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", help="name=path[:feature_limit]")
    ap.add_argument("--games", type=int, default=256, help="games per seat per pair")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/full/diversity.json")
    a = ap.parse_args()
    specs = [hub_eval.parse(s) for s in a.nets]
    names = [s[0] for s in specs]; n = len(specs)
    ev = hub_eval.HubEval(workers=a.workers)
    P = np.full((n, n), np.nan); turns = [[] for _ in range(n)]
    try:
        for i, (nm, path, lim) in enumerate(specs):
            t0 = time.time()
            others = [j for j in range(n) if j != i]
            matches = [((specs[j][1], specs[j][2]), seat, a.games, 20_000_000) for j in others for seat in (0, 1)]
            res = ev.play((path, lim), matches)
            for k, j in enumerate(others):
                P[i, j] = float(np.mean([hub_eval.rate(res[2 * k], 0), hub_eval.rate(res[2 * k + 1], 1)]))
            for k, seat in [(k, s) for k in range(len(others)) for s in (0, 1)]:
                for r in res[2 * k + seat]:
                    turns[i].append(r["turns"])
            print(f"{nm}: done [{time.time() - t0:.0f}s]", flush=True)
    finally:
        ev.close()
    r = bt_fit(P)
    logit = lambda p: np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))
    L = logit(np.nan_to_num(P, nan=0.5)); np.fill_diagonal(L, 0)
    fit = r[:, None] - r[None, :]
    resid = L - fit
    mask = ~np.eye(n, dtype=bool)
    transitive = 1 - float((resid[mask] ** 2).sum() / max((L[mask] ** 2).sum(), 1e-9))
    out = {"names": names, "win": np.round(P, 3).tolist(), "bt_rating": np.round(r, 3).tolist(), "transitive_share": round(transitive, 4),
           "cycles": cycles(np.nan_to_num(P, nan=0.5)), "mean_turns": [round(float(np.mean(t)), 2) for t in turns], "games_per_seat": a.games, "t": time.time()}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"transitive share of the cross-play table {transitive:.3f} (1 = one strength explains it all); {out['cycles']} cycles of three nets")
    w = max(len(x) for x in names)
    print(" " * w, *[f"{x[:6]:>7s}" for x in names], "  BT   turns")
    for i in range(n):
        print(f"{names[i]:{w}s}", *[("    -  " if i == j else f"{P[i, j]:7.2f}") for j in range(n)], f"{r[i]:+5.2f}", f"{out['mean_turns'][i]:5.1f}")


if __name__ == "__main__":
    main()
