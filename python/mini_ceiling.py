"""How much exploit does a set of 12 games allow against an opponent the learner has never met? (queue job 0295, 2026-12-16, Cale)

The in-context transformer captures about nothing against held-out flaws (docs/research-log.md 2026-12-11 and 12-15). Is that the net's fault or the information's? This is a
reference with no network at all: a mean-field plug-in learner. After k games it has seen the opponent take each of its decisions about k x (the probability the game reaches that
info set) times, so its estimate of the opponent at an info set is a blend of the equilibrium (prior weight M) and the opponent's true policy (weight = expected visits), and it
plays the exact best response to that estimate. It is optimistic: no sampling noise, it knows the family of flaws is "close to the equilibrium", and it uses every observation
perfectly. Scored like the transformer: share = (value - floor) / (ceiling - floor), seat-averaged, per opponent, for the training and the held-out opponents.

  python python/mini_ceiling.py --out data/mini/incontext/ceiling-plugin [--every 3] [--limit 0]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_opponents import Game, family, br_policy, seat_value


def visits(G, opp):
    """Probability per game that each info set of the opponent is reached when the learner plays the equilibrium against it (seat-averaged)."""
    t = G.t; v = np.zeros(G.nI)
    for seat in (0, 1):
        pe = t.edge_probs(G.eq, opp) if seat == 0 else t.edge_probs(opp, G.eq)
        rch = t.reach(pe)
        dn = np.nonzero((t.type == 2) & (t.player == 1 - seat))[0]
        v += np.bincount(t.infoset[dn], weights=rch[dn], minlength=G.nI) / 2
    return v


def sample_counts(G, pol, v, k, rng):
    """Observed opponent decisions after k games: visits per info set ~ Poisson(k * rate), actions ~ Multinomial(visits, pol)."""
    N = rng.poisson(k * v)
    C = np.zeros_like(pol)
    for i in np.nonzero(N > 0)[0]:
        C[i] = rng.multinomial(N[i], pol[i] / pol[i].sum())
    return N, C


def fit_tilt(G, N, C, ridge, steps=60):
    """Maximum likelihood (ridge) of one log-weight per vocab action: q(a|I) = eq(a|I) exp(w_a) / Z_I."""
    w = np.zeros(C.shape[1])
    for _ in range(steps):
        q = G.norm(G.eq * np.exp(w)[None, :])
        g = (C - N[:, None] * q).sum(0) - ridge * w
        h = (N[:, None] * q * (1 - q)).sum(0) + ridge + 1e-6
        w = np.clip(w + g / h, -4, 4)
    return G.norm(G.eq * np.exp(w)[None, :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini/v1/dataset")
    ap.add_argument("--opponents", default="data/mini/opponents-v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=3, help="score every n-th training opponent (all held-out ones are scored)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prior", type=float, nargs="+", default=[1.0, 4.0], help="prior weights M (visits worth of equilibrium)")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 6, 9, 11], help="games observed before the scored game")
    ap.add_argument("--sampled", type=int, default=0, help="R > 0: instead of expected observations, R random observation sets per opponent and k (Poisson visits, multinomial actions), "
                    "with two estimators: 'tilt' (maximum likelihood of one log-weight per action on the equilibrium, ridge --ridge, the family's own form) and 'free' (per info set blend with the equilibrium, prior --prior)")
    ap.add_argument("--ridge", type=float, default=0.3)
    a = ap.parse_args()
    t0 = time.time()
    G = Game(a.data)
    fam = family(G)
    info = {r["name"]: r for r in json.load(open(a.opponents))["rows"]}
    picked = [f for i, f in enumerate(fam) if f[4] or i % a.every == 0]
    if a.limit:
        picked = picked[:a.limit]
    rows = []
    for name, kind, params, pol, held in picked:
        floor, ceil = info[name]["floor"], info[name]["ceiling"]
        v = visits(G, pol)[:, None]
        shares = {}
        if a.sampled:
            rng = np.random.default_rng(hash(name) % (2 ** 32))
            vv = visits(G, pol)
            for k in a.ks:
                acc = {"tilt": [], "free": []}
                for _ in range(a.sampled):
                    N, C = sample_counts(G, pol, vv, k, rng)
                    acc["tilt"].append(fit_tilt(G, N, C, a.ridge))
                    n = N[:, None]; acc["free"].append(G.norm((G.eq * a.prior[0] + C) / (a.prior[0] + n)))
                for kind_, ests in acc.items():
                    vals = [(seat_value(G, br_policy(G, e), pol) - floor) / (ceil - floor) for e in ests] if ceil - floor > 1e-9 else [None]
                    shares[f"{kind_}-k{k}"] = float(np.mean(vals)) if vals[0] is not None else None
        for M in ([] if a.sampled else a.prior):
            for k in a.ks:
                n = k * v
                est = G.norm(G.eq + (n / (n + M)) * (pol - G.eq))
                val = seat_value(G, br_policy(G, est), pol)
                shares[f"M{M:g}-k{k}"] = float((val - floor) / (ceil - floor)) if ceil - floor > 1e-9 else None
        rows.append(dict(name=name, kind=kind, held_out=bool(held), gap=ceil - floor, shares=shares))
        print(f"{name:16s} {'held' if held else '    '} gap {ceil - floor:+.3f}  " + "  ".join(f"{k} {x:+.2f}" for k, x in shares.items() if x is not None) + f"  [{time.time() - t0:.0f}s]", flush=True)
    keys = list(rows[0]["shares"])
    lines = [f"mean captured share by observed games (plug-in learner, {len(rows)} opponents; transformer reference at games 4/7/10/12: train about +0.01/+0.18/+0.25/+0.33, held-out about 0)"]
    for grp, sel in (("training", [r for r in rows if not r["held_out"]]), ("held-out", [r for r in rows if r["held_out"]])):
        if sel:
            lines.append(f"{grp:9s} ({len(sel)}): " + "  ".join(f"{k} {np.mean([r['shares'][k] for r in sel if r['shares'][k] is not None]):+.2f}" for k in keys))
    for kind in sorted({r["kind"] for r in rows}):
        sel = [r for r in rows if r["kind"] == kind]
        lines.append(f"  {kind:7s} ({len(sel)}): " + "  ".join(f"{k} {np.mean([r['shares'][k] for r in sel if r['shares'][k] is not None]):+.2f}" for k in keys))
    print("\n".join(lines), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(rows=rows, summary=lines), open(a.out + ".json", "w"), indent=1)
    open(a.out + ".txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
