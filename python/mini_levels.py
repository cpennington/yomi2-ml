"""Yomi levels on the mini-game (level-k play), 2026-12-17, Cale: can "the best counter to the opponent's best counter to my likely play" help the opponent-modelling learner?

Level-k opponents: level 0 plays a base policy (the uniform policy over legal moves, or a flawed policy of the training family); level k+1 = (1 - lam) x the exact best response to level k + lam x the equilibrium
(lam keeps it from being a pure, brittle strategy). python/mini_opponents.br_policy is the exact best response.

Responders, each after k observed games of the opponent (sampled observations as python/mini_ceiling.py --sampled: Poisson visits, multinomial actions), scored as share = (value of the best response to the
estimate - floor) / (ceiling - floor), floor = the equilibrium's value against the opponent, ceiling = the true best response's:
  free    plug-in frequency counting: estimate = (M eq + counts) / (M + visits), then best response to it (the 0295/0297 learner, M = 1)
  levels  infer WHICH level the opponent plays: posterior over the hypotheses {equilibrium, level 1..3 of the uniform base at lam in LAMS} by the likelihood of the counts, estimate = the posterior-weighted
          mixture of the hypotheses' policies; best response to it ("answer one level above the inferred level")
  lvl+cnt the mixture as the prior of the counting: estimate = (M mix + counts) / (M + visits)
  oracle  (well-specified opponents only) the best response to the true hypothesis
Opponent sets: "spec" = levels 1-3 of the uniform base at lam in {0, 0.15, 0.3, 0.5} (0 and 0.3 are hypotheses of the responder, the others are off-grid); "flawed" = levels 1-2 of the
flawed bases of the training family (every --every-th) at lam 0.3: the responder's hypotheses are then wrong (they assume a uniform level 0), the test of how it fails; "held" = the same over the held-out kinds.

  python python/mini_levels.py --out data/mini/incontext/levels [--sampled 12] [--ks 3 6 11]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_opponents import Game, family, br_policy, seat_value
from mini_ceiling import visits, sample_counts

LAMS = (0.0, 0.3)


def level_chain(G, base, lam, top=3):
    """[level 0 .. top] policies."""
    out = [base]
    for _ in range(top):
        out.append(G.norm((1 - lam) * br_policy(G, out[-1]) + lam * G.eq))
    return out


def loglik(C, pol):
    return float((C * np.log(np.maximum(pol, 1e-6))).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini/v1/dataset"); ap.add_argument("--out", required=True)
    ap.add_argument("--sampled", type=int, default=12); ap.add_argument("--ks", type=int, nargs="+", default=[3, 6, 11])
    ap.add_argument("--every", type=int, default=6); ap.add_argument("--M", type=float, default=1.0); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    G = Game(a.data); U = G.norm(G.legal.astype(float))
    hyp = {"eq": G.eq}
    for lam in LAMS:
        for k, p in enumerate(level_chain(G, U, lam)[1:], 1):
            hyp[f"L{k}/{lam:g}"] = p
    names = list(hyp)
    opps = []   # (set, name, policy, true hypothesis name or None)
    for lam in (0.0, 0.15, 0.3, 0.5):
        for k, p in enumerate(level_chain(G, U, lam)[1:], 1):
            opps.append(("spec", f"L{k} lam {lam:g} uniform-base", p, f"L{k}/{lam:g}" if lam in LAMS else None))
    fam = family(G)
    for i, (n, kind, par, pol, held) in enumerate(fam):
        if held or i % a.every == 0:
            for k, p in enumerate(level_chain(G, pol, 0.3, 2)[1:], 1):
                opps.append(("held" if held else "flawed", f"L{k} of [{n}]", p, None))
    if a.limit:
        opps = opps[:a.limit]
    rng = np.random.default_rng(7); rows = []
    for st, nm, pol, true in opps:
        floor = seat_value(G, G.eq, pol); ceil = seat_value(G, br_policy(G, pol), pol); gap = ceil - floor
        if gap < 1e-3:
            continue
        vv = visits(G, pol); sh = lambda est: (seat_value(G, br_policy(G, est), pol) - floor) / gap
        r = dict(set=st, name=nm, gap=gap, shares={}, level_hit={})
        if true:
            r["shares"]["oracle"] = sh(hyp[true])
        for k in a.ks:
            acc = {"free": [], "levels": [], "lvl+cnt": []}; hit = []
            for _ in range(a.sampled):
                N, C = sample_counts(G, pol, vv, k, rng); n = N[:, None]
                acc["free"].append(sh(G.norm((G.eq * a.M + C) / (a.M + n))))
                ll = np.array([loglik(C, hyp[h]) for h in names]); w = np.exp(ll - ll.max()); w /= w.sum()
                mix = G.norm(sum(wi * hyp[h] for wi, h in zip(w, names)))
                acc["levels"].append(sh(mix)); acc["lvl+cnt"].append(sh(G.norm((mix * a.M + C) / (a.M + n))))
                if true:
                    hit.append(float(names[int(np.argmax(w))] == true))
            for kk, v in acc.items():
                r["shares"][f"{kk}-k{k}"] = float(np.mean(v))
            if true:
                r["level_hit"][f"k{k}"] = float(np.mean(hit))
        rows.append(r)
        print(f"{st:6s} {nm:34s} gap {gap:+.3f}  " + "  ".join(f"{k} {x:+.2f}" for k, x in r["shares"].items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
    keys = [f"{m}-k{k}" for k in a.ks for m in ("free", "levels", "lvl+cnt")]
    lines = ["mean captured share (0 = the equilibrium, 1 = the exact best response); level_hit = how often the most likely hypothesis is the true one"]
    for st in ("spec", "flawed", "held"):
        sel = [r for r in rows if r["set"] == st]
        if not sel:
            continue
        lines.append(f"{st:6s} ({len(sel)}): " + "  ".join(f"{k} {np.mean([r['shares'][k] for r in sel]):+.2f}" for k in keys))
        if st == "spec":
            lines.append("       oracle (on-grid " + f"{np.mean([r['shares']['oracle'] for r in sel if 'oracle' in r['shares']]):+.2f}) level_hit " + "  ".join(f"k{k} {np.mean([r['level_hit'][f'k{k}'] for r in sel if r['level_hit']]):.2f}" for k in a.ks))
            for lam in (0.0, 0.15, 0.3, 0.5):
                ss = [r for r in sel if f"lam {lam:g} " in r["name"]]
                lines.append(f"   lam {lam:<4g}: " + "  ".join(f"{k} {np.mean([r['shares'][k] for r in ss]):+.2f}" for k in keys))
    print("\n".join(lines), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(rows=rows, summary=lines), open(a.out + ".json", "w"), indent=1); open(a.out + ".txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
