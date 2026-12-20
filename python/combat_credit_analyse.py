"""Analysis half of combat_credit.py: does the state just before a combat's opener (after the in-between decisions) predict the combat's result better than the state just after the
previous combat (before them)? (2026-12-20, Cale.)

  python python/combat_credit_analyse.py data/full/exp/credit/E.pt data/full/exp/credit/D.pt

Per game the learner's decisions are in play order. A combat boundary is a row whose newest history slot differs from the row before. A segment = the rows between two boundaries:
  A = features at its first row (just after the previous combat), B = features at its last row (the opener decision, after the in-between choices);
  targets = damage dealt minus damage taken over the combat (change in the life columns 56 / 66 from A's row to the first row after the combat), and the combat result (won +1, lost -1).
Ridge regression on the 2,515 public inputs, fit on 70% of the games and scored on the other 30%: held-out R^2 for A, B and A+B. B better than A means the in-between choices (plus
whatever the net could see about them) change how the combat goes; the gap is the share of the combat's result they can account for.
"""
import sys
import numpy as np
import torch

OFF_HIST, SLOT = 1527, 117
LIFE_ME, LIFE_OPP = 56, 66


def segments(D):
    X = D["X"].float(); key = D["key"].numpy()
    segs = []
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]
        h = X[idx, OFF_HIST:OFF_HIST + SLOT]
        change = [0] + [i for i in range(1, len(idx)) if float((h[i] - h[i - 1]).abs().sum()) > 0]
        for a, b in zip(change[:-1], change[1:]):   # rows a..b-1 are one segment; row b is the first after its combat
            res = h[b][2 * 57:2 * 57 + 3]
            won = float(res[0] - res[1])
            dmg = float((X[idx[a], LIFE_OPP] - X[idx[b], LIFE_OPP]) - (X[idx[a], LIFE_ME] - X[idx[b], LIFE_ME]))
            segs.append((k, idx[a], idx[b - 1], b - 1 - a, won, dmg, len(segs)))
    return X, segs


def ridge_r2(Xtr, ytr, Xte, yte, lams=(1, 10, 100, 1000, 10000)):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-3)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean(); best = (-9, None)
    n = len(Xtr); cut = int(0.8 * n)
    for lam in lams:   # pick lambda on a validation part of the training games
        w = torch.linalg.solve(Xtr[:cut].T @ Xtr[:cut] + lam * torch.eye(Xtr.shape[1]), Xtr[:cut].T @ (ytr[:cut] - ym))
        pv = Xtr[cut:] @ w + ym; r2 = 1 - float(((pv - ytr[cut:]) ** 2).sum() / ((ytr[cut:] - ytr[cut:].mean()) ** 2).sum())
        if r2 > best[0]:
            best = (r2, lam)
    lam = best[1]
    w = torch.linalg.solve(Xtr.T @ Xtr + lam * torch.eye(Xtr.shape[1]), Xtr.T @ (ytr - ym))
    p = Xte @ w + ym
    return 1 - float(((p - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()), lam


def main():
    for path in sys.argv[1:]:
        D = torch.load(path)
        X, segs = segments(D)
        games = sorted({s[0] for s in segs}); rng = np.random.default_rng(0); rng.shuffle(games)
        test_games = set(games[:int(0.3 * len(games))])
        tr = [s for s in segs if s[0] not in test_games]; te = [s for s in segs if s[0] in test_games]
        print(f"\n{path}: {len(segs)} combats in {len(games)} games, in-between decisions per combat: mean {np.mean([s[3] for s in segs]):.2f}, "
              f"none {np.mean([s[3] == 0 for s in segs]):.0%}, 1 to 2 {np.mean([1 <= s[3] <= 2 for s in segs]):.0%}, 3 or more {np.mean([s[3] >= 3 for s in segs]):.0%}")
        print(f"  mean damage dealt minus taken {np.mean([s[5] for s in segs]):+.3f} (std {np.std([s[5] for s in segs]):.3f}), won {np.mean([s[4] > 0 for s in segs]):.0%} lost {np.mean([s[4] < 0 for s in segs]):.0%}")
        for label, sel in (("all combats", lambda s: True), ("3 or more in-between decisions", lambda s: s[3] >= 3), ("0 to 2", lambda s: s[3] <= 2)):
            a_tr = [s for s in tr if sel(s)]; a_te = [s for s in te if sel(s)]
            if len(a_tr) < 300 or len(a_te) < 100:
                continue
            for tname, ti in (("damage", 5), ("result", 4)):
                ytr = torch.tensor([s[ti] for s in a_tr]); yte = torch.tensor([s[ti] for s in a_te])
                out = {}
                for fname, f in (("A (before the choices)", lambda s, X=X: X[s[1]]), ("B (after, before the opener)", lambda s, X=X: X[s[2]]),
                                 ("A and B", lambda s, X=X: torch.cat([X[s[1]], X[s[2]]]))):
                    Xtr = torch.stack([f(s) for s in a_tr]); Xte = torch.stack([f(s) for s in a_te])
                    out[fname] = ridge_r2(Xtr, ytr, Xte, yte)
                print(f"  {label:32s} {tname:7s} n={len(a_tr)}/{len(a_te)}  held-out R^2: " + "   ".join(f"{k} {v[0]:+.3f}" for k, v in out.items()))


if __name__ == "__main__":
    main()
