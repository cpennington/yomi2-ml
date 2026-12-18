"""Nash mixture of a population from the ladder's payoffs (PSRO's meta-solver): a symmetric zero-sum game where
entry (i, j) is i's win rate against j minus 0.5, with Hard AI as one more member (its rate vs each net is 1 - the
net's rate vs Hard). Writes {checkpoint or "builtin": weight} for full_stream.py --league-weights.

  python python/meta_nash.py --ladder data/full/ladder.json --out data/full/exp/nash.json name=path ...
"""
import argparse, json
import numpy as np


def nash(A, iters=200_000):
    """Symmetric zero-sum game A (antisymmetric): the average strategy of regret matching+ in self-play."""
    n = len(A); r = np.zeros(n); avg = np.zeros(n)
    for t in range(1, iters + 1):
        x = np.maximum(r, 0); x = x / x.sum() if x.sum() > 0 else np.full(n, 1 / n)
        u = A @ x
        r = np.maximum(r + u - x @ u, 0)
        avg += t * x
    return avg / avg.sum()


def known_path(name):
    """The checkpoint behind a ladder name, by the naming used in data/full/*.sh."""
    import re
    m = re.fullmatch(r"tp2-r(\d+)([sr])", name)
    if m:
        return f"data/full/twopop2/r{int(m[1]):02d}-{'steady' if m[2] == 's' else 'reader'}-main/best.pt"
    return {"sp6": "data/full/sp6/best.pt", "league2-r4": "data/full/league2/r04-main/best.pt",
            "polh-old": "data/full/polh-old/best.pt", "twopop-r4s": "data/full/twopop/r04-steady-main/best.pt"}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="*", help="name=checkpoint, the ladder names to include (default: every net in the "
                                           "ladder, at its usual path)")
    ap.add_argument("--ladder", default="data/full/ladder.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.ladder))
    if not a.nets:
        a.nets = [f"{n}={known_path(n)}" for n in d["hard"]]
    def pair(x, y):
        return f"{x} vs {y}" in d["h2h"] or f"{y} vs {x}" in d["h2h"]
    # keep a set of nets with every pair played: drop the one missing the most pairs until none is missing
    keep = [s for s in a.nets if s.split("=", 1)[0] in d["hard"]]
    while True:
        nm = [s.split("=", 1)[0] for s in keep]
        miss = [sum(not pair(x, y) for y in nm if y != x) for x in nm]
        if max(miss, default=0) == 0:
            break
        print(f"  leaving out {nm[int(np.argmax(miss))]} (no head-to-head with {max(miss)} others)")
        keep.pop(int(np.argmax(miss)))
    a.nets = keep
    names = [s.split("=", 1)[0] for s in a.nets]; paths = [s.split("=", 1)[1].rsplit(":", 1)[0] if s.split("=", 1)[1].rsplit(":", 1)[-1].isdigit() else s.split("=", 1)[1] for s in a.nets]
    n = len(names) + 1
    A = np.zeros((n, n))
    for i, x in enumerate(names):
        for j, y in enumerate(names):
            if i == j: continue
            w = d["h2h"].get(f"{x} vs {y}"); w = 1 - d["h2h"][f"{y} vs {x}"] if w is None else w
            A[i, j] = w - 0.5
        A[i, n - 1] = d["hard"][x] - 0.5; A[n - 1, i] = 0.5 - d["hard"][x]
    p = nash(A)
    out = {path: float(w) for path, w in zip(paths, p[:-1])}; out["builtin"] = float(p[-1])
    json.dump(out, open(a.out, "w"), indent=1)
    for nm, w in sorted(zip(names + ["Hard AI"], p), key=lambda t: -t[1]):
        if w > 0.005: print(f"  {nm:14s} {w:.3f}")
    print(f"value of the mixture vs each member (>= 0 at a Nash): min {(p @ A).min():+.4f}")


if __name__ == "__main__":
    main()
