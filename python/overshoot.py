"""Does a main that learns the answer to one exploiter get worse against the others (it overshoots and the hole moves), and would a mixture of its rounds be harder to beat?

  python python/overshoot.py --out NAME --mains T2=path@2 ... --exploiters T2x=path@2 ... [--games 1024]

"@round" orders them: a main of round r has trained against the exploiters of rounds before r. Every main plays every exploiter on the same deals. Stored as the blob
data/full/exp/NAME.json (wins by the main's character too). Env as python/swap_test.py."""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED = 63_000_000


def nash(W, iters=20000):
    """Row mixture that maximizes its worst column, for a win rate matrix W; (mixture, its worst column's win rate). Multiplicative weights on both sides, averaged. Pure."""
    n, m = W.shape; p, q, P = np.zeros(n), np.zeros(m), np.zeros(n)
    for i in range(iters):
        eta = 4 / np.sqrt(i + 1)
        x = np.exp(eta * (p - p.max())); x /= x.sum(); y = np.exp(-eta * (q - q.min())); y /= y.sum()
        p += W @ y; q += x @ W; P += x
    P /= iters
    return P, float((P @ W).min())


def split(W, rows, cols):
    """For each main after the first: its change since the previous main against the exploiters met in between, those met before, and those neither has met. Pure."""
    out = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]; d = W[i] - W[i - 1]; cs = np.array(cols)
        out.append([float(d[k].mean()) if k.any() else None for k in ((cs >= a) & (cs < b), cs < a, cs >= b)])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--mains", nargs="+", required=True); ap.add_argument("--exploiters", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=1024, help="games a seat"); a = ap.parse_args()
    import hub_eval
    from dashboard import vocab_names
    from yomi.db import put_blob
    read = lambda xs: [(n, p.rsplit("@", 1)[0], int(p.rsplit("@", 1)[1])) for n, p in (x.split("=", 1) for x in xs)]
    M, X = read(a.mains), read(a.exploiters); names = vocab_names(os.path.join(HERE, "..", "data"))[0]; ev = hub_eval.HubEval()
    W = np.zeros((len(M), len(X))); C = np.zeros((len(M), len(X), len(names), 2))
    try:
        for i, (n, p, _) in enumerate(M):
            res = ev.play((p, 0), [((x, 0), s, a.games, SEED + s * 1_000_000) for _, x, _ in X for s in (0, 1)], seed=SEED + i)
            for j in range(len(X)):
                pts = []
                for s in (0, 1):
                    for g in res[2 * j + s]:
                        v = 1.0 if g["winner"] == s else 0.5 if g["winner"] < 0 else 0.0; pts.append(v); C[i, j, int(g[f"c{s}"])] += (v, 1)
                W[i, j] = np.mean(pts)
            print(f"{n:5} " + " ".join(f"{v:.3f}" for v in W[i]), flush=True)
    finally:
        ev.close()
    put_blob(f"data/full/exp/{a.out}.json", dict(mains=M, exploiters=X, games=2 * a.games, win_rate=W.tolist(), by_char=C.tolist(), chars=names))
    print("columns: " + " ".join(x[0] for x in X) + f"   (standard error of a cell about {0.5 / np.sqrt(2 * a.games):.3f})")
    for line in sorted({n[0] for n, _, _ in M}):
        i = [k for k, m in enumerate(M) if m[0][0] == line]; j = [k for k, x in enumerate(X) if x[0][0] == line]
        if len(i) < 2 or len(j) < 2:
            continue
        rows, cols = [M[k][2] for k in i], [X[k][2] for k in j]; w = W[np.ix_(i, j)]; c = C[np.ix_(i, j)]
        print(f"== {line}: change of each main since the one before, against exploiters it has just met / met earlier / not met yet")
        for r, v in zip(i[1:], split(w, rows, cols)):
            print(f"  {M[r][0]:5} " + " / ".join("   -  " if x is None else f"{x:+.3f}" for x in v))
        d = []   # by the main's character: does a gain against the exploiters just met go with a loss against those not met?
        for k in range(1, len(rows)):
            just = [q for q, r in enumerate(cols) if rows[k - 1] <= r < rows[k]]; later = [q for q, r in enumerate(cols) if r >= rows[k]]
            if just and later:
                f = lambda who, qs: c[who][qs, :, 0].sum(0) / np.maximum(c[who][qs, :, 1].sum(0), 1)
                d.append((f(k, just) - f(k - 1, just), f(k, later) - f(k - 1, later)))
        if d:
            x, y = np.concatenate([v[0] for v in d]), np.concatenate([v[1] for v in d])
            print(f"  by character, {len(x)} changes: correlation of the change against exploiters just met with the change against those not met {np.corrcoef(x, y)[0, 1]:+.2f}; "
                  f"characters that gained 0.05 or more against the first: {np.mean(y[x >= 0.05]) if (x >= 0.05).any() else float('nan'):+.3f} against the second, the others {np.mean(y[x < 0.05]):+.3f}")
    p, v = nash(W); one = W.min(1); u = W.mean(0)
    print(f"== the worst exploiter against: the best single main {one.max():.3f} ({M[int(one.argmax())][0]}), the newest {', '.join(f'{M[k][0]} {one[k]:.3f}' for k in range(len(M)) if k + 1 == len(M) or M[k + 1][0][0] != M[k][0][0])}, "
          f"an even mixture {u.min():.3f}, the best mixture {v:.3f}: " + ", ".join(f"{M[k][0]} {p[k]:.2f}" for k in np.argsort(-p) if p[k] >= 0.03))


if __name__ == "__main__":
    main()
