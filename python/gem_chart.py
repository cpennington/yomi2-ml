"""Best gem for each character matchup, from the gem grid (python/gem_grid.py; 2026-12-18, Cale).

For characters A and B the table V[a][b] = A's win rate with gem a against B with gem b (A in seat 0 against B in seat 1, and the mirrored cell with the seats swapped, pooled;
draws left out). Three readings of how gems are picked:
  blind    both pick without seeing the other's gem: the 6x6 zero-sum game. value = its value for A, mix = each side's equilibrium mixture (A rows, B columns).
  last     A picks after seeing B's gem (B picks first, assuming that): value = min over b of max over a of V[a][b]; A's best reply to each b is listed.
  first    A picks first and B answers: value = max over a of min over b of V[a][b].
Solved by multiplicative weights (the same method as python/payoff_mix.py); a table cell with fewer than THIN games is flagged.
"""
import numpy as np

THIN = 40


def solve(V, iters=4000, eta=0.1):
    """Value and equilibrium mixtures (row maximises) of the matrix game V (win rates for the row player)."""
    n, m = V.shape; x = np.ones(n) / n; y = np.ones(m) / m; xs = np.zeros(n); ys = np.zeros(m)
    for _ in range(iters):
        gx = V @ y; gy = V.T @ x
        x = x * np.exp(eta * (gx - gx.max())); x /= x.sum(); y = y * np.exp(-eta * (gy - gy.min())); y /= y.sum(); xs += x; ys += y
    x, y = xs / iters, ys / iters
    return float(min(x @ V)), float(max(V @ y)), x, y   # lower and upper bounds of the value: they meet at the equilibrium


def solve_batch(W, iters=1500, eta=0.2):
    """solve() for a stack of matrix games W (P, n, m) at once: (values, row mixtures (P, n), column mixtures (P, m))."""
    P, n, m = W.shape; x = np.ones((P, n)) / n; y = np.ones((P, m)) / m; xs = np.zeros((P, n)); ys = np.zeros((P, m))
    for _ in range(iters):
        gx = np.einsum("pnm,pm->pn", W, y); gy = np.einsum("pnm,pn->pm", W, x)
        x = x * np.exp(eta * (gx - gx.max(1, keepdims=True))); x /= x.sum(1, keepdims=True)
        y = y * np.exp(-eta * (gy - gy.min(1, keepdims=True))); y /= y.sum(1, keepdims=True); xs += x; ys += y
    x, y = xs / iters, ys / iters
    lo = np.einsum("pn,pnm->pm", x, W).min(1); hi = np.einsum("pnm,pm->pn", W, y).max(1)
    return (lo + hi) / 2, x, y


def tables(blob):
    """{'A|B': (V, games)} for every ordered pair of characters in the blob (both seats pooled; V is NaN where a cell has no decisive game)."""
    chars, gems, cells = blob["chars"], blob["gems"], blob["cells"]
    ng = len(gems); out = {}
    for A in chars:
        for B in chars:
            V = np.full((ng, ng), np.nan); N = np.zeros((ng, ng))
            for i, a in enumerate(gems):
                for j, b in enumerate(gems):
                    f = cells.get(f"{A}|{a}|{B}|{b}"); r = cells.get(f"{B}|{b}|{A}|{a}")
                    w = d = 0
                    if f: w += f[1]; d += f[1] + f[2]
                    if r: w += r[2]; d += r[1] + r[2]
                    if d: V[i, j] = w / d; N[i, j] = d
            out[f"{A}|{B}"] = (V, N)
    return out


def chart(blob):
    """Per ordered character pair: the three readings and the table, JSON-ready."""
    gems = blob["gems"]; tb = {k: v for k, v in tables(blob).items() if not np.isnan(v[0]).all()}
    keys = list(tb)
    if not keys:
        return dict(gems=gems, chars=blob["chars"], net=blob.get("net"), games=blob.get("games"), done=blob.get("done", []), pairs={})
    Ws = np.stack([np.where(np.isnan(tb[k][0]), 0.5, tb[k][0]) for k in keys])   # a cell never played counts as even (and is flagged by its game count)
    val, X, Y = solve_batch(Ws); res = {}
    for i, k in enumerate(keys):
        V, N = tb[k]; W = Ws[i]
        res[k] = dict(blind=dict(value=round(float(val[i]), 4), a=[round(float(v), 3) for v in X[i]], b=[round(float(v), 3) for v in Y[i]]),
                      last=dict(value=round(float(W.max(0).min()), 4), reply=[int(j) for j in W.argmax(0)]),   # B picks the column that minimises A's best reply
                      first=dict(value=round(float(W.min(1).max()), 4), gem=int(W.min(1).argmax())),
                      table=[[None if np.isnan(v) else round(float(v), 3) for v in row] for row in V], games=[[int(v) for v in row] for row in N],
                      thin=int((N < THIN).sum()), cells=int(N.size))
    return dict(gems=gems, chars=blob["chars"], net=blob.get("net"), games=blob.get("games"), done=blob.get("done", []), pairs=res)
