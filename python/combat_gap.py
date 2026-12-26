"""How far a net's opening card is from the best mix, one combat at a time (tables of Yomi.ReplayReview --combat, src/Yomi.ReplayReview/OpenerGame.cs).

Each line of the table file is one position: for sampled hands of both players, the worth of every pair of cards for the mover (-1 to 1), and each net's odds.
For every net:
  reply   what the best reply wins above even, in win chance, taking both seats in turn: for every hand of the replier, the card that does best against half of the
          opponent's hands is scored on the other half (and the other way round), so a lucky table does not count as a gain. The replier knows the net's odds and not its hand.
  solved  the same for the equilibrium of the table, attacked by hands it was not solved for: what a net could reach here, and the noise of the measure.

  python python/combat_gap.py data/combat-game/t.jsonl [--more data/combat-game/t-more.jsonl] [--store combat-gap/name]
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def more(lines, path):
    """The same tables with the nets of an --odds-only file added (same first net, games, hands and seed)."""
    extra = {d["game"]: d for d in map(json.loads, open(path, encoding="utf-8"))}; out = []
    for d in lines:
        x = extra[d["game"]]
        assert x["moves"] == d["moves"], f"game {d['game']}: other hands"
        new = [k for k, n in enumerate(x["nets"]) if n not in d["nets"]]
        d["nets"] = d["nets"] + [x["nets"][k] for k in new]
        for s in (0, 1): d["odds"][s] = d["odds"][s] + [x["odds"][s][k] for k in new]
        out.append(d)
    return out


def load(path, extra=()):
    """Positions as dicts with u[i, j, a, b] (NaN where a card is not in that hand), odds[net][seat] [hand, card] and the card names of each seat."""
    out = []
    lines = [json.loads(line) for line in open(path, encoding="utf-8")]
    for p in extra: lines = more(lines, p)
    for d in lines:
        names = [sorted({m for h in s for m in h}) for s in d["moves"]]
        at = [{m: k for k, m in enumerate(n)} for n in names]
        nh = len(d["moves"][0])
        u = np.full((nh, nh, len(names[0]), len(names[1])), np.nan)
        for i in range(nh):
            for j in range(nh):
                rows = [at[0][m] for m in d["moves"][0][i]]; cols = [at[1][m] for m in d["moves"][1][j]]
                u[i, j][np.ix_(rows, cols)] = np.array(d["value"][i][j], dtype=float)
        odds = []
        for n in range(len(d["nets"])):
            pair = []
            for s in (0, 1):
                p = np.zeros((nh, len(names[s])))
                for h in range(nh):
                    p[h, [at[s][m] for m in d["moves"][s][h]]] = d["odds"][s][n][h]
                pair.append(p / p.sum(1, keepdims=True))
            odds.append(pair)
        legal = [np.array([[m in set(h) for m in names[s]] for h in d["moves"][s]]) for s in (0, 1)]
        d.update(u=u, p=odds, names=names, legal=legal)
        del d["value"], d["odds"]
        out.append(d)
    return out


def seen(u, q, js):
    """Worth of every card [hand, card] of the row player against the mix q [hand, card] of the hands js; cells without a value count as absent."""
    w = np.broadcast_to(q[js][None, :, None, :], (u.shape[0], len(js), u.shape[2], u.shape[3]))
    v = u[:, js]; ok = ~np.isnan(v)
    return np.where(ok, v, 0).__mul__(w).sum((1, 3)) / np.maximum((w * ok).sum((1, 3)), 1e-12)


def reply(u, legal, q):
    """What the best reply gets against q, in win chance over one half: picked on half of q's hands, scored on the other half."""
    nh = u.shape[1]; halves = [np.arange(0, nh, 2), np.arange(1, nh, 2)]; gain = []
    for a, b in (halves, halves[::-1]):
        va, vb = np.where(legal, seen(u, q, a), -9), seen(u, q, b)
        best = va.argmax(1)
        gain.append(vb[np.arange(len(best)), best])
    return float(np.mean(gain)) / 2   # a value of -1 to 1 is twice a win chance


def solve(u, legal, iters=400):
    """Equilibrium of the table by regret matching+ with linear averaging: both seats' mixes [hand, card]."""
    w = np.nan_to_num(u); r = [np.zeros(l.shape) for l in legal]; avg = [np.zeros(l.shape) for l in legal]
    def mix(x, l):
        s = x.sum(1, keepdims=True); return np.where(s > 0, x / np.maximum(s, 1e-12), l / l.sum(1, keepdims=True))
    m0 = w.transpose(0, 2, 1, 3).reshape(w.shape[0] * w.shape[2], -1) / w.shape[1]   # (hand, card) by (hand, card)
    for t in range(1, iters + 1):
        for s in (0, 1):
            q = mix(r[1 - s], legal[1 - s]).ravel(); p = mix(r[s], legal[s])
            v = (m0 @ q if s == 0 else -(q @ m0)).reshape(legal[s].shape)
            r[s] = np.maximum(r[s] + np.where(legal[s], v - (p * v).sum(1, keepdims=True), 0), 0); r[s][~legal[s]] = 0
            avg[s] += t * p
    return [a / a.sum(1, keepdims=True) for a in avg]


def flip(u):
    return -u.transpose(1, 0, 3, 2)


def replies(d, p):
    """What the best reply gets in the second seat against p's first card, and in the first seat against its second card. The seats' own advantage cancels in the mean, which is
    how much a player who knows p's odds wins above even in one combat, taking both seats in turn; at the equilibrium it is 0."""
    u, l = d["u"], d["legal"]
    return reply(flip(u), l[1], p[0]), reply(u, l[0], p[1])


def versus(u, x, y):
    """Win chance above one half of the row player's mix x against the column player's mix y."""
    return float(np.einsum("ijab,ia,jb->", np.nan_to_num(u), x, y)) / (u.shape[0] * u.shape[1]) / 2


def solved_replies(d, p):
    """The same against the solved mix, by hands it was not solved for (solved against half of the replier's hands, then attacked by the other half), and what p's own cards get against it."""
    u, l = d["u"], d["legal"]; nh = u.shape[0]; halves = [np.arange(0, nh, 2), np.arange(1, nh, 2)]; out = []; own = []
    for v, r, c in ((flip(u), 1, 0), (u, 0, 1)):   # rows reply, columns are the seat under attack
        q = [solve(v[a], [l[r][a], l[c]])[1] for a, _ in (halves, halves[::-1])]
        out.append(np.mean([reply(v[b], l[r][b], x) for (_, b), x in zip((halves, halves[::-1]), q)]))
        own.append(np.mean([versus(v[b], p[r][b], x) for (_, b), x in zip((halves, halves[::-1]), q)]))
    return (*out, float(np.mean(own)))


def meets(d, p, q):
    """Win chance above one half of p's cards against q's in one combat, taking both seats in turn."""
    return (versus(d["u"], p[0], q[1]) - versus(d["u"], q[0], p[1])) / 2


def measure(d):
    """One position: {net: (reply in the second seat, reply in the first, its cards against the first net's)}."""
    even = [l / l.sum(1, keepdims=True) for l in d["legal"]]                                  # every card in hand equally often
    favorite = [(x == x.max(1, keepdims=True)) * 1.0 for x in d["p"][0]]                      # the first net's likeliest card every time
    favorite = [x / x.sum(1, keepdims=True) for x in favorite]
    mixes = dict(zip(d["nets"], d["p"]), even=even, favorite=favorite)
    out = {n: (*replies(d, p), meets(d, p, d["p"][0])) for n, p in mixes.items()}
    a, b, own = solved_replies(d, d["p"][0]); out["solved"] = (a, b, -own)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--more", action="append", default=[], help="an --odds-only file with further nets"); ap.add_argument("--store"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    pos = load(a.file, a.more); nets = pos[0]["nets"]; root = lambda x: x.std(ddof=1) / len(x) ** .5
    lost = float(np.mean([np.isnan(d["u"])[np.einsum("ia,jb->ijab", *d["legal"])].mean() for d in pos]))
    with ProcessPoolExecutor(a.workers) as ex: rows = list(ex.map(measure, pos))
    out = {"positions": len(pos), "hands": pos[0]["u"].shape[0], "cells_lost": round(lost, 5), "nets": {}, "rows": []}
    print(f"{len(pos)} positions, {out['hands']} hands a side, {100 * lost:.1f}% of the cells without a value")
    print("best reply's win chance above one half (se); more than against the first net (se); more than against the solved mix (se); the net's own cards against the first net's (se)")
    g = {n: np.array([r[n] for r in rows]) for n in rows[0]}; mean = {n: x[:, :2].mean(1) for n, x in g.items()}
    for n, x in g.items():
        m = mean[n]; d0 = m - mean[nets[0]]; d1 = m - mean["solved"]
        out["nets"][n] = {k: round(float(v), 5) for k, v in dict(reply=m.mean(), se=root(m), diff=d0.mean(), diff_se=root(d0), over_solved=d1.mean(), over_solved_se=root(d1), met=x[:, 2].mean(), met_se=root(x[:, 2])).items()}
        print(f"  {n:12}" + "".join(f"  {v.mean():+.4f} ({root(v):.4f})" for v in (m, d0, d1, x[:, 2])))
    for d, r in zip(pos, rows):
        out["rows"].append(dict(game=d["game"], combat=d["combat"], characters=d["characters"], life=d["life"], mover=d["mover"], reply={n: [round(float(v), 4) for v in x] for n, x in r.items()}))
    if a.store:
        from yomi.db import put_blob
        put_blob(a.store, out)


if __name__ == "__main__":
    main()
