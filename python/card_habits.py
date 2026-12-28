"""What does an exploiter pick for a combat, and what mix is it answering? (2026-12-23, investigation exploiter-why: nearly all of an exploiter's gain comes from its combat cards)

  python python/card_habits.py --out NAME exploiter=path target=path [--games 2048]

Two sets of games: the target against itself (its own card mix, by the character it plays) and the exploiter against the target. On every combat-card decision of the second set both nets'
move odds are read at the same position, so the difference is a change of habit, not of situation. Cards are pooled by kind and speed. Also how sure each net is of its card (the chance of its
most likely kind), and how much the exploiter's odds differ from the target's (total variation, over kinds). Per character of the target, with standard errors over games.
Then the situations (Cale: "characterize the situations that the exploiter plays differently"): the odds moved by each quantity of SITUATION, and a small tree of yes/no splits that finds where most
odds move. The tree is grown on half of the games and its numbers come from the other half. Different is not the same as better: python/swap_test.py measures what a situation is worth.
Stored as the blob data/full/exp/NAME.json. Env as python/swap_test.py."""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NC, NG, SEED, OPENERS = 22, 6, 41_000_000, ("25", "26")
# a higher speed is faster (Cale, 2026-12-24): attacks below 7 are slow, 7 to 10 fast, above 10 reversals. Blobs from before that day carry the first six names the wrong way round (same order, same numbers)
KINDS = ["slowest attack (0-3)", "slow attack (4-6)", "fast attack (7-10)", "reversal attack (11+)", "slow throw (0-6)", "fast throw (7+)", "dodge", "low block", "high block", "full block", "ability", "other"]


def kind_table(T):
    """[character, gem, rank] -> index in KINDS, from the move-feature table (FullEncoder.ActionTable: exists, 7 types, 16 attack speeds, 16 throw speeds, ...). Pure."""
    typ = T[..., 1:8].argmax(-1); atk = T[..., 8:24].argmax(-1); thr = T[..., 24:40].argmax(-1)
    out = np.where(typ == 0, np.select([atk <= 3, atk <= 6, atk <= 10], [0, 1, 2], 3), np.where(typ == 1, np.where(thr <= 6, 4, 5), typ + 4))
    return np.where(T[..., 0] > 0, out, 11)


def pool(p, kinds):
    """Move odds p [rows, moves] pooled to kinds [rows, moves] -> [rows, len(KINDS)]. Pure."""
    out = np.zeros((len(p), len(KINDS))); np.add.at(out, (np.repeat(np.arange(len(p)), p.shape[1]), kinds.reshape(-1)), p.reshape(-1))
    return out


def by_game(v, game):
    """(mean over rows, standard error over games) of v [rows, ...]. Pure."""
    u, i = np.unique(game, return_inverse=True); n = np.bincount(i).astype(float); s = np.zeros((len(u),) + v.shape[1:]); np.add.at(s, i, v)
    m = s.sum(0) / n.sum(); r = s - n.reshape((-1,) + (1,) * (v.ndim - 1)) * m
    return m, np.sqrt((r ** 2).sum(0) * len(u) / max(1, len(u) - 1)) / n.sum()


# what the exploiter sees at its card decision: name, columns summed (FullEncoder's), scale. "own" is the exploiter's, "its" the target's
OP, OG = 1527 + 6 * 117, 1011   # card-property groups, global block
FAST = lambda g: [OP + 46 * g + j for j in list(range(11, 16)) + list(range(27, 32))]
SITUATION = [("own life", [56], 100), ("its life", [66], 100), ("own super", [57], 10), ("its super", [67], 10), ("own hand", [62], 10), ("its hand", [72], 10), ("own the edge", [58], 1),
             ("its the edge", [68], 1), ("own knocked down", [59], 1), ("its knocked down", [69], 1), ("own reshuffles", [61], 3), ("its reshuffles", [71], 3), ("turn", [OG], 30), ("own turn", [OG + 1], 1),
             ("gem storm on", [OG + 4], 3), ("its revealed cards", list(range(76 + 8 * 57, 76 + 9 * 57)), 4), ("own reversals in hand", FAST(0), 4), ("own blocks in hand", [OP + 33, OP + 34, OP + 35], 4),
             ("own dodges in hand", [OP + 32], 4), ("its unseen reversals", FAST(3), 4), ("its unseen blocks", [OP + 3 * 46 + j for j in (33, 34, 35)], 4), ("its unseen dodges", [OP + 3 * 46 + 32], 4)]


def grow(S, y, fit, depth=3, least=0.04):
    """A small regression tree on y: [(conditions, row mask)] for its leaves; conditions [(column, low, high)] with low < value <= high. Splits come from the rows of fit only. Pure."""
    n = fit.sum()
    def go(m, cond, d):
        f = m & fit; best = (1e-9, None)
        if d:
            for j in range(S.shape[1]):
                for cut in np.unique(np.quantile(S[f, j], np.linspace(0.04, 0.96, 24), method="lower")):
                    a = S[f, j] <= cut; k = a.sum()
                    if min(k, len(a) - k) >= least * n and abs(y[f][a].mean() - y[f][~a].mean()) > 5 * y[f].std() * np.sqrt(1 / k + 1 / (len(a) - k)):   # 5 errors: rows of a game are alike
                        g = k * (len(a) - k) / len(a) * (y[f][a].mean() - y[f][~a].mean()) ** 2
                        best = max(best, (g, (j, float(cut))), key=lambda z: z[0])
        if best[1] is None:
            return [(cond, m)]
        j, cut = best[1]; a = S[:, j] <= cut
        return go(m & a, cond + [(j, -np.inf, cut)], d - 1) + go(m & ~a, cond + [(j, cut, np.inf)], d - 1)
    return go(np.ones(len(y), bool), [], depth)


def words(cond):
    """The conditions of a leaf in words, one per quantity. Pure."""
    r = {}
    for j, lo, hi in cond:
        a, b = r.get(j, (-np.inf, np.inf)); r[j] = (max(a, lo), min(b, hi))
    f = lambda v: f"{v:g}" if abs(v - round(v)) > 1e-3 else str(round(v))
    return ", ".join(f"{SITUATION[j][0]} " + (f"at most {f(b)}" if a == -np.inf else f"above {f(a)}" if b == np.inf else f"above {f(a)} to {f(b)}") for j, (a, b) in r.items()) or "all"


def situations(S, x, d, game, en, tn):
    """Prints and returns where the two nets' odds differ most. S [rows, SITUATION], x and d [rows, KINDS]."""
    tv = np.abs(x - d).sum(1) / 2; fit = np.asarray(game) % 2 == 0; out = dict(by=[], leaves=[])
    print(f"by situation ({len(tv)} card decisions; {tv.mean():.3f} of the odds moved on average)")
    for j, (name, _, _) in enumerate(SITUATION):
        e = np.unique(np.quantile(S[:, j], [0, 1 / 3, 2 / 3, 1])); b = np.clip(np.searchsorted(e, S[:, j], "left") - 1, 0, max(0, len(e) - 2)); L = []
        if len(e) < 3:   # mostly one value: that value against the rest
            v = np.median(S[:, j]); b = (np.abs(S[:, j] - v) > 1e-6).astype(int)
        for u in np.unique(b):
            m = b == u; q, se = by_game(tv[m][:, None], game[m]); L.append(dict(lo=float(S[m, j].min()), hi=float(S[m, j].max()), share=float(m.mean()), tv=float(q[0]), se=float(se[0])))
        out["by"].append(dict(name=name, bins=L)); print(f"  {name:24}" + "   ".join(f"{z['lo']:.3g} to {z['hi']:.3g}: {z['tv']:.3f} (se {z['se']:.3f}, {z['share']:.0%})" for z in L))
    for cond, m in sorted(grow(S, tv, fit), key=lambda z: -tv[z[1] & fit].mean()):
        t = m & ~fit; q, se = by_game(tv[t][:, None], game[t]); c, cs = by_game(x[t] - d[t], game[t]); top = np.argsort(-np.abs(c))[:4]
        out["leaves"].append(dict(words=words(cond), cond=[[int(j), None if lo == -np.inf else lo, None if hi == np.inf else hi] for j, lo, hi in cond], share=float(t.sum() / (~fit).sum()), tv=float(q[0]), se=float(se[0]), change=c.tolist(), change_se=cs.tolist()))
        print(f"  {q[0]:.3f} moved (se {se[0]:.3f}), {t.sum() / (~fit).sum():.0%} of decisions, {tv[t].sum() / tv[~fit].sum():.0%} of all moved odds: {words(cond)}")
        print("      " + "; ".join(f"{KINDS[i]} {d[t][:, i].mean():.2f} for {tn}, {x[t][:, i].mean():.2f} for {en}" for i in top))
    return out


def openers(rows, nf, phases, nets, T, dev, more=()):
    """The combat-card decisions of recorded rows: characters, game, the SITUATION values (then those of more, given alike), and each net's odds by kind."""
    import torch
    from hub import densify
    from ledger_log import NR, OFF_ZONES
    from char_states import MIDORI, dragon, dragon_kinds
    ph = sorted(phases); cols = [OFF_ZONES + 15 * NR + ph.index(p) for p in OPENERS]; K = kind_table(T); D = dragon_kinds(K, KINDS); out = []
    n = len(rows["a"])
    for a in range(0, n, 32768):
        i = torch.arange(a, min(n, a + 32768), device=dev); x = densify(rows["fs"], i, nf); on = (x[:, cols] > 0).any(1)
        i, x = i[on], x[on]
        if not len(i):
            continue
        c, o, g = x[:, :NC].argmax(1).cpu().numpy(), x[:, NC:2 * NC].argmax(1).cpu().numpy(), x[:, 2 * NC:2 * NC + NG].argmax(1).cpu().numpy(); m = rows["m"][i].bool()
        dc, do = (dragon(x, s).cpu().numpy() for s in (0, 1)); c[dc] = MIDORI; o[do] = MIDORI   # Dragon Midori sits on Grave's index
        ps = []
        for net in nets:
            with torch.no_grad():
                l = net(x, m)[0].float()
            p = torch.softmax(l, 1).cpu().numpy(); k = np.full(p.shape, 11); k[:, :NR] = K[c, g]; k[dc, :NR] = D[g[dc]]; ps.append(pool(p, k))   # moves 0 to NR - 1: "play" by rank
        out.append((c, o, np.asarray(rows["key"])[i.cpu().numpy()], torch.stack([x[:, z].sum(1) * f for _, z, f in [*SITUATION, *more]], 1).cpu().numpy(), *ps))
    return [np.concatenate(z) for z in zip(*out)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs=2); ap.add_argument("--out", required=True); ap.add_argument("--games", type=int, default=2048, help="games a seat and set"); a = ap.parse_args()
    import json, torch
    from hub import Hub
    from nets import load_net
    from act_head import read_table
    from hub_eval import split
    from dashboard import vocab_names
    from yomi.db import put_blob
    (en, ep), (tn, tp) = [x.split("=", 1) for x in a.nets]; dev = torch.device("cuda")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    phases = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json")))["phases"]; chars = vocab_names(os.path.join(HERE, "..", "data"))[0]; T = read_table().numpy()
    hub = Hub()
    try:
        X, D = load_net(ep, hub.F, hub.A, dev), load_net(tp, hub.F, hub.A, dev)
        def play(net, opp, jobs, seats, nets):
            specs, wj = split(jobs, 24)
            _, rows = hub.play(net, specs, [seats[j] for j in wj], [opp] * len(specs), record=True, dense=False, seed=SEED)
            return openers(rows, hub.F, phases, nets, T, dev)
        c0, o0, k0, _, d0 = play(D, None, [("net", "net", a.games, SEED, 1.0)], [-1], [D])
        c1, o1, k1, S1, x1, d1 = play(X, tp, [("net", "net", a.games, SEED + 1_000_000 * (s + 1), 1.0) for s in (0, 1)], [0, 1], [X, D])
    finally:
        hub.close()
    out = {}
    for who in [None] + list(range(NC)):
        s, t = (slice(None), slice(None)) if who is None else (c0 == who, o1 == who); name = "all" if who is None else chars[who]
        mix, dif = by_game(d0[s], k0[s]), by_game(x1[t] - d1[t], k1[t])
        own, sure_d, sure_x, tv = d1[t].mean(0), d0[s].max(1).mean(), x1[t].max(1).mean(), np.abs(x1[t] - d1[t]).sum(1).mean() / 2
        out[name] = dict(rows=[len(d0[s]), len(x1[t])], mix=mix[0].tolist(), mix_se=mix[1].tolist(), own_reply=own.tolist(), change=dif[0].tolist(), change_se=dif[1].tolist(), sure_target=float(sure_d), sure_exploiter=float(sure_x), tv=float(tv))
        print(f"{tn} as {name}: {len(d0[s])} cards; most likely kind {sure_d:.2f}. Facing it, {en} has {sure_x:.2f}, {tv:.2f} of its odds moved from {tn}'s ({len(x1[t])} cards)")
        if name in ("all", "BalBasBeta", "Gwen", "Gloria"):
            for i, k in enumerate(KINDS):
                print(f"  {k:20} {tn} plays {mix[0][i]:.3f} (se {mix[1][i]:.3f})   against it: {tn} would {own[i]:.3f}, {en} {own[i] + dif[0][i]:.3f}, change {dif[0][i]:+.3f} (se {dif[1][i]:.3f})")
    sit = situations(S1, x1, d1, k1, en, tn)
    put_blob(f"data/full/exp/{a.out}.json", dict(situations=sit, exploiter=ep, target=tp, games=a.games, kinds=KINDS, chars=out))


if __name__ == "__main__":
    main()
