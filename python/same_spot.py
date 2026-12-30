"""Two exploiters of one target in the same positions: where do they choose differently, and which of those choices win? (2026-12-25, Cale: "let's do that position by position comparison", BalBasBeta)

  python python/same_spot.py --out NAME --char BalBasBeta old=path new=path target=path [before=path] [--games 4096] [--arm-games 8192] [--json FILE]

python/looks.py queues it on the Mac for every exploiter of a single character: old is then the general exploiter it started from.
1. Positions: old and new each play the target, which always has the character; at every combat card either picks, the odds of old, new and target are read at that same position
   (python/card_habits.py's kinds): the mix, the odds moved between old and new, by situation and by their own character.
2. Worth: old plays the target and new makes only its combat cards, or only those of one situation (python/swap_test.py's situation_arms). The gain is over old alone on the same deals.
   Two arms take a fifth of old's high blocks and dodges away (hub option thin): if that brings the gain, it is the mix; if not, it is which positions they are played in.
   For River, Midori, Lum and BalBasBeta also by the character's state (stance, Dragon Form, items, range: python/char_states.py), in both steps.
3. With before (the target's net at the time old beat it): the same two steps for the target's own seat against old, target against before. What did the target change?
Stored as the blob data/full/exp/NAME.json, or with --json in that file once everything is measured (the Mac has no run database). Env as python/swap_test.py, with an engine that has the hub's "thin"."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED = 53_000_000


def force(seat, char):
    """The engine option that gives the seat this character. Pure."""
    return f"--c{seat} {char}"


def known(its, char):
    """The characters openers() read for the side that was dealt char, with Midori and Grave put right: a Dragon Form that dragon() misses reads as Grave, and now and then an effect of
    Grave's shares Dragon Form's hashed column and reads as Midori (one row in some 10,000; look-x32-grave, 2026-12-30). Pure."""
    from char_states import MIDORI
    return np.where(np.isin(its, (0, MIDORI)) & (char in (0, MIDORI)), char, its)


def by_group(x, d, group, names, least=100):
    """[(name, rows, odds moved, change of the mix by kind)] of x against d [rows, kinds] for every group with enough rows, most moved first. Pure."""
    out = []
    for g in np.unique(group):
        m = group == g
        if m.sum() >= least:
            out.append((names[g], int(m.sum()), float(np.abs(x[m] - d[m]).sum(1).mean() / 2), (x[m] - d[m]).mean(0).tolist()))
    return sorted(out, key=lambda r: -r[2])


def positions(nets, plays, char, games, me_has, workers=24):
    """Combat-card positions with the odds by kind of all nets {name: path}. plays: [(who acts, against whom)]; me_has: the acting side has the character, else the other side.
    Returns (own character, other's character, game, situations, {name: odds})."""
    import torch
    from hub import Hub
    from hub_eval import split
    from nets import load_net
    from act_head import read_table
    from card_habits import openers
    from char_states import columns
    from ppo_update import pick_device
    dev = pick_device(); os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    V = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json"), encoding="utf-8")); ph = V["phases"]; more = [(None, [c], 1) for c in columns(V["characters"][char], int(not me_has))]; T = read_table().numpy(); hub = Hub(); parts = []
    try:
        N = {k: load_net(p, hub.F, hub.A, dev) for k, p in nets.items()}
        for i, (a, b) in enumerate(plays):
            for s in (0, 1):
                first = SEED + 1_000_000 * (2 * i + s); specs, _ = split([("net", "net", games, first, 1.0)], workers)
                specs = [sp + (0.0, 0, force(s if me_has else 1 - s, char)) for sp in specs]
                _, rows = hub.play(N[a], specs, [s] * len(specs), [nets[b]] * len(specs), record=True, dense=False, seed=first)
                c, o, key, S, *p = openers(rows, hub.F, ph, list(N.values()), T, dev, more)
                its = known(c if me_has else o, char); c, o = (its, o) if me_has else (c, its)
                if not (its == char).all():
                    raise RuntimeError("the character was not fixed")
                parts.append((c, o, np.char.add(f"{i}{s}-", key.astype(str)), S, *p))
    finally:
        hub.close()
    z = [np.concatenate(x) for x in zip(*parts)]
    return z[0], z[1], np.unique(z[2], return_inverse=True)[1], z[3], dict(zip(nets, z[4:]))


def by_state(char, side, S, Q, new, old, game, KINDS):
    """Prints and returns the mixes of all nets and the odds moved, by the character's state. S: rows by char_states.columns(char, side)."""
    from card_habits import by_game
    from char_states import masks
    out = []
    for name, m in masks(char, side, S).items():
        if not m.any():
            continue
        q, se = by_game((np.abs(Q[new] - Q[old]).sum(1) / 2)[m][:, None], game[m]); mix = {k: v[m].mean(0) for k, v in Q.items()}; c, cs = by_game((Q[new] - Q[old])[m], game[m])
        out.append(dict(state=name, games=int(len(np.unique(game[m]))), share=float(m.mean()), tv=float(q[0]), se=float(se[0]), mix={k: v.tolist() for k, v in mix.items()}, change=c.tolist(), change_se=cs.tolist()))
        print(f"  {char}, {name}: {m.mean():.1%} of the cards, {q[0]:.3f} of the odds moved (se {se[0]:.3f}): " + "; ".join(f"{KINDS[i]} {mix[old][i]:.2f} for {old}, {mix[new][i]:.2f} for {new}" for i in np.argsort(-np.abs(c))[:5]))
    return out


def contrast(P, new, old, also, names, me_has):
    """Prints and returns where the odds of new and old differ at the same positions; also: a third net shown beside them."""
    from card_habits import KINDS, SITUATION, by_game, situations
    c, o, game, S, Q = P; n = len(SITUATION); S, more = S[:, :n], S[:, n:]; m = {k: by_game(v, game) for k, v in Q.items()}; d = by_game(Q[new] - Q[old], game)
    print(f"{len(game)} positions, {len(np.unique(game))} games; odds moved: " + ", ".join(f"{a} and {b} {np.abs(Q[a] - Q[b]).sum(1).mean() / 2:.3f}" for a, b in ((old, new), (also, old), (also, new)) if a != b))
    print(f"  {'kind':22}" + "".join(f"{k:>9}" for k in Q) + f"   {new} - {old} (se)")
    for i, k in enumerate(KINDS):
        print(f"  {k:22}" + "".join(f"{v[0][i]:9.3f}" for v in m.values()) + f"   {d[0][i]:+.3f} ({d[1][i]:.3f})")
    sit = situations(S, Q[new], Q[old], game, new, old); G = by_group(Q[new], Q[old], o if me_has else c, names)
    for n, r, tv, ch in G:
        t = np.argsort(-np.abs(ch))[:3]; print(f"  {'against' if me_has else 'as'} {n:12} {r:5} cards, {tv:.2f} moved: " + ", ".join(f"{KINDS[i]} {ch[i]:+.2f}" for i in t))
    char = names[c[0] if me_has else o[0]]; state = {"states": by_state(char, int(not me_has), more, Q, new, old, game, KINDS)} if more.shape[1] else {}
    return dict(state, rows=len(game), kinds=KINDS, mix={k: v[0].tolist() for k, v in m.items()}, change=d[0].tolist(), change_se=d[1].tolist(), situations=sit, by_char=G)


def worth(me, opp, new, char, me_has, games, thin=True, workers=24):
    """Prints and returns the arms: me against opp, new making some of me's choices. All arms play the same deals."""
    import hub_eval
    from swap_test import arms, situation_arms, gain
    from char_states import state_arms
    V = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json"), encoding="utf-8")); ph = V["phases"]; ev = hub_eval.HubEval(workers); out, base = [], None
    A = [("none", None, None), ("all", ([], False, []), None)] + [(k, v, None) for k, v in {**situation_arms(ph), **state_arms(ph, V["characters"][char], int(not me_has))}.items()]
    if thin:
        from act_head import read_table
        from card_habits import kind_table
        from thin_test import moves
        T = kind_table(read_table().numpy()); card = arms(ph)["card"][0]
        A += [(f"a fifth less {k}", None, (card, 0.2, T.shape[0], T.shape[1], moves(T, [k]))) for k in ("high block", "dodge")]
    try:
        for name, sw, th in A:
            ev.swap = sw and ((new, 0), *sw); ev.thin = th
            r = ev.play((me, 0), [((opp, 0), s, games, SEED + 20_000_000 + s * 1_000_000, force(s if me_has else 1 - s, char)) for s in (0, 1)], seed=SEED)
            x = [1.0 if g["winner"] == s else 0.5 if g["winner"] < 0 else 0.0 for s in (0, 1) for g in sorted(r[s], key=lambda g: g["seed"])]
            base = x if base is None else base; g, se = gain(x, base); out.append(dict(arm=name, win_rate=float(np.mean(x)), gain=g, se=se, share=ev.swap_share if sw else 0.0))
            print(f"  {name:32} {np.mean(x):.4f}  gain {g:+.4f} (se {se:.4f})  share of the decisions {out[-1]['share']:.3f}", flush=True)
    finally:
        ev.close()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+", help="old=, new=, target= and optionally before="); ap.add_argument("--out", required=True); ap.add_argument("--char", required=True)
    ap.add_argument("--games", type=int, default=4096, help="recorded games a seat and pair"); ap.add_argument("--arm-games", type=int, default=8192, help="games a seat and arm")
    ap.add_argument("--json", metavar="FILE", help="the result goes here, not to the run database"); ap.add_argument("--workers", type=int, default=24, help="game workers"); a = ap.parse_args()
    n = dict(x.split("=", 1) for x in a.nets); names = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json"), encoding="utf-8"))["characters"]; c = names.index(a.char); res = dict(nets=n, char=a.char)
    def save():
        if not a.json:
            from yomi.db import put_blob
            put_blob(f"data/full/exp/{a.out}.json", res)
    print(f"== the exploiters' cards against the target as {a.char}")
    res["exploiters"] = contrast(positions({k: n[k] for k in ("old", "new", "target")}, [("old", "target"), ("new", "target")], c, a.games, False, a.workers), "new", "old", "target", names, False); save()
    print("== old against the target, new making some of its choices"); res["worth"] = worth(n["old"], n["target"], n["new"], c, False, a.arm_games, workers=a.workers); save()
    if "before" in n:
        print(f"== the target's own cards as {a.char} against old: now (target) and when old beat it (before)")
        res["target"] = contrast(positions({k: n[k] for k in ("before", "target", "old")}, [("target", "old"), ("before", "old")], c, a.games, True, a.workers), "target", "before", "target", names, True); save()
        print("== before against old, target making some of its choices"); res["target_worth"] = worth(n["before"], n["old"], n["target"], c, True, a.arm_games, thin=False, workers=a.workers); save()
    if a.json:
        with open(a.json + ".part", "w", encoding="utf-8") as f:
            json.dump(res, f)
        os.replace(a.json + ".part", a.json)


if __name__ == "__main__":
    main()
