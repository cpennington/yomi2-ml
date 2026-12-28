"""How alike do the loops play, and do they share weaknesses? (2026-12-28, Cale: "Can we estimate how similar play is between the three looping islands?")

  python python/loop_similarity.py --out NAME --play U=path W=path X=path --also U0=path ... --general exploiter=path:victim=path ... --single exploiter=path:victim=path:Character ... [--games 384]

1. The --play nets play each other, both seats, characters at random. At every position of theirs with a choice the odds of all nets (--play and --also) are read, so a difference is a difference of
   habit, not of situation. Per pair: the odds moved (total variation, 0 the same, 1 nothing in common) and how often the favorite move is the same, over all positions, over the combat cards and over
   the rest; for combat cards also by kind of card (python/card_habits.py). An --also net of the same island a few rounds older shows how much one player changes by itself. The kinds each net plays.
2. The same games' winners: head to head.
3. Every exploiter against its own victim and against the --play nets: does what beats one loop beat the others? One of a single character meets every net as that character; the net against itself
   with that character shows how strong the character is.
Stored as the blob data/full/exp/NAME.json. Env as python/swap_test.py; six-gem nets (python/yardstick.py six_gem_copy)."""
import argparse, itertools, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED = 58_000_000


def compare(p, q):
    """(odds moved, same favorite) per row of two odds tables [rows, moves]. Torch tensors or arrays."""
    return abs(p - q).sum(1) / 2, p.argmax(1) == q.argmax(1)


def table(values, game, groups):
    """{group: {metric: (mean, standard error over games)}}. values: {metric: [rows]}, groups: {group: row mask}. Pure."""
    from card_habits import by_game
    out = {}
    for g, m in groups.items():
        if m.any():
            r = {k: by_game(v[m][:, None].astype(float), game[m]) for k, v in values.items()}; out[g] = {k: (float(a[0]), float(b[0])) for k, (a, b) in r.items()}
    return out


def exploiter(text):
    """'name=path:victim=path[:Character]' -> (name, path, victim's name, victim's path, character or None). Pure."""
    a, b, *c = text.split(":"); return (*a.split("=", 1), *b.split("=", 1), c[0] if c else None)


def positions(play, nets, games, workers=24):
    """The recorded games of all pairs. Returns (game of each row, is it a combat card, character, {pair: metrics per row}, {net: odds by kind on the card rows}, {pair: [wins of the first, games]})."""
    import torch
    from act_head import read_table
    from card_habits import KINDS, NC, NG, OPENERS, kind_table, pool
    from hub import Hub, densify
    from hub_eval import split
    from ledger_log import NR, OFF_ZONES
    from nets import load_net
    dev = torch.device("cuda"); os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    ph = sorted(json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json")))["phases"]); cols = [OFF_ZONES + 15 * NR + ph.index(p) for p in OPENERS]
    K = kind_table(read_table().numpy()); pairs = list(itertools.combinations(nets, 2)); parts, kinds, wins, hub = [], [], {}, Hub()
    try:
        N = {k: load_net(p, hub.F, hub.A, dev) for k, p in nets.items()}
        for i, ((a, b), s) in enumerate(itertools.product(itertools.permutations(play, 2), (0, 1))):
            first = SEED + 100_000 * i; specs, _ = split([("net", "net", games, first, 1.0)], workers)
            res, rows = hub.play(N[a], specs, [s] * len(specs), [nets[b]] * len(specs), record=True, dense=False, seed=first)
            w = wins.setdefault("-".join(sorted((a, b))), [0, 0]); w[0] += sum((r["winner"] == s) == (a < b) for r in res); w[1] += len(res)
            key = np.char.add(f"{i}-", np.asarray(rows["key"]).astype(str))
            for at in range(0, len(rows["a"]), 16384):
                j = torch.arange(at, min(len(rows["a"]), at + 16384), device=dev); m = rows["m"][j].bool(); on = m.sum(1) >= 2; j, m = j[on], m[on]
                if not len(j):
                    continue
                x = densify(rows["fs"], j, hub.F); card = (x[:, cols] > 0).any(1).cpu().numpy()
                with torch.no_grad():
                    P = {k: torch.softmax(n(x, m)[0].float(), 1) for k, n in N.items()}
                c, g = x[:, :NC].argmax(1).cpu().numpy(), x[:, 2 * NC:2 * NC + NG].argmax(1).cpu().numpy(); kd = np.full((int(card.sum()), hub.A), len(KINDS) - 1); kd[:, :NR] = K[c[card], g[card]]
                parts.append((key[j.cpu().numpy()], card, c, np.stack([np.stack([v.float().cpu().numpy() for v in compare(P[q], P[r])], 1) for q, r in pairs], 1)))
                kinds.append(np.stack([pool(P[k].cpu().numpy()[card], kd) for k in nets], 1))
            del rows
    finally:
        hub.close()
    key, card, c, V = [np.concatenate(z) for z in zip(*parts)]
    return np.unique(key, return_inverse=True)[1], card, c, {f"{q}-{r}": V[:, i] for i, (q, r) in enumerate(pairs)}, dict(zip(nets, np.concatenate(kinds).transpose(1, 0, 2))), wins


def transfer(play, nets, exploiters, names, games, workers=24):
    """[{exploiter, char, victim, against: {net: win rate}, itself: {net: win rate of the net against itself as that character}}]"""
    import hub_eval
    ev = hub_eval.HubEval(workers); out = []
    try:
        for i, (n, p, vn, vp, char) in enumerate(exploiters):
            T = {vn: vp, **{k: nets[k] for k in play}}; f = lambda s: (f"--c{1 - s} {names.index(char)}",) if char else (); first = SEED + 20_000_000 + 1_000_000 * i
            def rate(me, opp):
                r = ev.play((me, 0), [((opp, 0), s, games, first + 100_000 * s, *f(s)) for s in (0, 1)], seed=first); return float(np.mean([g["winner"] == s for s in (0, 1) for g in r[s]]))
            out.append(dict(exploiter=n, char=char, victim=vn, against={k: rate(p, t) for k, t in T.items()}, itself={k: rate(t, t) for k, t in T.items()} if char else {}))
            print(f"  {n:14} {char or 'whole main':11} " + "  ".join(f"{k} {w:.3f}" + (f" (itself {out[-1]['itself'][k]:.3f})" if char else "") for k, w in out[-1]["against"].items()), flush=True)
    finally:
        ev.close()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--play", nargs="+", required=True); ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--general", nargs="*", default=[]); ap.add_argument("--single", nargs="*", default=[]); ap.add_argument("--games", type=int, default=384, help="recorded games a seat and ordered pair")
    ap.add_argument("--exploit-games", type=int, default=2048, help="games a seat and exploiter pair"); a = ap.parse_args()
    from card_habits import KINDS, by_game
    from yomi.db import put_blob
    names = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json"), encoding="utf-8"))["characters"]
    play = dict(x.split("=", 1) for x in a.play); nets = {**play, **dict(x.split("=", 1) for x in a.also)}
    game, card, c, V, Q, wins = positions(play, nets, a.games); groups = {"all": np.ones(len(card), bool), "card": card, "rest": ~card}
    print(f"{len(card)} positions with a choice, {card.sum()} of them combat cards, {len(np.unique(game))} games")
    res = dict(nets=nets, rows=len(card), cards=int(card.sum()), pairs={}, wins=wins, kinds=KINDS)
    print("odds moved (se) and same favorite move:   all positions          combat cards           the rest               combat cards by kind")
    for k, v in V.items():
        t = table({"moved": v[:, 0], "same": v[:, 1]}, game, groups); q, r = k.split("-"); b = by_game(np.abs(Q[q] - Q[r]).sum(1)[:, None] / 2, game[card]); t["kind"] = {"moved": (float(b[0][0]), float(b[1][0]))}
        t["by_char"] = {names[z]: float(v[card & (c == z), 0].mean()) for z in np.unique(c[card])}; res["pairs"][k] = t
        print(f"  {k:12}" + "".join(f"   {t[g]['moved'][0]:.3f} ({t[g]['moved'][1]:.3f}) {t[g]['same'][0]:.0%}" for g in groups) + f"   {b[0][0]:.3f} ({b[1][0]:.3f})")
    for q, r in itertools.combinations(play, 2):
        L = sorted(res["pairs"][f"{q}-{r}"]["by_char"].items(), key=lambda z: z[1]); print(f"  {q}-{r} combat cards by own character: least moved " + ", ".join(f"{n} {x:.2f}" for n, x in L[:4]) + "; most " + ", ".join(f"{n} {x:.2f}" for n, x in L[-4:]))
    res["mix"] = {k: [x.tolist() for x in by_game(v, game[card])] for k, v in Q.items()}
    print(f"{'kinds of card at the same positions':38}" + "".join(f"{k:>8}" for k in Q))
    for i, k in enumerate(KINDS):
        print(f"  {k:36}" + "".join(f"{res['mix'][n][0][i]:8.3f}" for n in Q))
    print("head to head: " + ", ".join(f"{k} {w / n:.3f} ({n} games)" for k, (w, n) in wins.items())); put_blob(f"data/full/exp/{a.out}.json", res)
    print("== the exploiters' win rates"); res["exploiters"] = transfer(play, nets, [exploiter(x) for x in a.general + a.single], names, a.exploit_games); put_blob(f"data/full/exp/{a.out}.json", res)


if __name__ == "__main__":
    main()
