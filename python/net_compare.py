"""How does a new net play next to an older one? (2026-12-25, for the release notes of an in-game bot)

  python python/net_compare.py --out NAME new=path old=path [--hard 4096] [--games 1024]

1. Both nets against the game's Hard AI on the same deals: win rate, by the net's character and gem, and the length of the games.
2. Head to head, both seats, recorded: how often each net takes each kind of action a game, and at the same positions between combats the two nets' move odds, pooled by move.
Which card a net picks for a combat is python/card_habits.py's part, where the gain comes from python/swap_test.py's. Stored as the blob data/full/exp/NAME.json. Env as python/swap_test.py."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED, NR = 71_000_000, 57
MOVES = {"c_done": "end the phase", "c_powerup": "power up", "c_exchange": "exchange", "c_ability": "use an ability", "c_gem_storm": "gem storm"}


def group(name):
    """The kind of a move between combats. Pure."""
    return MOVES.get(name, "play or pick a card" if name.split(" ")[0] in ("play", "click") else "other")


def scores(rows, seat):
    return np.array([1.0 if g["winner"] == seat else 0.5 if g["winner"] < 0 else 0.0 for g in sorted(rows, key=lambda g: g["seed"])])


def cells(who, a, b, names):
    """{name: (games, a's mean, b's mean, difference, its standard error)} for scores a and b on the same deals. Pure."""
    out = {}
    for k in np.unique(who):
        m = who == k; d = a[m] - b[m]; out[names[int(k)]] = (int(m.sum()), float(a[m].mean()), float(b[m].mean()), float(d.mean()), float(d.std(ddof=1) / np.sqrt(m.sum())))
    return out


def between(rows, nf, phases, nets, dev):
    """Rows of the choices between combats: game keys, the move taken, each net's odds by move."""
    import torch
    from hub import densify
    from ledger_log import OFF_ZONES
    col = OFF_ZONES + 15 * NR + sorted(phases).index("12"); K, A, P = [], [], [[] for _ in nets]
    for s in range(0, len(rows["a"]), 32768):
        i = torch.arange(s, min(len(rows["a"]), s + 32768), device=dev); x = densify(rows["fs"], i, nf); on = x[:, col] > 0; i, x = i[on], x[on]
        if not len(i):
            continue
        m = rows["m"][i].bool(); K.append(np.asarray(rows["key"])[i.cpu().numpy()]); A.append(rows["a"][i].cpu().numpy())
        for p, net in zip(P, nets):
            with torch.no_grad():
                p.append(torch.softmax(net(x, m)[0].float(), 1).cpu().numpy())
    return np.concatenate(K), np.concatenate(A), [np.concatenate(p) for p in P]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs=2); ap.add_argument("--out", required=True)
    ap.add_argument("--hard", type=int, default=4096, help="games a seat against Hard"); ap.add_argument("--games", type=int, default=1024, help="recorded games a seat"); a = ap.parse_args()
    import torch
    import hub_eval
    from card_habits import by_game
    from dashboard import vocab_names
    from hub import Hub
    from nets import load_net
    from technique_audit import action_names
    from yomi.db import put_blob
    root = os.environ.get("YOMI_ROOT", os.getcwd()); vocab = json.load(open(os.path.join(root, "data", "full", "vocab.json"))); chars, gems = vocab_names(os.path.join(root, "data"))
    (nn, np_), (on, op) = [x.split("=", 1) for x in a.nets]; out = dict(new=np_, old=op, hard_games=2 * a.hard, games=2 * a.games)
    ev = hub_eval.HubEval()
    try:
        R = [ev.play((p, 0), [("builtin", s, a.hard, SEED + s * 1_000_000) for s in (0, 1)], seed=SEED) for p in (np_, op)]
    finally:
        ev.close()
    S = [np.concatenate([scores(r[s], s) for s in (0, 1)]) for r in R]
    get = lambda r, k: np.array([g[f"{k}{s}"] for s in (0, 1) for g in sorted(r[s], key=lambda g: g["seed"])])
    if (get(R[0], "c") != get(R[1], "c")).any():
        raise RuntimeError("the two runs dealt different characters")
    d = S[0] - S[1]; out["hard"] = dict(new=float(S[0].mean()), old=float(S[1].mean()), diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                       turns=[float(np.mean([g["turns"] for s in (0, 1) for g in r[s]])) for r in R], char=cells(get(R[0], "c"), *S, chars), gem=cells(get(R[0], "g"), *S, gems))
    h = out["hard"]; print(f"against Hard, {len(d)} games each: {nn} {h['new']:.4f}, {on} {h['old']:.4f}, difference {h['diff']:+.4f} (se {h['se']:.4f}); turns a game {h['turns'][0]:.1f} and {h['turns'][1]:.1f}")
    for k in ("char", "gem"):
        for c, (n, x, y, e, s) in sorted(h[k].items(), key=lambda z: -z[1][1]):
            print(f"  {c:12} {n:5} games  {nn} {x:.3f}  {on} {y:.3f}  {e:+.3f} (se {s:.3f})")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off"); dev = torch.device("cuda"); hub = Hub()
    try:
        X, O = load_net(np_, hub.F, hub.A, dev), load_net(op, hub.F, hub.A, dev); names = action_names(); assert len(names) == hub.A, (len(names), hub.A)
        G = sorted({group(n) for n in names}); g = np.array([G.index(group(n)) for n in names]); out["groups"] = G; res = []
        for me, opp in ((X, op), (O, np_)):
            specs, wj = hub_eval.split([("net", "net", a.games, SEED + 5_000_000 + s * 1_000_000, 1.0) for s in (0, 1)], 24)
            r, rows = hub.play(me, specs, [int(j) for j in wj], [opp] * len(specs), record=True, dense=False, seed=SEED)
            k, act, P = between(rows, hub.F, vocab["phases"], (X, O), dev); res.append((r, wj, k, act, P))
    finally:
        hub.close()
    w = [float(np.mean([1.0 if z["winner"] == wj[z["worker"]] else 0.5 if z["winner"] < 0 else 0.0 for z in r])) for r, wj, *_ in res]
    print(f"head to head, {2 * a.games} games each: {nn} wins {w[0]:.3f}; {on} wins {w[1]:.3f} in a second set"); out["head"] = w
    pool = lambda p: np.stack([p[:, g == i].sum(1) for i in range(len(G))], 1)
    act = [np.bincount(g[z[3]], minlength=len(G)) / (2 * a.games) for z in res]; k = np.concatenate([res[0][2] * 2, res[1][2] * 2 + 1])
    x, o = (pool(np.concatenate([z[4][i] for z in res])) for i in (0, 1)); m, se = by_game(x - o, k)
    out["between"] = dict(rows=len(k), per_game=[v.tolist() for v in act], new=x.mean(0).tolist(), old=o.mean(0).tolist(), change=m.tolist(), se=se.tolist(), moved=float(np.abs(np.concatenate([z[4][0] - z[4][1] for z in res])).sum(1).mean() / 2))
    print(f"between combats: {len(k)} choices, {out['between']['moved']:.3f} of the odds differ")
    for i, n in enumerate(G):
        print(f"  {n:20} a game: {nn} {act[0][i]:.2f}, {on} {act[1][i]:.2f}   at the same positions: {nn} {x[:, i].mean():.3f}, {on} {o[:, i].mean():.3f}, change {m[i]:+.3f} (se {se[i]:.3f})")
    put_blob(f"data/full/exp/{a.out}.json", out)


if __name__ == "__main__":
    main()
