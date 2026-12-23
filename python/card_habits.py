"""What does an exploiter pick for a combat, and what mix is it answering? (2026-12-23, investigation exploiter-why: nearly all of an exploiter's gain comes from its combat cards)

  python python/card_habits.py --out NAME exploiter=path target=path [--games 2048]

Two sets of games: the target against itself (its own card mix, by the character it plays) and the exploiter against the target. On every combat-card decision of the second set both nets'
move odds are read at the same position, so the difference is a change of habit, not of situation. Cards are pooled by kind and speed. Also how sure each net is of its card (the chance of its
most likely kind), and how much the exploiter's odds differ from the target's (total variation, over kinds). Per character of the target, with standard errors over games.
Stored as the blob data/full/exp/NAME.json. Env as python/swap_test.py."""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NC, NG, SEED, OPENERS = 22, 6, 41_000_000, ("25", "26")
KINDS = ["fast attack (0-3)", "attack (4-6)", "slow attack (7-10)", "attack above 10", "fast throw (0-6)", "slow throw (7+)", "dodge", "low block", "high block", "full block", "ability", "other"]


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


def openers(rows, nf, phases, nets, T, dev):
    """The combat-card decisions of recorded rows: characters, game, and each net's odds by kind."""
    import torch
    from hub import densify
    from ledger_log import NR, OFF_ZONES
    ph = sorted(phases); cols = [OFF_ZONES + 15 * NR + ph.index(p) for p in OPENERS]; K = kind_table(T); out = []
    n = len(rows["a"])
    for a in range(0, n, 32768):
        i = torch.arange(a, min(n, a + 32768), device=dev); x = densify(rows["fs"], i, nf); on = (x[:, cols] > 0).any(1)
        i, x = i[on], x[on]
        if not len(i):
            continue
        c, o, g = x[:, :NC].argmax(1).cpu().numpy(), x[:, NC:2 * NC].argmax(1).cpu().numpy(), x[:, 2 * NC:2 * NC + NG].argmax(1).cpu().numpy(); m = rows["m"][i].bool()
        ps = []
        for net in nets:
            with torch.no_grad():
                l = net(x, m)[0].float()
            p = torch.softmax(l, 1).cpu().numpy(); k = np.full(p.shape, 11); k[:, :NR] = K[c, g]; ps.append(pool(p, k))   # moves 0 to NR - 1: "play" by rank
        out.append((c, o, np.asarray(rows["key"])[i.cpu().numpy()], *ps))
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
        c0, o0, k0, d0 = play(D, None, [("net", "net", a.games, SEED, 1.0)], [-1], [D])
        c1, o1, k1, x1, d1 = play(X, tp, [("net", "net", a.games, SEED + 1_000_000 * (s + 1), 1.0) for s in (0, 1)], [0, 1], [X, D])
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
    put_blob(f"data/full/exp/{a.out}.json", dict(exploiter=ep, target=tp, games=a.games, kinds=KINDS, chars=out))


if __name__ == "__main__":
    main()
