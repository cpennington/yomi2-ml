"""Which decisions does an exploiter win by? (2026-12-23, Cale: why does an exploiter win more against a top net than the net against itself?)

  python python/swap_test.py --out NAME exploiter=path target=path [--games 4096]

The target plays itself, but in one seat the exploiter makes some of the decisions: one kind (the card for a combat, the choices between combats, combos, the rest), all but one kind, or all of
one stretch of the game. An arm's gain is its win rate minus the target's against itself. A kind's gain "alone" says what the exploiter's choices are worth inside the target's play, "all but"
what its advantage loses without them. The two differ when kinds work together, and the parts need not add up. Every arm plays the same deals.
Shows how the exploiter profits, not where the target errs. Stored as the blob data/full/exp/NAME.json, with each arm's win rate by the character played.
--map: instead of the arms, the exploiter in every decision against the target's own play on --games deals a seat, split by character, gem and character matchup (Cale: does it win across all
matchups or only in some?). The spread is the standard deviation of the true gains between the cells, after taking off what chance alone gives.
Env: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 and an engine with the hub's "swap"."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED, PHASE0, TURN = 23_000_000, 931, 1011   # FullEncoder's columns: the current phase (one column each, in name order), the turn number / 30
KINDS = {"card": ("25", "26"), "between": ("12",), "combo": ("31", "32")}
TURNS = {"turns 1-3": (0, 3), "turns 4-6": (4, 6), "turns 7+": (7, 999)}


def arms(phases):
    """{arm: (columns, not, ranges)} for the hub's swap. phases: the vocabulary's phase names. Pure."""
    ph = sorted(phases); col = {k: [PHASE0 + ph.index(x) for x in v] for k, v in KINDS.items()}
    known = [c for v in col.values() for c in v]
    out = {"all": ([], False, [])}
    for k, v in col.items():
        out[k] = (v, False, []); out["all but " + k] = (v, True, [])
    out["other"] = (known, True, []); out["all but other"] = (known, False, [])
    for k, (a, b) in TURNS.items():
        out[k] = ([], False, [(TURN, (a - 0.5) / 30, (b + 0.5) / 30)])
    return out


SPLITS = {"own hand": (62, 10, [(-99, 7), (8, 9), (10, 99)]), "its hand": (72, 10, [(-99, 7), (8, 8), (9, 99)]), "own life": (56, 100, [(-99, 50), (51, 75), (76, 999)]), "its life": (66, 100, [(-99, 33), (34, 67), (68, 999)]),
          "turn": (TURN, 30, [(-9, 5), (6, 10), (11, 999)]), "own knocked down": (59, 1, [(0, 0), (1, 1)]), "its knocked down": (69, 1, [(0, 0), (1, 1)])}   # column, its scale, value ranges


def situation_arms(phases):
    """The combat card only, in one situation at a time; the parts of a split cover every card decision once. "own" is the exploiter's side. Pure."""
    ph = sorted(phases); card = [PHASE0 + ph.index(x) for x in KINDS["card"]]
    return {"card": (card, False, [])} | {f"card, {k} {'at most ' + str(b) if a < 0 else 'from ' + str(a) if b >= 99 else str(a) if a == b else f'{a} to {b}'}": (card, False, [(c, (a - 0.5) / s, (b + 0.5) / s)])
                                          for k, (c, s, parts) in SPLITS.items() for a, b in parts}


# River's stances are effects of the player, hashed into one column each (FullEncoder: "FS" and "HS" of 128, own and the other side's). For River's side only: other effects share the columns.
EFFECTS, FINESSE, HYPER = 1029, 94, 44
STANCES = {"base stance": (0, 0), "Finesse": (1, 0), "Hyper Finesse": (0, 1)}


def stance_arms(phases, river_is_me):
    """situation_arms by River's stance, then by its hand in each: in stance the hand is another one, so a split by hand size alone mixes the two. Pure."""
    card, side = situation_arms(phases)["card"][0], EFFECTS + 128 * (not river_is_me); hand = 62 if river_is_me else 72; out = {}
    is_ = lambda col, v: (col, v - 0.5, v + 0.5)
    for k, (f, h) in STANCES.items():
        at = [is_(side + FINESSE, f), is_(side + HYPER, h)]; out[f"card, River in {k}"] = (card, False, at)
        for w, lo, hi in (("at most 7", -99, 7), ("from 8", 8, 99)):
            out[f"card, River in {k}, its hand {w}"] = (card, False, at + [(hand, (lo - 0.5) / 10, (hi + 0.5) / 10)])
    return out


def gain(x, base):
    """(mean gain, standard error) of an arm's per-game scores over the base's on the same deals. Pure."""
    d = np.asarray(x, float) - np.asarray(base, float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def spread(cells):
    """(standard deviation of the true gains between cells, share of cells more than two standard errors above 0, below 0). cells: [(gain, standard error)]. Pure."""
    g, se = np.array(cells, float).T
    return float(np.sqrt(max(0.0, g.var(ddof=1) - np.mean(se ** 2)))), float(np.mean(g > 2 * se)), float(np.mean(g < -2 * se))


def split(rows, key):
    """{cell: (games, target's own win rate, gain, standard error)}. rows: per deal dict(c, o, g, h, base, x) with the scores of the target and of the exploiter; key: row -> cell. Pure."""
    by = {}
    for r in rows:
        by.setdefault(key(r), []).append((r["base"], r["x"]))
    return {k: (len(v), float(np.mean([b for b, _ in v])), *gain([x for _, x in v], [b for b, _ in v])) for k, v in by.items() if len(v) > 1}


def play_map(ev, hub_eval, ep, tp, games, seed):
    """One row per deal and seat: characters and gems of the seat (c, g) and of the other (o, h), the target's score there and the exploiter's."""
    out = []
    for net, k in ((tp, "base"), (ep, "x")):
        r = ev.play((net, 0), [((tp, 0), s, games, seed + s * 1_000_000) for s in (0, 1)], seed=seed)
        i = 0
        for s in (0, 1):
            for x in sorted(r[s], key=lambda x: x["seed"]):
                me = (x[f"c{s}"], x[f"c{1 - s}"], x[f"g{s}"], x[f"g{1 - s}"])
                if k == "base":
                    out.append(dict(zip("cogh", me)))
                elif tuple(out[i][z] for z in "cogh") != me:
                    raise RuntimeError("the two runs dealt different matchups")
                out[i][k] = 1.0 if x["winner"] == s else 0.5 if x["winner"] < 0 else 0.0; i += 1
    return out


def deal_cells(rows):
    """[[c, o, g, h, deals, the target's own score, the exploiter's]] by both characters and both gems, as sums (python/matchup_limits.py fits the gems on them). Pure."""
    by = {}
    for r in rows:
        v = by.setdefault((r["c"], r["o"], r["g"], r["h"]), [0, 0.0, 0.0]); v[0] += 1; v[1] += r["base"]; v[2] += r["x"]
    return [[int(z) for z in k] + v for k, v in sorted(by.items())]


def report_map(rows, chars, gems, name):
    t = {"character": split(rows, lambda r: chars[r["c"]]), "against character": split(rows, lambda r: chars[r["o"]]), "gem": split(rows, lambda r: gems[r["g"]]),
         "against gem": split(rows, lambda r: gems[r["h"]]), "matchup": split(rows, lambda r: chars[r["c"]] + " vs " + chars[r["o"]])}
    g, se = gain([r["x"] for r in rows], [r["base"] for r in rows])
    print(f"{name}: {len(rows)} deals, exploiter {np.mean([r['x'] for r in rows]):.4f}, the target itself {np.mean([r['base'] for r in rows]):.4f}, gain {g:+.4f} (se {se:.4f})")
    for k, v in t.items():
        sd, up, down = spread([(x[2], x[3]) for x in v.values()]); o = sorted(v.items(), key=lambda kv: -kv[1][2])
        print(f"by {k}: {len(v)} cells, true spread {sd:.3f}, {up:.0%} clearly above 0, {down:.0%} clearly below")
        for n, (m, b, gg, s) in (o if len(o) <= 25 else o[:12] + o[-12:]):
            print(f"  {n:28} {m:6} deals  itself {b:.3f}  gain {gg:+.3f} (se {s:.3f})")
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs=2); ap.add_argument("--out", required=True); ap.add_argument("--games", type=int, default=4096, help="games a seat and arm")
    ap.add_argument("--arms", help="only these, comma-separated"); ap.add_argument("--map", action="store_true"); ap.add_argument("--situations", action="store_true", help="the arms of situation_arms"); a = ap.parse_args()
    import hub_eval
    from yomi.db import put_blob
    (en, ep), (tn, tp) = [x.split("=", 1) for x in a.nets]
    A = (situation_arms if a.situations else arms)(json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json")))["phases"])
    if a.arms:
        A = {k: A[k] for k in a.arms.split(",")}
    ev = hub_eval.HubEval(); rows, res = [], {}
    if a.map:
        from dashboard import vocab_names
        chars, gems = vocab_names(os.path.join(HERE, "..", "data"))
        try:
            rows = play_map(ev, hub_eval, ep, tp, a.games, SEED + 10_000_000); t = report_map(rows, chars, gems, f"{en} against {tn}")
        finally:
            ev.close()
        put_blob(f"data/full/exp/{a.out}.json", dict(exploiter=ep, target=tp, games=2 * a.games, map=t, cells=deal_cells(rows), chars=chars, gems=gems)); return
    try:
        for arm, sw in [("none", None)] + list(A.items()):
            ev.swap = sw and ((ep, 0), *sw)
            r = ev.play((tp, 0), [((tp, 0), s, a.games, SEED + s * 1_000_000) for s in (0, 1)], seed=SEED)
            score, chars = [], []
            for s in (0, 1):
                for x in sorted(r[s], key=lambda x: x["seed"]):
                    score.append(1.0 if x["winner"] == s else 0.5 if x["winner"] < 0 else 0.0); chars.append(x["c0"] if s == 0 else x["c1"])
            res[arm] = score; g, se = gain(score, res["none"])
            by = {int(c): float(np.mean([v for v, k in zip(score, chars) if k == c])) for c in sorted(set(chars))}
            rows.append(dict(arm=arm, win_rate=float(np.mean(score)), gain=g, se=se, share=ev.swap_share if sw else 0.0, by_char=by))
            print(f"{en} in {tn}: {arm:32} {rows[-1]['win_rate']:.4f}  gain {g:+.4f} (se {se:.4f})  its share of the decisions {rows[-1]['share']:.3f}", flush=True)
    finally:
        ev.close()
    put_blob(f"data/full/exp/{a.out}.json", dict(exploiter=ep, target=tp, games=2 * a.games, rows=rows))


if __name__ == "__main__":
    main()
