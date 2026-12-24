"""Does a net overplay a kind of card? (2026-12-23: exploiters and stronger nets both play the fast attacks and reversals less than the net they beat)

  python python/thin_test.py --out NAME net=path ... [--games 8192]

The net plays itself, but in one seat one kind of combat card (python/card_habits.py's kinds) is taken out of its choices with a chance of --share, so its odds go to its other moves in
proportion. An arm's gain is its win rate minus the net's against itself on the same deals. The other seat does not react, so a gain above 0 means that the net plays this kind too often against
its own play; a loss means that the kind earns its place. Stored as the blob data/full/exp/NAME-NET.json, with the gain by the character played and faced.
Env: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 and an engine with the hub's "thin"."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED = 47_000_000
REVERSAL, FAST = "reversal attack (11+)", "fast attack (7-10)"


def moves(table, kinds):
    """[moves of these kinds] for each character and gem, in the order character * gems + gem. table: card_habits.kind_table. Pure."""
    from card_habits import KINDS
    ix = [KINDS.index(k) for k in kinds]
    return [np.flatnonzero(np.isin(row, ix)).tolist() for ch in table for row in ch]


def arms():
    """{arm: kinds}: each kind alone, and all attacks from speed 7 up."""
    from card_habits import KINDS
    return {k: [k] for k in KINDS if k not in ("ability", "other")} | {"attacks from 7": [FAST, REVERSAL]}


def by(vals, base, key):
    """{cell: (gain, standard error)} of the per-game differences. Pure."""
    from swap_test import gain
    v, b, k = np.asarray(vals, float), np.asarray(base, float), np.asarray(key)
    return {int(c): gain(v[k == c], b[k == c]) for c in np.unique(k)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=8192, help="games a seat and arm"); ap.add_argument("--share", type=float, default=1.0); a = ap.parse_args()
    import hub_eval
    from act_head import read_table
    from card_habits import kind_table, OPENERS, NC, NG
    from dashboard import vocab_names
    from swap_test import gain, PHASE0
    from yomi.db import put_blob
    ph = sorted(json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json")))["phases"]); cols = [PHASE0 + ph.index(p) for p in OPENERS]
    K = kind_table(read_table().numpy()); chars = vocab_names(os.path.join(HERE, "..", "data"))[0]; ev = hub_eval.HubEval()
    try:
        for spec in a.nets:
            name, path = spec.split("=", 1); base, rows = None, []
            for arm, kinds in [("none", None)] + list(arms().items()):
                ev.thin = kinds and (cols, a.share, NC, NG, moves(K, kinds))
                r = ev.play((path, 0), [((path, 0), s, a.games, SEED + s * 1_000_000) for s in (0, 1)], seed=SEED)
                score, me, it = [], [], []
                for s in (0, 1):
                    for x in sorted(r[s], key=lambda x: x["seed"]):
                        score.append(1.0 if x["winner"] == s else 0.5 if x["winner"] < 0 else 0.0); me.append(x[f"c{s}"]); it.append(x[f"c{1 - s}"])
                if base is None:
                    base = score; print(f"{name} against itself: {np.mean(base):.4f}", flush=True); continue
                if not ev.thin_rows:
                    raise RuntimeError(f"{arm}: no choice was thinned (an engine without the hub's thin?)")
                g, se = gain(score, base); per = ev.thin_rows / len(score)
                rows.append(dict(arm=arm, gain=g, se=se, per_game=per, as_char={chars[c]: v for c, v in by(score, base, me).items()}, against={chars[c]: v for c, v in by(score, base, it).items()}))
                print(f"{name} without {arm:20} gain {g:+.4f} (se {se:.4f})  choices without it {per:.2f} a game", flush=True)
            put_blob(f"data/full/exp/{a.out}-{name}.json", dict(net=path, share=a.share, games=2 * a.games, rows=rows))
    finally:
        ev.close()


if __name__ == "__main__":
    main()
