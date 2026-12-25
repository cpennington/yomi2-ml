"""Win rates against one target that always plays one character, and against it as dealt (2026-12-25: is a single-character exploiter better there than a general one?).

  python python/char_read.py --out NAME --char BalBasBeta target=path name=path ... [--games 8192]

Every net, the target itself among them, plays the target on the same deals: with the target's character fixed, and with every character. The gain is over the target in the same seat.
Stored as the blob data/full/exp/NAME.json. Env as python/swap_test.py."""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SEED = 61_000_000


def scores(rows):
    """Per seat the result rows of the net in seats 0 and 1 -> its score a game, in seed order. Pure."""
    return [1.0 if g["winner"] == s else 0.5 if g["winner"] < 0 else 0.0 for s in (0, 1) for g in sorted(rows[s], key=lambda g: g["seed"])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+", help="the target first"); ap.add_argument("--out", required=True); ap.add_argument("--char", required=True)
    ap.add_argument("--games", type=int, default=8192, help="games a seat"); a = ap.parse_args()
    import hub_eval
    from dashboard import vocab_names
    from swap_test import gain
    from yomi.db import put_blob
    nets = [x.split("=", 1) for x in a.nets]; c = vocab_names(os.path.join(HERE, "..", "data"))[0].index(a.char); target = (nets[0][1], 0); res = []; ev = hub_eval.HubEval()
    try:
        for where, opt in ((a.char, lambda s: (f"--c{1 - s} {c}",)), ("any", lambda s: ())):
            base = None
            for i, (name, path) in enumerate(nets):
                x = scores(ev.play((path, 0), [(target, s, a.games, SEED + s * 1_000_000 + (0 if opt(s) else 10_000_000), *opt(s)) for s in (0, 1)], seed=SEED + i))
                base = x if base is None else base; g, se = gain(x, base); res.append(dict(net=name, target_as=where, win_rate=float(np.mean(x)), gain=g, se=se))
                print(f"{name:14} against {nets[0][0]} as {where:12} {np.mean(x):.4f}  gain {g:+.4f} (se {se:.4f})", flush=True)
    finally:
        ev.close()
    put_blob(f"data/full/exp/{a.out}.json", dict(nets=dict(nets), char=a.char, games=2 * a.games, rows=res))


if __name__ == "__main__":
    main()
