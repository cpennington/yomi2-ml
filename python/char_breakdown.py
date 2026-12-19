"""Where a net is weak: its win rate vs Hard AI by its own character and by the opponent's, both seats, fixed seeds.
A big spread across characters with similar move slots suggests the policy isn't sharing what it learns between
characters (the case for DouZero-style move features).

  python python/char_breakdown.py --net R.pt[:limit] --games 4096
The games play on the GPU hub (python/hub_eval.py).
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_eval
from nets import load_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--games", type=int, default=4096, help="per seat")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    p, _, lim = a.net.rpartition(":")
    path, lim = (p, int(lim)) if lim.isdigit() and p else (a.net, 0)
    ev = hub_eval.HubEval()
    try:
        res = ev.play((path, lim), [("builtin", s, a.games, 11_000_000) for s in (0, 1)])
    finally:
        ev.close()
    rows = [(r[f"c{seat}"], r[f"c{1 - seat}"], r["winner"] == seat) for seat in (0, 1) for r in res[seat]]
    report(a, rows)


def report(a, rows):
    chars = json.load(open("data/full/vocab.json"))["characters"]
    rows = np.array(rows, dtype=np.int64)
    se = np.sqrt(0.25 / (len(rows) / len(chars)))
    out = {"overall": float(rows[:, 2].mean()), "mine": {}, "theirs": {}}
    nc = len(chars)   # the full matchup table: wins and games for (my character, opponent's character)
    out["pairs"] = {"chars": chars, "wins": [[int(rows[(rows[:, 0] == i) & (rows[:, 1] == j), 2].sum()) for j in range(nc)] for i in range(nc)],
                    "games": [[int(((rows[:, 0] == i) & (rows[:, 1] == j)).sum()) for j in range(nc)] for i in range(nc)]}
    print(f"overall {out['overall']:.3f}; per character about +-{se:.3f}")
    for col, key in ((0, "mine"), (1, "theirs")):
        for c in range(len(chars)):
            sel = rows[rows[:, col] == c]
            if len(sel):
                out[key][chars[c]] = (float(sel[:, 2].mean()), int(len(sel)))
    print(f"{'character':12s} {'playing as':>10s} {'against':>8s}")
    for c in sorted(out["mine"], key=lambda c: out["mine"][c][0]):
        print(f"{c:12s} {out['mine'][c][0]:10.3f} {out['theirs'].get(c, (float('nan'),))[0]:8.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
