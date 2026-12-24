"""Did a bigger training step close a weak spot? (2026-12-24, investigation bigger-steps)

  python python/step_read.py --out NAME net=path ... [--games 2048]

Each net against fixed exploiters: the two strong ones its training pool held (r49, r51) and two it never met (0418i's and 0418k's, trained against D r56), the same deals for every net, both
seats. Prints each net's win rates, stored as the blob data/full/exp/NAME.json.
Env: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50."""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED = 83_000_000
EXPLOITERS = {"met: r49": "data/full/fresh/r49-reader-exploiter/snapshot.pt", "met: r51": "data/full/fresh/r51-reader-exploiter/last.pt",
              "new: from E": "data/full/exp/eh-d56-from-e-s1/last.pt", "new: from F": "data/full/exp/eh-d56-from-f-s1/last.pt"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=2048, help="games per seat"); a = ap.parse_args()
    import hub_eval
    from yomi.db import put_blob
    ev = hub_eval.HubEval(); out = {}
    try:
        print("win rate".ljust(16), *(e.ljust(12) for e in EXPLOITERS))
        for name, path in (x.split("=", 1) for x in a.nets):
            res = ev.play((path, 0), [((p, 0), s, a.games, SEED) for p in EXPLOITERS.values() for s in (0, 1)])
            out[name] = {e: float(np.mean([hub_eval.rate(res[2 * i + s], s) for s in (0, 1)])) for i, e in enumerate(EXPLOITERS)}
            print(name.ljust(16), *(f"{v:.3f}".ljust(12) for v in out[name].values()), flush=True)
    finally:
        ev.close()
    put_blob(f"data/full/exp/{a.out}.json", dict(games=2 * a.games, rates=out, exploiters=EXPLOITERS, nets=dict(x.split("=", 1) for x in a.nets)))


if __name__ == "__main__":
    main()
