"""Unselected strength comparison across generations: every net vs Hard AI on the same seeds, and a round robin.

Training logs report each run's *best* eval, the maximum of many noisy evals, which drifts upward even when
nothing improves. Here every net plays the same fixed seeds once, so the numbers are directly comparable.

  python python/ladder.py --hard-games 2048 --h2h-games 512 name=path[:limit] ...
A net with `:1413` plays with its newer inputs zeroed (steady population and nets from before them).
The games play on the GPU hub (python/hub_eval.py; --engine bridge for the Python bridge), which stores the ladder in the database (table blobs, named data/full/ladder-hub.json
by default): hub games are not the bridge's games, so the two files are never mixed (a resume from a file of the other
engine is refused). Ensembles (a+b) need the bridge.
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_eval
from nets import load_net
from yomi.db import get_blob, put_blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", help="name=path[:feature_limit]")
    ap.add_argument("--hard-games", type=int, default=2048, help="games per seat vs Hard AI")
    ap.add_argument("--h2h-games", type=int, default=512, help="games per seat per pair")
    ap.add_argument("--out", default="data/full/ladder-hub.json",
                    help="resumed if it exists (data/full/ladder.json holds the old bridge ladders: not the same games)")
    a = ap.parse_args()
    old = get_blob(a.out)
    if old is not None and old.get("engine", "bridge") != "hub":
        raise SystemExit(f"{a.out} has bridge results (not the same games); pass a new --out")
    main_hub(a)


def main_hub(a):
    """The same ladder on the GPU hub: per net, its Hard AI games and its pairs with every later net in one call."""
    nets = {}
    for spec in a.nets:
        name, path, limit = hub_eval.parse(spec)
        if "+" in path:
            raise SystemExit(f"{name}: ensembles (a+b) were a bridge feature and aren't supported on the hub")
        nets[name] = (path, limit)
    out = get_blob(a.out) or {"engine": "hub", "hard": {}, "h2h": {}}   # resume
    names = list(nets)
    t0 = time.time()
    ev = hub_eval.HubEval()
    try:
        for xi, x in enumerate(names):
            ys = [y for y in names[xi + 1:] if f"{x} vs {y}" not in out["h2h"]]
            matches = ([] if x in out["hard"] else [("builtin", s, a.hard_games, 11_000_000) for s in (0, 1)]) +                       [(nets[y], s, a.h2h_games, 12_000_000) for y in ys for s in (0, 1)]
            if not matches:
                continue
            res = ev.play(nets[x], matches)
            if x not in out["hard"]:
                out["hard"][x] = (hub_eval.rate(res[0], 0) + hub_eval.rate(res[1], 1)) / 2
                res = res[2:]
                print(f"  {x:16s} vs Hard AI {out['hard'][x]:.3f}   [{time.time() - t0:.0f}s]", flush=True)
            for j, y in enumerate(ys):   # as the bridge: x's wins in seat 0, and 1 - y's wins with y in seat 0
                w0 = hub_eval.rate(res[2 * j], 0); w1 = 1 - float(np.mean([r["winner"] == 0 for r in res[2 * j + 1]]))
                out["h2h"][f"{x} vs {y}"] = (w0 + w1) / 2
                print(f"  {x:16s} vs {y:16s} {(w0 + w1) / 2:.3f}   [{time.time() - t0:.0f}s]", flush=True)
            put_blob(a.out, out)   # the ladder is a row of the database (blobs), named by --out
    finally:
        ev.close()
    print(f"vs Hard AI, {2 * a.hard_games} games each (+-{np.sqrt(0.25 / (2 * a.hard_games)):.3f}):", flush=True)
    for n in names:
        print(f"  {n:16s} {out['hard'][n]:.3f}", flush=True)


if __name__ == "__main__":
    main()
