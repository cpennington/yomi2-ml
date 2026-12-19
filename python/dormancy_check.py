"""Dormant and dead hidden units across checkpoints: did the plateaued nets lose capacity over training?

  YOMI_SPEED_INPUTS=1 python python/dormancy_check.py --nets data/full/imitw/net.pt data/full/sp1/last.pt ...
For each net: up to --rows positions from its own games vs Hard AI (both seats, on the GPU hub), then per hidden layer the share of
dormant units (mean activation <= 0.025 of the layer's mean; Sokar et al. 2023) and dead units (never active), the
same measure as full_stream --dormant-every (full_stream.Dormancy). Prints one line per net.
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import load_net
from full_stream import Dormancy
from hub import Hub, densify
from hub_eval import split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=128, help="games per seat")
    ap.add_argument("--rows", type=int, default=16384)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")   # a check's hub takes no remote workers
    hub = Hub()
    try:
        for path in a.nets:
            if not os.path.exists(path):
                print(f"{path}: missing"); continue
            report(a, path, load_net(path, hub.F, hub.A, dev).eval(), hub, dev)
    finally:
        hub.close()


def report(a, path, net, hub, dev):
    """The net's games vs Hard AI in both seats (sampled moves); up to a.rows of its own decisions, chosen at random."""
    specs, _ = split([("net", "builtin", a.games, 7_100_000, 1.0), ("builtin", "net", a.games, 7_100_000, 1.0)], 16)
    _, rows = hub.play(net, specs, [-1] * len(specs), [None] * len(specs), k=32, record=True, dense=False, seed=7_100_000)
    n = len(rows["a"])
    i = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.rows].to(dev)
    X = densify(rows["fs"], i, rows["nf"]); M = rows["m"][i]
    d = Dormancy(net, rows=a.rows)
    with torch.no_grad():
        net(X, M)
    r = d.result()
    L = len(d.scores)
    print(f"{path:55s} hidden {net.pi.in_features:5d}  dormant " + " / ".join(f"{r[f'dormant_l{j}']:.1%}" for j in range(L))
          + "   dead " + " / ".join(f"{r[f'dead_l{j}']:.1%}" for j in range(L)) + f"   |w| {r['weight_norm']:.0f}", flush=True)


if __name__ == "__main__":
    main()
