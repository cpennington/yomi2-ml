"""Are a net's nearly silent hidden units unused, or specialists that fire only for some characters or gems?

  YOMI_SPEED_INPUTS=1 python python/dormancy_specialists.py --net data/full/fresh/r16-reader-main/best.pt
Plays --games per seat vs Hard AI (both seats) and keeps up to --rows positions. Per hidden layer: units that are
dormant over all positions (mean activation <= 0.025 of the layer mean, as plasticity.Dormancy) are split into
  specialist: within some key (my character, opponent's character, my gem, opponent's gem) with >= --min-rows
              positions, the unit's mean activation reaches >= --spec of the layer's overall mean,
  unused:     dead or quiet everywhere.
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import load_net
from plasticity import Dormancy
from hub import Hub, densify
from hub_eval import split
from char_adapter import keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--games", type=int, default=512, help="games per seat")
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--min-rows", type=int, default=500)
    ap.add_argument("--spec", type=float, default=0.1)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")   # an analysis hub takes no remote workers
    hub = Hub()
    try:
        net = load_net(a.net, hub.F, hub.A, dev).eval()
        nc, ng = keys()
        specs, _ = split([("net", "builtin", a.games, 7_200_000, 1.0), ("builtin", "net", a.games, 7_200_000, 1.0)], 16)
        _, rows = hub.play(net, specs, [-1] * len(specs), [None] * len(specs), k=32, record=True, dense=False, seed=7_200_000)
        n_all = len(rows["a"])
        i = torch.randperm(n_all, generator=torch.Generator().manual_seed(0))[:a.rows].to(dev)
        X = densify(rows["fs"], i, rows["nf"]).float()
    finally:
        hub.close()
    groups = {"my char": X[:, :nc], "opp char": X[:, nc:2 * nc], "my gem": X[:, 2 * nc:2 * nc + ng],
              "opp gem": X[:, 2 * nc + ng:2 * nc + 2 * ng]}
    d = Dormancy(net)
    sums, n = None, 0
    gsums = {k: None for k in groups}
    with torch.no_grad():
        for i in range(0, len(X), 16384):
            xb = X[i:i + 16384]
            acts = d.activations(xb)
            s = [h.float().sum(0) for h in acts]
            sums = s if sums is None else [p + q for p, q in zip(sums, s)]
            for k, G in groups.items():
                g = G[i:i + 16384]   # one-hot [rows, keys]
                gs = [g.t() @ h.float() for h in acts]   # [keys, units]
                gsums[k] = gs if gsums[k] is None else [p + q for p, q in zip(gsums[k], gs)]
            n += len(xb)
    d.hook.remove()
    print(f"{a.net}: {n:,} positions vs Hard AI")
    for j, s in enumerate(sums):
        mean = s / n; lm = mean.mean().clamp_min(1e-12)
        dorm = (mean / lm) <= 0.025
        spec = torch.zeros_like(dorm); best_key = {}
        for k, G in groups.items():
            cnt = G.sum(0)   # rows per key
            ok = cnt >= a.min_rows
            if not ok.any():
                continue
            gm = gsums[k][j] / cnt.clamp_min(1)[:, None]   # [keys, units]
            gm[~ok] = 0
            hit = (gm / lm >= a.spec).any(0)
            spec |= hit
            for u in (dorm & hit).nonzero().flatten().tolist():
                best_key.setdefault(k, 0); best_key[k] += 1
        nd = int(dorm.sum()); ns = int((dorm & spec).sum()); dead = int((mean == 0).sum())
        print(f"  layer {j}: {len(mean)} units, nearly silent {nd} ({nd / len(mean):.1%}): specialists {ns}, unused {nd - ns} (fully dead {dead})"
              + (f"; specialist keys {best_key}" if best_key else ""))


if __name__ == "__main__":
    main()
