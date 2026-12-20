"""How often does a net's own best option match the counterfactual rollouts' best? On the held-out games of a cf data set (python/cf_aux.py).
  python python/cf_eval.py --data data-E.tsv,data-D.tsv  tag=path.pt [tag=path.pt ...]"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from nets import load_net
import cf_aux

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--nf", type=int, default=2515); ap.add_argument("--na", type=int, default=0)
ap.add_argument("nets", nargs="+")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
first = a.nets[0].split("=", 1)[1]
sd = torch.load(first, map_location="cpu"); NA = sd["pi.weight"].shape[0]; NF = sd["body.0.weight"].shape[1]
aux = cf_aux.CFAux(a.data.split(","), [], 0.0, NF, NA, dev)
for t in a.nets:
    tag, path = t.split("=", 1)
    net = load_net(path, NF, NA, dev)
    print(tag, {k: {m: round(x, 3) for m, x in v.items()} for k, v in aux.policy_report(net).items()}, flush=True)
