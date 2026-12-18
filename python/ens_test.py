"""Per-decision ensembling test (2026-12-17, Cale; mixing test 2, docs/research-log.md): the members' logits are averaged at every decision (hub "ens:" nets; needs a hub built with it, YOMI_EXE).

  python python/ens_test.py --members D=a.pt E=b.pt F=c.pt --opps J=d.pt K=e.pt Hard=builtin --games 256 --out data/full/enstest.json

Win rate (both seats, --games per seat) of the ensemble and of each member against Hard AI, against every other net in --opps and against each member (a member against itself: skipped).
The ensemble against a member is the direct test (above 0.5 = the ensemble is stronger than that net); the rest show whether it improves on the best member against a field.
Env as the panel's: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50."""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import Hub
from hub_eval import plan
from nets import load_net

ap = argparse.ArgumentParser(); ap.add_argument("--members", nargs="+", required=True); ap.add_argument("--opps", nargs="*", default=[]); ap.add_argument("--games", type=int, default=256)
ap.add_argument("--out", required=True); a = ap.parse_args()
M = dict(x.split("=", 1) for x in a.members); O = dict(x.split("=", 1) for x in a.opps); O["Hard"] = "builtin"; names = list(M)
hub = Hub(workdir=tempfile.mkdtemp(prefix="enstest-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nets = {k: load_net(p, hub.F, hub.A, dev) for k, p in M.items()}


def rate(who, o, seed0):
    matches = [(o, seat, a.games, seed0 + 10_000 * seat) for seat in (0, 1)]
    specs, lseat, opp, wjob = plan(matches, 16, 4.0, is_net=lambda x: x.endswith(".pt") or x.startswith("ens:"))
    if who == "ENS":
        res, _ = hub.play(nets[names[0]], specs, lseat, opp, k=64, record=False, seed=seed0, learner_ens=list(M.values()))
    else:
        res, _ = hub.play(nets[who], specs, lseat, opp, k=64, record=False, seed=seed0)
    return float(np.mean([r["winner"] == matches[wjob[r["worker"]]][1] for r in res]))


out = {}; t0 = time.time(); opps = {**{k: v for k, v in O.items()}, **{"m:" + k: v for k, v in M.items()}}
for who in ["ENS"] + names:
    row = {}
    for oi, (k, p) in enumerate(opps.items()):
        if k == "m:" + who or p == (M.get(who) or ""):
            continue
        if who == "ENS" and False:
            continue
        row[k] = rate(who, p, 61_000_000 + 997 * oi)   # the same deals for every net against the same opponent
    out[who] = row
    print(who, {k: round(v, 3) for k, v in row.items()}, f"[{time.time() - t0:.0f}s]", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
keys = list(out["ENS"]); print("win rate against:", " ".join(f"{k:>8s}" for k in keys))
for who in out: print(f"{who:>8s}", " ".join(f"{out[who].get(k, float('nan')):8.3f}" for k in keys))
b = max(names, key=lambda n: np.mean([v for k, v in out[n].items() if not k.startswith("m:")]))
print("mean against the outside opponents (not members): ENS %.3f, best member %s %.3f" % (np.mean([v for k, v in out["ENS"].items() if not k.startswith("m:")]), b, np.mean([v for k, v in out[b].items() if not k.startswith("m:")])))
