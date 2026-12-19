"""The no-transformer reference learner for the in-context test (milestone 3): after each game it picks the most likely opponent
from the opponent's action counts so far (naive Bayes on each opponent's action usage), and plays that opponent's exact best
response in the next games (the equilibrium in game 1). If this does not beat the floor, the visible summary statistics do not
identify the flaws, and no sequence model could be expected to; if it captures much of the gap, the test is learnable."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mini_incontext as mi

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=6); ap.add_argument("--sets", type=int, default=256); ap.add_argument("--floor", type=float, default=1.0, help="posterior confidence below which the learner plays the equilibrium (1 = always commit to the MAP type)"); ap.add_argument("--out", default="data/mini/incontext/bayes-map.json"); ap.add_argument("--decay", type=float, default=1.0, help="per-game forgetting of the opponent evidence (1 = none; 0.5 = a window of about two games)"); ap.add_argument("--switch", type=int, default=0, help="also score mid-game opponent switches")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = mi.Env("data/mini/v1/dataset", "data/mini/opponents-v1.json", dev)
env.build_teacher(); env.build_usage(); env.map_floor = a.floor; env.decay = a.decay
rng = np.random.default_rng(0)
K = len(env.names); ids = np.repeat(np.arange(K), a.sets)
pays = []
for s in range(0, len(ids), 2048):
    _, _, pay = env.sample(None, ids[s:s + 2048], a.games, "map", rng); pays.append(pay)
pay = np.concatenate(pays).reshape(K, a.sets, a.games).mean(1)
gap = env.ceil - env.floor
out = {}
for name, sel in (("train", ~env.held), ("held", env.held), ("all", np.ones(K, bool))):
    out[name] = [float((pay[sel, g] - env.floor[sel]).sum() / gap[sel].sum()) for g in range(a.games)]
    print(name, "captured share by game", " ".join(f"{x:+.2f}" for x in out[name]), flush=True)
json.dump(out, open(a.out, "w"))
if a.switch:
    p_tr, p_he = mi.switch_pairs(env, np.random.default_rng(99))
    out["switch_train"] = mi.evaluate_switch(None, env, a.games, p_tr, 32, rng, mode="map")
    out["switch_held"] = mi.evaluate_switch(None, env, a.games, p_he, 32, rng, mode="map")
    for k in ("switch_train", "switch_held"):
        print(k, "captured share by game", " ".join(f"{x:+.2f}" for x in out[k]), flush=True)
    json.dump(out, open(a.out, "w"))
