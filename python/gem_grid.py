"""Gem-by-gem results for every character pair, from a net playing itself on both seats (2026-12-18, Cale: a dashboard chart of the best gem for each matchup).

  python python/gem_grid.py --net data/full/seedE/r23-reader-main/best.pt --name E-r23 --games 64 [--gems 6] [--chars 22]

Plays every ordered cell (character A with gem a in seat 0, character B with gem b in seat 1; the engine options --c0 --g0 --c1 --g1 fix them) --games times, the same net on both seats,
and stores the counts in the database (blob "gemgrid/<name>": cells "A|a|B|b" -> [games, seat-0 wins, seat-1 wins, draws]), one block of characters at a time, so a stopped run
resumes. Both orders of a pairing are played, so the value of A-a against B-b averages the two seats. The dashboard's chart (/api/gemgrid) solves each character pair's gem-by-gem table.
Env as the panel's: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 (and YOMI_GEM_INPUTS=1 for a net with the gem inputs)."""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import Hub
from hub_eval import plan
from nets import load_net
from yomi.db import put_blob, get_blob

ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--name", required=True); ap.add_argument("--games", type=int, default=64)
ap.add_argument("--gems", type=int, default=6); ap.add_argument("--chars", type=int, default=22); ap.add_argument("--blocks", type=int, default=0, help="stop after this many new blocks (a test)")
a = ap.parse_args()
voc = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "full", "vocab.json")))
CH = voc["characters"][:a.chars]; GM = (voc["gems"] + ["Orange", "Diamond"])[:a.gems]
key = f"gemgrid/{a.name}"
blob = get_blob(key) or {"net": a.net, "games": a.games, "chars": CH, "gems": GM, "done": [], "cells": {}}
assert blob["chars"] == CH and blob["gems"] == GM and blob["games"] == a.games, "a different grid under this name"
hub = Hub(workdir=tempfile.mkdtemp(prefix="gemgrid-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = load_net(a.net, hub.F, hub.A, dev); t0 = time.time(); new = 0
for ci, ca in enumerate(CH):
    if ca in blob["done"]:
        continue
    if a.blocks and new >= a.blocks:
        break
    matches = [(a.net, 0, a.games, 81_000_000 + 7919 * (ci * 1000 + k), f"--c0 {ci} --g0 {ga} --c1 {cj} --g1 {gb}")
               for ga in range(len(GM)) for cj in range(len(CH)) for gb in range(len(GM)) for k in [ga * 1000 + cj * 10 + gb]]
    specs, lseat, opp, wjob = plan(matches, 16, 4.0, is_net=lambda x: True)
    res, _ = hub.play(net, specs, lseat, opp, k=64, record=False, seed=ci + 1, chunk=64)
    for r in res:
        k = f"{CH[r['c0']]}|{GM[r['g0']]}|{CH[r['c1']]}|{GM[r['g1']]}"
        c = blob["cells"].setdefault(k, [0, 0, 0, 0]); c[0] += 1
        if r["winner"] in (0, 1): c[1 + r["winner"]] += 1
        else: c[3] += 1
    blob["done"].append(ca); new += 1; put_blob(key, blob)
    print(f"{ca}: {len(res)} games, {len(blob['done'])}/{len(CH)} blocks [{time.time() - t0:.0f}s]", flush=True)
print("done" if len(blob["done"]) == len(CH) else "partial", flush=True)
