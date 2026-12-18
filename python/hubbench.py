"""Hub play benchmark for a pause window: each config starts its own hub (env differs), 1 warm-up + N timed calls, medians."""
import sys, os, json, time, statistics as st
sys.path.insert(0, "python")
for k, v in dict(YOMI_HUB_TF32="1", YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_NO_BACKOUT="1", YOMI_TURN_BUDGET="50", YOMI_HUB_LISTEN="off").items():
    os.environ[k] = v
import torch
from hub import Hub
from nets import load_net
exe = os.environ.get("BENCH_EXE") or open("data/engine/current.txt").read().strip()
L = "data/full/league"
learner = f"{L}/r18-m1-main/best.pt"
opps = [f"{L}/r17-m2-main/best.pt", f"{L}/r16-m3-main/best.pt", "data/full/zero/r12-reader-main/best.pt", "data/full/seedE/r11-reader-main/best.pt"]
N = int(os.environ.get("BENCH_CALLS", "4"))
K = ("total", "loop", "wait", "gpu", "cpu", "build", "up", "netq", "post", "batches", "decisions", "worker_cpu", "hub_cpu", "gpu_in_ms", "gpu_run_ms", "gpu_wall_ms")

def run(name, env=None, k=64, mixed=True):
    old = {e: os.environ.get(e) for e in (env or {})}
    os.environ.update(env or {})
    h = Hub(exe=exe)
    for e, v in old.items():
        if v is None: os.environ.pop(e, None)
        else: os.environ[e] = v
    net = load_net(learner, h.F, h.A, "cuda")
    if mixed:   # half the workers self-play, half play league opponents (several nets per batch, as in league stages)
        specs = [("net", "net", 128, 7_000_000 + 1000 * i) for i in range(16)]
        lseat = [-1] * 8 + [i % 2 for i in range(8)]
        opp = [None] * 8 + [opps[i % 4] for i in range(8)]
    else:
        specs = [("net", "net", 128, 7_000_000 + 1000 * i) for i in range(16)]; lseat = [-1] * 16; opp = [None] * 16
    ps = []
    for it in range(N + 1):
        t = time.time(); h.play(net, specs, lseat, opp, k=k, record=True, seed=it + 1); dt = time.time() - t
        if it: ps.append(dict(h.prof, wall=dt))
    h.close()
    med = {x: st.median(p[x] for p in ps) for x in K + ("wall",) if x in ps[0]}
    med["dec_per_s"] = med["decisions"] / med["wall"]; med["rows_per_batch"] = med["decisions"] / med["batches"]
    print(json.dumps({"config": name, **{x: round(v, 4) for x, v in med.items()}}), flush=True)

cfgs = sys.argv[1:] or ["base", "nographs", "selfonly", "k256", "pipe"]
for c in cfgs:
    if c == "base": run("base")
    elif c == "nographs": run("nographs", {"YOMI_HUB_GRAPHS": "0"})
    elif c == "selfonly": run("selfonly", mixed=False)
    elif c == "k256": run("k256", k=256)
    elif c == "pipe": run("pipe", {"YOMI_HUB_PIPE": "1"})
