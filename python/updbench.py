"""The PPO update on one real iteration's rows, timed alone and while the hub plays (as in a live stage, where play and the
update run side by side). Run it on a quiet machine (python python/trainctl.py pause --wait --for 25).

    python python/updbench.py [--net data/full/league/r18-m1-main/best.pt] [--reps 4] [--modes alone,hub] [--profile]

Rows: one hub call of 2,048 self-play games recorded with the net (about 200k decisions, like a league main stage).
The update: full_stream's settings for league mains (2 epochs, minibatch 4,096, bf16 autocast, magnet KL 0.1, a separate
critic stepped first, policy blind to the hidden columns from 2515). The belief head's aux loss is left out.
"""
import argparse, copy, os, statistics as st, sys, threading, time, faulthandler
if os.environ.get("BENCH_WATCHDOG"): faulthandler.dump_traceback_later(int(os.environ["BENCH_WATCHDOG"]), exit=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for k, v in dict(YOMI_HUB_TF32="1", YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_NO_BACKOUT="1", YOMI_TURN_BUDGET="50", YOMI_HUB_LISTEN="off").items():
    os.environ.setdefault(k, v)
import torch
from hub import Hub, densify
from nets import load_net
from ppo_update import ppo_update, set_precision, autocast

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="data/full/league/r18-m1-main/best.pt")
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--modes", default="alone,hub")
ap.add_argument("--profile", action="store_true", help="torch.profiler table of one update (alone)")
a = ap.parse_args()

dev = torch.device(os.environ.get("BENCH_DEV", "cuda"))   # cpu: only to try the hub side without the GPU
hub = Hub(exe=os.environ.get("BENCH_EXE") or None, inproc=True)
NF, NA = hub.F, hub.A
net = load_net(a.net, NF, NA, dev)
for p in net.parameters():
    p.requires_grad_(True)
GAMES = int(os.environ.get("BENCH_GAMES", "2048"))   # fewer only to try the bench quickly
NW = int(os.environ.get("BENCH_WORKERS", "16")); specs = [("net", "net", GAMES // NW, 7_000_000 + 1000 * i) for i in range(NW)]
lseats, opps = [-1] * len(specs), [None] * len(specs)
# BENCH_OPPS (2026-12-27): checkpoints separated by commas, one spec each against the net (seat alternating), beside as
# many self-play specs, 2,048 games in all, so a batch holds as many nets as a main stage's do
if os.environ.get("BENCH_OPPS"):
    ol = os.environ["BENCH_OPPS"].split(","); ns = 2 * len(ol); g = max(1, GAMES // ns)
    specs = [("net", "net", g, 7_000_000 + 1000 * i) for i in range(ns)]
    lseats = [-1] * len(ol) + [i % 2 for i in range(len(ol))]; opps = [None] * len(ol) + ol
if os.environ.get("BENCH_SAME"):   # one fixed call on one worker: games, decisions and a hash, the same in every arm if they play alike
    import hashlib
    r0, w0 = hub.play(net, [("net", "net", 64, 4242)], [0], [opps[-1]], k=32, record=True, seed=7, chunk=0, dense=False)
    h = hashlib.sha1(repr(sorted(map(repr, r0))).encode())
    for k_ in ("a", "lp", "actor"):
        v_ = w0[k_]; h.update((v_.cpu().contiguous().numpy() if hasattr(v_, "cpu") else v_).tobytes())
    print(f"same-games: {len(r0)} games, {len(w0['a'])} decisions, hash {h.hexdigest()[:12]}", flush=True)
res, rows = hub.play(net, specs, lseats, opps, k=64, record=True, seed=1, dense=False)
n = len(rows["a"]); print(f"{n:,} rows recorded", flush=True)
winner = {r["worker"] * 1_000_000 + r["game"]: r["winner"] for r in res}
import numpy as np
wv = np.array([winner.get(k, -1) for k in rows["key"]])
G = torch.from_numpy(np.where(wv == rows["actor"], 1.0, -1.0).astype(np.float32)).to(dev)
FS, M, A, LPo = rows["fs"], rows["m"], rows["a"], rows["lp"]
set_precision("bf16"); ac = autocast(dev, "bf16")


FUSED = os.environ.get("BENCH_FUSED") == "1"   # Adam(fused=True): one kernel per step instead of a foreach chain


def one():
    pol = copy.deepcopy(net).train(); crit = copy.deepcopy(net).train(); mag = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(pol.parameters(), 3e-5, fused=FUSED or None); opt_c = torch.optim.Adam(crit.parameters(), 3e-5, fused=FUSED or None)
    torch.cuda.synchronize(); t = time.time()
    ppo_update(pol, opt, mag, n, (lambda i: (densify(FS, i, NF).to(torch.bfloat16), M[i])) if os.environ.get("BENCH_BF16X") == "1" else (lambda i: (densify(FS, i, NF), M[i])), A, LPo, G, None, clip=0.2, alpha=0.1, epochs=2, batch=4096,
               dev=dev, ac=ac, critic=crit, opt_c=opt_c, hide_from=2515)
    torch.cuda.synchronize()
    return time.time() - t


one()   # warm-up
stop = threading.Event()


def play_loop(count):
    while not stop.is_set():
        t = time.time(); hub.play(net, specs, lseats, opps, k=64, record=True, seed=2, dense=False)
        count[0] += 1; count.append((time.time() - t, hub.prof["decisions"]))


def priority(cls):   # this process only; the hub and its workers were started before, so they keep theirs
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), cls)


def lockstep(reps):
    """As full_stream runs: the next iteration's play beside this iteration's update, then wait for both. Iteration seconds."""
    out = []
    for _ in range(reps):
        box = {}
        t = time.time()
        def go():
            hub.play(net, specs, lseats, opps, k=64, record=True, seed=3, dense=False); box["t"] = time.time() - t
        th = threading.Thread(target=go)
        th.start(); u = one(); th.join()
        out.append((time.time() - t, u, box["t"])); profs.append(dict(hub.prof))
    keys = ("batches", "gpu", "cpu", "wait", "gpu_run_ms", "gpu_wall_ms", "worker_cpu", "hub_cpu")
    print("  hub prof (median):", {k: round(st.median(p_[k] for p_ in profs), 3) for k in keys if all(k in p_ for p_ in profs)}, flush=True)
    return out


profs = []


def play_alone(reps):
    ts = []
    for _ in range(reps):
        t = time.time(); hub.play(net, specs, lseats, opps, k=64, record=True, seed=3, dense=False); ts.append(time.time() - t)
    print(f"play alone: median {st.median(ts):.3f} s; prof", {k: round(v, 3) for k, v in hub.prof.items() if k in ("batches", "gpu", "cpu", "wait", "gpu_run_ms", "gpu_wall_ms", "worker_cpu", "hub_cpu")}, flush=True)


def gpu_priority(pid, cls):
    """Windows GPU scheduling priority class of a process (D3DKMT: 1 below normal, 2 normal, 3 above normal, 4 high)."""
    import ctypes
    k32 = ctypes.windll.kernel32; h = k32.OpenProcess(0x0200 | 0x0400, False, pid)   # SET_INFORMATION | QUERY_INFORMATION
    r = ctypes.windll.gdi32.D3DKMTSetProcessSchedulingPriorityClass(ctypes.c_void_p(h), cls); k32.CloseHandle(h)
    if r != 0:
        print(f"D3DKMTSetProcessSchedulingPriorityClass(pid {pid}, {cls}) = {r & 0xffffffff:#x}", flush=True)


for mode in a.modes.split(","):
    th = None; count = [0]
    gpu_priority(hub.p.pid, 2); gpu_priority(os.getpid(), 2)
    for part in mode.split("+")[1:]:   # lockstep+hubhi, lockstep+updlo, ...
        {"hubhi": lambda: gpu_priority(hub.p.pid, 4), "hubab": lambda: gpu_priority(hub.p.pid, 3),
         "hubnorm": lambda: gpu_priority(hub.p.pid, 2), "updlo": lambda: gpu_priority(os.getpid(), 1)}[part]()
    if mode == "play":
        play_alone(a.reps); continue
    profs.clear()
    if mode.startswith("lockstep"):
        r = lockstep(a.reps)
        print(f"{mode}: iteration median {st.median(x[0] for x in r):.3f} s, update {st.median(x[1] for x in r):.3f} s, play {st.median(x[2] for x in r):.3f} s  ({', '.join(f'{x[0]:.3f}' for x in r)})", flush=True)
        continue
    priority(0x8000 if mode == "hub-high" else 0x20)   # ABOVE_NORMAL for hub-high, else NORMAL
    if mode == "hub8":
        specs_save = specs[:]; specs[:] = [("net", "net", 256, 7_000_000 + 1000 * i) for i in range(8)]
    if mode.startswith("hub"):
        stop.clear(); th = threading.Thread(target=play_loop, args=(count,), daemon=True); th.start(); time.sleep(3)
    ts = [one() for _ in range(a.reps)]
    if th:
        stop.set(); th.join()
    if mode == "hub8":
        specs[:] = specs_save
    print(f"update {mode}: median {st.median(ts):.3f} s  ({', '.join(f'{x:.3f}' for x in ts)})" + (f"; {count[0]} play calls meanwhile, {sum(d for _, d in count[1:]) / sum(t for t, _ in count[1:]):,.0f} decisions/s" if th and count[0] else ""), flush=True)

if a.profile:
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        wall = one()
    ka = p.key_averages()
    print(f"profiled update {wall:.3f} s; GPU kernel time {sum(e.self_device_time_total for e in ka) / 1e6:.3f} s")
    print(ka.table(sort_by="self_device_time_total", row_limit=15, max_name_column_width=50))
    print(ka.table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=50))
hub.close()
