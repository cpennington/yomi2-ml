"""What a machine can do as a trainer: checks that the engine, encoder, network and update give the right numbers on it, then
times an exploiter's iteration (play, update, both side by side) and compares it with the desktop. Written for a
MacBook Pro (docs/mac.md; python/mac_package.py makes the folder that runs there), but it runs anywhere.

  python python/speedtest.py --net NET.pt [--target NET.pt] [--refs DIR] [--out speedtest.json]
         [--games 2048] [--workers 6,8,12] [--reps 3] [--sustain 180] [--quick]

1. machine: chip, cores, memory, macOS, power source.
2. checks: enginebench game hashes against the desktop's (--refs), encbench, the hub's network against PyTorch, and one
   update step on the graphics device against the same step on the CPU in fp32. A failed check is reported and
   makes the verdict NOT TRUSTED.
3. play: the exploiter recipe's games (the learner against a fixed target, both seats), per number of game workers.
4. update: 2 epochs of 4,096-row minibatches with a separate critic, the policy blind to the hidden columns, in fp32 and
   bf16. The belief head's extra loss is left out, so a real update takes a little longer.
5. both side by side, as a stage runs, for --sustain seconds: a laptop that heats up slows down, so the last third counts.

DESKTOP_ITER is the desktop's own figure for exploiter stages (500 iterations of 2,048 games, wall clock with evals).
"""
import argparse, copy, json, os, platform, statistics as st, subprocess, sys, tempfile, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for k_, v_ in dict(YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_NO_BACKOUT="1", YOMI_TURN_BUDGET="50", YOMI_HUB_LISTEN="off").items():
    os.environ.setdefault(k_, v_)
import numpy as np
import torch
import engine
import mac_share
from hub import Hub, densify
from nets import load_net
from ppo_update import autocast, gae, pick_device, ppo_update, set_precision, sync

DESKTOP_ITER = 2.1        # seconds: exabT/r09..r11-reader-exploiter, 2026-12, 16 workers, while the machine did its usual work
WORTH_IT = 1 / 3          # of the desktop's speed: below this a port of more than exploiter runs is not worth it
HIDE = 2521 if os.environ.get("YOMI_GEM_INPUTS") == "1" else 2515   # the first hidden-information column (--oracle-from)
LIMITS = {"logp": 5e-3, "grad": 2e-2}   # one update step vs the CPU in fp32: 99th percentile of the log-probability error, relative gradient error
LIMITS_BF16 = {"logp": 1.0, "grad": 0.5}   # bf16 rounds far more (0.42 and 0.21 on the desktop's NVIDIA GPU); this only catches a broken result

report = {"checks": {}}


def say(*x):
    print(*x, flush=True)


def check(name, ok, note):
    report["checks"][name] = {"ok": bool(ok), "note": note}
    say(f"  {'ok    ' if ok else 'FAILED'} {name}: {note}")


def cmd(*a, **kw):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=kw.pop("timeout", 20), **kw).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine(dev):
    m = {"system": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count(), "python": platform.python_version(),
         "torch": torch.__version__, "device": dev.type}
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "chip"), ("hw.memsize", "memory_bytes"), ("hw.perflevel0.physicalcpu", "fast_cores"),
                          ("hw.perflevel1.physicalcpu", "other_cores")):
            v = cmd("sysctl", "-n", key); m[name] = int(v) if v.isdigit() else v
        gpu = cmd("system_profiler", "SPDisplaysDataType")
        m["gpu_cores"] = next((x.split(":")[1].strip() for x in gpu.splitlines() if "Total Number of Cores" in x), "")
        m["power"] = (cmd("pmset", "-g", "batt").splitlines() or [""])[0]
        m["low_power_mode"] = next((x.split()[-1] for x in cmd("pmset", "-g").splitlines() if "lowpowermode" in x or "powermode" in x), "")
    elif dev.type == "cuda":
        m["gpu"] = torch.cuda.get_device_name()
    return m


def engine_checks(refs):
    exe = engine.exe_path(); d = tempfile.mkdtemp()
    sets = {"rand": "--games 300", "ai": "--games 40 --ai --seed 5001", "fastai": "--games 60 --ai --fastai --seed 7001"}
    for name, args in sets.items():
        ref = os.path.join(refs or "", name + ".txt"); out = os.path.join(d, name + ".txt")
        r = subprocess.run([exe, "enginebench", *args.split(), "--digestout", out], capture_output=True, text=True, timeout=300)
        if r.returncode or not os.path.exists(out):
            check("engine " + name, False, "did not run: " + (r.stderr or r.stdout)[-300:]); continue
        got = open(out).read().split("\n")[:-1]; speed = r.stdout.splitlines()[0]
        report.setdefault("engine_speed", {})[name] = speed
        if not refs:
            say(f"  engine {name}: {speed} (no --refs, so not compared)"); continue
        want = open(ref).read().split("\n")[:-1]
        same = sum(a == b for a, b in zip(got, want))
        check("engine " + name, got == want and want, f"{same} of {len(want)} games end in the desktop's states; {speed}")
    r = subprocess.run([exe, "encbench", "--games", "40"], capture_output=True, text=True, timeout=300)
    check("encoder", r.returncode == 0 and " 0 differ" in r.stdout, (r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1])


def network_check(hub, net):
    """The hub's network against nets.Net on random encoder-like rows."""
    import nets_check
    x = nets_check.rows(hub.F, 512)
    el, ev, ok, _ = nets_check.check(hub, copy.deepcopy(net).cpu(), x, tempfile.mkdtemp())
    check("network", ok, f"hub vs PyTorch: largest logit error {el:.1e}, value {ev:.1e}")


def specs_for(n_games, workers, seed):
    per = max(1, n_games // workers)
    return [("net", "net", per, seed + 10_000 * i) for i in range(workers)], [i % 2 for i in range(workers)]


class Bench:
    def __init__(self, a, dev):
        self.a, self.dev = a, dev
        self.hub = Hub(); self.F, self.A = self.hub.F, self.hub.A
        self.net = load_net(a.net, self.F, self.A, dev); self.target = a.target or a.net; self.seed = 7_000_000
        for p in self.net.parameters():
            p.requires_grad_(True)

    def play(self, workers, games=None):
        self.seed += 1_000_000
        specs, seat = specs_for(games or self.a.games, workers, self.seed)
        t = time.time()
        res, rows = self.hub.play(self.net, specs, seat, [self.target] * workers, k=64, record=True, seed=self.seed % 1000, feature_limit=HIDE, dense=False)
        return time.time() - t, res, rows

    def data(self, res, rows):
        win = {r["worker"] * 1_000_000 + r["game"]: r["winner"] for r in res}
        wv = np.array([win.get(k, -1) for k in rows["key"]])
        ret = np.where(wv == rows["actor"], 1.0, -1.0).astype(np.float32)
        adv, tgt = gae(rows["key"], rows["actor"], ret, rows["v"].float().cpu().numpy(), 0.95)
        t = lambda x: torch.from_numpy(x).to(self.dev)
        return {"fs": rows["fs"], "m": rows["m"], "a": rows["a"], "lp": rows["lp"], "g": t(tgt), "adv": t(adv), "n": len(ret)}

    def update(self, D, precision, fused=False):
        """One iteration's update from the same start; returns (seconds, statistics)."""
        dev = self.dev
        pol, crit, mag = copy.deepcopy(self.net).train(), copy.deepcopy(self.net).train(), copy.deepcopy(self.net).eval()
        opt, opt_c = (torch.optim.Adam(n.parameters(), 3e-4, fused=fused or None) for n in (pol, crit))
        ac = autocast(dev, precision); F_ = self.F
        sync(dev); t = time.time()
        with torch.no_grad(), ac(critic=True):   # the critic's values of every row first, as the trainer does
            torch.cat([crit(densify(D["fs"], torch.arange(b, min(b + 4096, D["n"]), device=dev), F_), D["m"][b:b + 4096])[1] for b in range(0, D["n"], 4096)])
        s = ppo_update(pol, opt, mag, D["n"], lambda i: (densify(D["fs"], i, F_), D["m"][i]), D["a"], D["lp"], D["g"], D["adv"],
                       clip=0.2, alpha=0.02, epochs=2, batch=4096, dev=dev, ac=ac, critic=crit, opt_c=opt_c, hide_from=HIDE)
        sync(dev)
        return time.time() - t, s

    def step_check(self, D, precision):
        """The policy's log-probabilities and gradient on 1,024 rows, on this device and on the CPU in fp32."""
        i = torch.arange(0, D["n"], max(1, D["n"] // 1024), device=self.dev)[:1024]
        x = densify(D["fs"], i, self.F); x[:, HIDE:] = 0
        batch = (x, D["m"][i], D["a"][i], D["adv"][i], D["g"][i])

        def grads(net, b, ac):
            x, m, a, adv, g = b
            with ac():
                lo, v = net(x, m); lp = torch.log_softmax(lo, -1).gather(1, a[:, None])[:, 0]
                loss = -(lp * adv).mean() + 0.5 * torch.nn.functional.mse_loss(v, g)
            net.zero_grad(); loss.backward()
            return lp.detach().float().cpu(), torch.cat([p.grad.float().cpu().flatten() for p in net.parameters() if p.grad is not None])
        tf32 = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = precision != "fp32"   # NVIDIA only: fp32 means fp32 here
        lp1, g1 = grads(copy.deepcopy(self.net), batch, autocast(self.dev, precision))
        lp0, g0 = grads(copy.deepcopy(self.net).cpu(), [t.cpu() for t in batch], autocast(torch.device("cpu"), "fp32"))
        torch.backends.cuda.matmul.allow_tf32 = tf32
        el, eg = float(np.quantile((lp1 - lp0).abs().numpy(), 0.99)), float((g1 - g0).norm() / g0.norm())
        lim = LIMITS if precision == "fp32" else LIMITS_BF16
        ok = np.isfinite(el) and np.isfinite(eg) and el < lim["logp"] and eg < lim["grad"]   # NaN compares false
        check(f"update {precision}", ok, f"vs the CPU: log-probability error {el:.1e}, gradient error {eg:.1e} (relative)")
        return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True); ap.add_argument("--target"); ap.add_argument("--refs"); ap.add_argument("--out", default="speedtest.json")
    ap.add_argument("--games", type=int, default=2048); ap.add_argument("--workers", help="comma list (default: from the core count)")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--sustain", type=float, default=180); ap.add_argument("--quick", action="store_true", help="256 games, 1 repeat, 10 s side by side: does it run, not how fast")
    a = ap.parse_args()
    if a.quick:
        a.games, a.reps, a.sustain = 256, 1, 10
    dev = pick_device(); cores = os.cpu_count() or 8
    counts = [int(w) for w in a.workers.split(",")] if a.workers else sorted({max(2, cores // 2), max(2, cores - 2), cores, cores + cores // 2})
    set_precision("bf16")
    report["machine"] = machine(dev); report["settings"] = vars(a)
    say("machine:", json.dumps(report["machine"]))
    say("checks"); engine_checks(a.refs)
    b = Bench(a, dev)
    try:
        network_check(b.hub, b.net)
        say(f"play: {a.games} games, learner against a fixed target")
        b.play(counts[0], 256)   # warm-up
        play = {}
        for w in counts:
            r = [b.play(w) for _ in range(a.reps)]
            play[w] = st.median(x[0] for x in r); n = st.median(len(x[2]["key"]) for x in r); p = b.hub.prof
            report.setdefault("play", {})[w] = {"seconds": play[w], "decisions": n, "decisions_per_s": n / play[w], **{k: p[k] for k in ("gpu", "cpu", "wait", "worker_cpu", "hub_cpu", "batches") if k in p}}
            say(f"  {w:2d} workers: {play[w]:.2f} s, {n:,.0f} recorded decisions ({n / play[w]:,.0f}/s); network {p.get('gpu', 0):.2f} s")
        best_w = min(play, key=play.get)
        D = b.data(r[-1][1], r[-1][2]); upd = {}
        say(f"update: {D['n']:,} decisions on {dev.type}")
        b.update(D, "fp32")   # warm-up
        for prec, fused in (("fp32", False), ("bf16", False), ("fp32", True), ("bf16", True)):
            name = prec + (" fused" if fused else "")
            try:
                if not fused and not b.step_check(D, prec):
                    continue   # a wrong result is not worth timing
                if fused and prec not in upd:
                    continue
                r2 = [b.update(D, prec, fused) for _ in range(a.reps)]
                if not all(np.isfinite(v) for v in r2[-1][1].values()):
                    check("update " + name, False, f"statistics not finite: {r2[-1][1]}"); continue
                upd[name] = st.median(x[0] for x in r2); say(f"  {name}: {upd[name]:.2f} s")
            except Exception as e:   # a precision this PyTorch cannot run on this device: say so and time the others
                check("update " + name, False, f"{type(e).__name__}: {str(e)[:200]}")
        report["update"] = upd
        if not upd:
            raise SystemExit("no precision gave a usable update")
        best_u = min(upd, key=upd.get); prec, fused = best_u.split()[0], "fused" in best_u
        say(f"side by side: {best_w} workers, {best_u}, {a.sustain:.0f} s")
        its = []; t0 = time.time()
        while time.time() - t0 < a.sustain or len(its) < 3:
            box = {}; t = time.time()
            th = threading.Thread(target=lambda: box.update(p=b.play(best_w)[0])); th.start(); u = b.update(D, prec, fused)[0]; th.join()
            its.append((time.time() - t, box["p"], u))
        k = max(1, len(its) // 3); early, late = st.median(x[0] for x in its[:k]), st.median(x[0] for x in its[-k:])
    finally:
        b.hub.close()
    # 5% for evals and bookkeeping between iterations, on the desktop part of the measured wall clock
    iteration = late * 1.05; share = DESKTOP_ITER / iteration * (a.games / 2048)
    bad = [c for c, v in report["checks"].items() if not v["ok"] and not c.startswith("update bf16") and "fused" not in c]
    report["result"] = {"workers": best_w, "update": best_u, "iteration_first": early, "iteration_last": late, "play": st.median(x[1] for x in its[-k:]), "update_s": st.median(x[2] for x in its[-k:]),
                        "share_of_desktop": share, "failed_checks": bad, "iterations": its}
    say(f"  iteration {early:.2f} s at first, {late:.2f} s at the end (play {report['result']['play']:.2f} s, update {report['result']['update_s']:.2f} s)")
    say("result: " + ("NOT TRUSTED, failed checks: " + ", ".join(bad) + "; " if bad else "") + ("a quick run, so the speed means nothing" if a.quick else
        f"about {share:.0%} of the desktop's speed on exploiter runs; 500 iterations in about {500 * iteration / 60 * 2048 / a.games:.0f} min (desktop {500 * DESKTOP_ITER / 60:.0f} min). "
        + ("Worth porting more than exploiters." if share >= WORTH_IT else "Below a third: exploiter runs only, if that.")))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    say(f"written: {a.out}")
    mac_share.send(os.path.dirname(os.path.abspath(a.out)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
