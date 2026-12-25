"""Runs the exploiter jobs in jobs/ one after another, on a Mac used by hand (docs/mac.md). Nothing connects to it.
A finished job is one file, results/<name>.zip, which also goes to the desktop's shared folder if that is connected (python/mac_share.py);
python/mac_import.py reads it on the desktop.

  bash run.sh train [--hours 8] [--workers N] [--on-battery] [--untested] [--profile]

It stops by itself after --hours, right after a checkpoint, and carries on from there the next time. Ctrl-C stops at once and loses at most the
iterations since the last checkpoint (every 10). While the Mac runs on battery or macOS reports a thermal warning, training waits (data/full/PAUSE).
Workers and precision come from the newest full speed test in the folder, which must have passed its checks.
"""
import argparse, glob, json, os, re, signal, subprocess, sys, time, zipfile

import mac_profile, mac_share

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAUSE = os.path.join(ROOT, "data", "full", "PAUSE")
KEEP = ("metrics.jsonl", "best.pt", "last.pt", "best.belief.bin", "last.belief.bin")   # what goes back


def tested(root=ROOT):
    """(speed test file, its report) of the newest full test whose checks passed, or (None, None)."""
    for f in sorted(glob.glob(os.path.join(root, "speedtest-*.json")), reverse=True):
        r = json.load(open(f, encoding="utf-8"))
        if r.get("result") and not r["settings"].get("quick"):
            return (f, r) if not r["result"]["failed_checks"] else (None, None)
    return None, None


def choose(report):
    """Workers and precision from a speed test: the trainer has no fused switch, so the best unfused time."""
    upd = {k: v for k, v in report["update"].items() if "fused" not in k}
    return report["result"]["workers"], min(upd, key=upd.get)


def tuned(root=ROOT):
    """{"threads", "workers"} of the newest tuning (python/mac_tune.py), or {}."""
    fs = sorted(glob.glob(os.path.join(root, "tune-*.json")))
    return json.load(open(fs[-1], encoding="utf-8"))["best"] if fs else {}


def waiting(root=ROOT):
    """The jobs without a result, in the order they were packed (python/mac_package.py --job)."""
    jobs = [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(root, "jobs", "*.json"))]
    return sorted((j for j in jobs if not os.path.exists(os.path.join(root, "results", j["name"] + ".zip"))), key=lambda j: (j.get("order", 0), j["name"]))


def pmset(*a):
    try:
        return subprocess.run(["pmset", "-g", *a], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def why_wait(batt, therm, on_battery=False):
    """Why training should wait, from `pmset -g batt` and `pmset -g therm`, or None. Pure."""
    if not on_battery and "'Battery Power'" in batt:
        return "on battery"
    m = re.search(r"warning level\s*[=:]?\s*(\d+)", therm, re.I)
    if m and int(m.group(1)) > 0:
        return "macOS reports a thermal warning"
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    if m and int(m.group(1)) < 100:
        return f"macOS holds the CPU at {m.group(1)}% because of heat"
    return None


def set_pause(why):
    if why and not os.path.exists(PAUSE):
        with open(PAUSE, "w") as f:
            f.write(why + "\n")
        print(f"{time.strftime('%H:%M')} waiting: {why}", flush=True)
    elif not why and os.path.exists(PAUSE):
        os.remove(PAUSE); print(f"{time.strftime('%H:%M')} going on", flush=True)


def tidy(out):
    """Every eval leaves a net-<iteration>.pt that nothing here reads: only the newest stays."""
    for ext in ("pt", "belief.bin"):
        for f in sorted(glob.glob(os.path.join(out, f"net-*.{ext}")))[:-1]:
            os.remove(f)


def pack(job, out, log, test, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with zipfile.ZipFile(dest + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("job.json", json.dumps(job, indent=1))
        for f in KEEP:
            if os.path.exists(os.path.join(out, f)):
                z.write(os.path.join(out, f), f)
        z.write(log, "train.log")
        if test:
            z.write(test, "speedtest.json")
    os.replace(dest + ".tmp", dest)


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()


def run_job(job, workers, precision, end, a, test):
    """True: finished and packed. False: the time is up."""
    out = os.path.join(ROOT, *job["out"].split("/")); os.makedirs(out, exist_ok=True); log = os.path.join(out, "train.log"); state = os.path.join(out, "state.pt")
    done = os.path.join(out, "last.pt")
    if not os.path.exists(done):
        cmd = [sys.executable, os.path.join(ROOT, "python", "full_stream.py"), *job["args"], "--out", job["out"], "--workers", str(workers), "--precision", precision, "--resume"]
        print(f"{time.strftime('%H:%M')} {job['name']}: {workers} workers, {precision}{', continuing' if os.path.exists(state) else ''}; progress in {log}", flush=True)
        with open(log, "a", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, YOMI_DB_WRITE="0", YOMI_HUB_LISTEN="off", **job["env"]))
            prof = mac_profile.Profile(ROOT, out, a.profile_minutes, done=lambda: mac_share.send(ROOT)) if a.profile else None; a.profile = False   # once per run
            try:
                late = None; shown = 0   # late: when the time ran out; then the next checkpoint ends the run
                while p.poll() is None:
                    time.sleep(a.poll); set_pause(why_wait(pmset("batt"), pmset("therm"), a.on_battery)); tidy(out)
                    now = time.time()
                    if now - shown > 300:
                        shown = now; last = [x for x in open(log, encoding="utf-8", errors="replace").read().splitlines() if x.startswith("iter ")]
                        print(f"{time.strftime('%H:%M')} {last[-1][:150] if last else 'starting'}", flush=True)
                    if now > end and late is None:
                        late = now
                    if late and (os.path.exists(PAUSE) or now - late > 900 or (os.path.exists(state) and os.path.getmtime(state) > late)):
                        stop(p); print(f"time is up; {job['name']} goes on from its last checkpoint next time", flush=True); return False
            finally:
                stop(p); set_pause(None)
                if prof:
                    prof.close()
        if p.returncode:
            end_ = open(log, encoding="utf-8", errors="replace").read().splitlines()[-200:]
            with open(os.path.join(ROOT, time.strftime("error-%Y%m%d-%H%M%S.txt")), "w", encoding="utf-8") as f:
                f.write(f"{job['name']}: exit code {p.returncode}\n" + "\n".join(end_) + "\n")
            mac_share.send(ROOT)
            raise SystemExit(f"{job['name']} failed; the end of {log}:\n" + "\n".join(end_[-15:]))
    tidy(out)
    dest = os.path.join(ROOT, "results", job["name"] + ".zip"); pack(job, out, log, test, dest)
    print(f"finished: {dest} is the result", flush=True)
    mac_share.send(ROOT)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=8); ap.add_argument("--workers", type=int, help="fewer game workers leave the Mac cooler and more usable")
    ap.add_argument("--precision", choices=["fp32", "bf16"]); ap.add_argument("--on-battery", action="store_true", help="do not wait while on battery")
    ap.add_argument("--profile", action="store_true", help="record what is busy for the first 15 minutes (python/mac_profile.py)"); ap.add_argument("--profile-minutes", type=float, default=15, help=argparse.SUPPRESS)
    ap.add_argument("--untested", action="store_true", help="run without a passed speed test (then give --workers)"); ap.add_argument("--poll", type=float, default=30, help=argparse.SUPPRESS)
    a = ap.parse_args(); end = time.time() + a.hours * 3600
    test, rep = tested()
    if rep is None and not (a.untested and a.workers):
        raise SystemExit("no full speed test with passed checks in this folder: run  bash run.sh  first")
    w, prec = choose(rep) if rep else (a.workers, "fp32")
    tune = tuned(); w = tune.get("workers", w)
    if tune:
        os.environ.setdefault("YOMI_HUB_CPU_THREADS", str(tune["threads"])); print(f"tuned: {w} workers, {os.environ['YOMI_HUB_CPU_THREADS']} hub threads", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    set_pause(None)   # left by a run that was cut off
    mac_share.send(ROOT)   # what an earlier run could not copy
    todo = waiting()
    if todo:
        print(f"{len(todo)} jobs to do: " + ", ".join(j["name"] for j in todo), flush=True)
    if not todo:
        print("nothing to do: every job in jobs/ has its file in results/")
    try:
        for j in todo:
            if time.time() >= end or not run_job(j, a.workers or w, a.precision or prec, end, a, test):
                break
    except KeyboardInterrupt:
        print("stopped; the same command goes on from the last checkpoint")


if __name__ == "__main__":
    main()
