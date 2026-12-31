"""Runs the queued exploiter jobs one after another, on a Mac used by hand (docs/mac.md). Nothing connects to it.
The queue is in the desktop's shared folder (python/mac_queue.py there); jobs/ here is this Mac's copy, so it can go on without the connection.
A finished job is one file, results/<name>.zip, which also goes to the desktop's shared folder if that is connected (python/mac_share.py);
python/mac_import.py reads it on the desktop.

  bash run.sh watch [--hours N]      stays on: takes jobs as they appear in the queue, and new versions of the package between jobs; Ctrl-C ends it
  bash run.sh train [--hours 8] [--workers N] [--on-battery] [--untested] [--profile]

Only a running job keeps the Mac awake. It stops by itself after --hours (watch: never, unless given), right after a checkpoint, and carries on from there the next time. Ctrl-C stops at once and loses at most the
iterations since the last checkpoint (every 10). While the Mac runs on battery or macOS reports a thermal warning, training waits (data/full/PAUSE).
Workers and precision come from the newest full speed test in the folder, which must have passed its checks.
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, sys, threading, time, zipfile

import mac_engine, mac_profile, mac_share, mac_update

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAUSE = os.path.join(ROOT, "data", "full", "PAUSE")
LOOK = "result.json"   # what an analysis (kind "look", python/looks.py on the desktop) leaves instead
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
    """The jobs without a result, in the queue's order."""
    jobs = [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(root, "jobs", "*.json"))]
    return sorted((j for j in jobs if not os.path.exists(os.path.join(root, "results", j["name"] + ".zip"))), key=lambda j: (j.get("order", 0), j["name"]))


class JobFailed(SystemExit):
    pass


def sound(job):
    """Does a queue file ask only for what a job may: a run into its own folder, with nets from data/full? Pure."""
    ok = lambda p: re.fullmatch(r"data/full/[\w./-]+\.pt", p) and ".." not in p
    return bool(job.get("kind") in (None, "look", "trial") and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", job["name"]) and job["out"] == "data/full/exp/" + job["name"] and all(ok(p) and re.fullmatch(r"[0-9a-f]{64}", h) for p, h in job["nets"].items())
                and all(isinstance(x, str) for x in job["args"]) and all(k.startswith("YOMI_") for k in job["env"]))


def fetch(job, root, share):
    """True: every net of the job is here with the right hash, copied from the queue where needed."""
    for p, h in job["nets"].items():
        at = os.path.join(root, *p.split("/"))
        if os.path.exists(at) and mac_update.sha(at) == h:
            continue
        src = share and os.path.join(share, "queue", "nets", h + ".pt")
        if not src or not os.path.exists(src):
            return False
        try:
            os.makedirs(os.path.dirname(at), exist_ok=True); shutil.copyfile(src, at + ".new")
            if mac_update.sha(at + ".new") != h:
                return False
            os.replace(at + ".new", at)
        except OSError:   # the connection went away
            return False
    return True


def sync(root, share):
    """jobs/ becomes the queue: new jobs are copied with the nets this Mac lacks, and jobs taken out of the queue go from jobs/ (never a run or a result).
    Without the shared folder jobs/ stays as it is."""
    q = share and os.path.join(share, "queue"); mine = os.path.join(root, "jobs")
    try:
        names = [f for f in os.listdir(q) if f.endswith(".json")] if q else None
        if names is None:
            return
        got = {}
        for f in names:
            with open(os.path.join(q, f), encoding="utf-8") as g:
                j = json.load(g)
            if f != j["name"] + ".json" or not sound(j):
                print(f"ignored an odd job file: {f}", flush=True); continue
            got[f] = j
        os.makedirs(mine, exist_ok=True)
        for f, j in got.items():
            for p in j["nets"]:   # what is missing now; run_job's own check comes right before the run
                if not os.path.exists(os.path.join(root, *p.split("/"))):
                    fetch(j, root, share); break
            at = os.path.join(mine, f); new = not os.path.exists(at)
            with open(at + ".new", "w", encoding="utf-8") as g:
                json.dump(j, g, indent=1)
            os.replace(at + ".new", at)
            if new:
                print(f"{time.strftime('%H:%M')} new job: {j['name']}", flush=True)
        for f in os.listdir(mine):
            if f.endswith(".json") and f not in names:
                os.remove(os.path.join(mine, f)); print(f"{time.strftime('%H:%M')} no longer queued: {f[:-5]}", flush=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"could not read the queue ({e}); going on with the jobs here", flush=True)


_say = {"t": None}


def say(text):
    """mac-status.json in the shared folder, for `mac_queue.py list`; connects the folder again where it went away during a run, and sends what waited for it.
    On a thread: a lost connection can hang, and must not hold up the run."""
    def put():
        to = mac_share.connect(ROOT)
        try:
            if to:
                mac_share.send(ROOT, to)
                f = os.path.join(to, "mac-status.json")
                with open(f + ".part", "w", encoding="utf-8") as g:
                    json.dump({"text": text}, g)
                os.replace(f + ".part", f)
        except OSError:
            pass
    if _say["t"] is None or not _say["t"].is_alive():
        _say["t"] = threading.Thread(target=put, daemon=True); _say["t"].start()


_awake = {"p": None}


def awake(on):
    """Keeps the Mac from going to sleep by itself, only while a job really runs: not while it waits for a job, for power or for the Mac to cool."""
    p = _awake["p"]
    if on and p is None and sys.platform == "darwin":
        _awake["p"] = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    elif not on and p is not None:
        p.terminate(); p.wait(); _awake["p"] = None


def alone(root):
    """The lock that keeps a second runner in this folder from taking the same job; None where one is running."""
    if os.name == "nt":
        return True
    import fcntl
    f = open(os.path.join(root, ".running"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
    except OSError:
        return None


def version(share):
    """What the shared folder's update holds, or None when it is not there."""
    try:
        with open(os.path.join(share, "update", "files.json"), "rb") as f:
            return f.read()
    except (OSError, TypeError):
        return None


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
        for f in (*KEEP, LOOK):
            if os.path.exists(os.path.join(out, f)):
                z.write(os.path.join(out, f), f)
        z.write(log, "train.log")
        if test:
            z.write(test, "speedtest.json")
    os.replace(dest + ".tmp", dest)


def progress(lines, total, now):
    """(iterations done, the time it will be finished or None) from the log's "iter" lines, by the mean of the last 100 iterations. Each line ends with the seconds since its start: a step back is a
    start from a checkpoint, and one of over ten times the median was a wait (battery, heat); neither counts. Pure."""
    at = [(int(m.group(1)), int(m.group(2))) for m in (re.match(r"iter (\d+):.*\[(\d+)s\]\s*$", x) for x in lines) if m]
    if not at:
        return 0, None
    d = [(t - s) / (j - i) for (i, s), (j, t) in zip(at, at[1:]) if j > i and t >= s][-100:]
    top = 10 * max(sorted(d)[len(d) // 2], 1) if d else 0; d = [x for x in d if x <= top]
    return at[-1][0], now + sum(d) / len(d) * max(total - at[-1][0], 0) if len(d) >= 5 else None


def bar(done, total, ready, now, width=24):
    """[#####-------]  52 %, 1569/3000, 2 h 10 min left, ready 17:45. Pure."""
    part = min(done / max(total, 1), 1); n = int(part * width); text = f"[{'#' * n}{'-' * (width - n)}] {int(100 * part):3d} %, {done}/{total}"
    if ready is None:
        return text
    left = max(int((ready - now) / 60 + 0.5), 1); day = "" if time.localtime(ready)[:3] == time.localtime(now)[:3] else time.strftime("%a ", time.localtime(ready))
    return f"{text}, {f'{left // 60} h ' if left >= 60 else ''}{left % 60} min left, ready {day}{time.strftime('%H:%M', time.localtime(ready))}"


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
    look = job.get("kind") in ("look", "trial"); done = os.path.join(out, LOOK if look else "last.pt")
    if not os.path.exists(done):
        cmd = [sys.executable, os.path.join(ROOT, "python", "full_stream.py"), *job["args"], "--out", job["out"], "--workers", str(workers), "--precision", precision, "--resume"]
        if look:   # from the start each time: it takes minutes
            cmd = [sys.executable, "-u", os.path.join(ROOT, "python", "mac_trial.py" if job["kind"] == "trial" else "same_spot.py"), *job["args"], "--json", done, "--workers", str(workers)]
        print(f"{time.strftime('%H:%M')} {job['name']}: {workers} workers, {precision}{', continuing' if os.path.exists(state) else ''}; progress in {log}", flush=True)
        with open(log, "a", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, YOMI_DB_WRITE="0", YOMI_HUB_LISTEN="off", **job["env"]))
            prof = mac_profile.Profile(ROOT, out, a.profile_minutes, done=lambda: mac_share.send(ROOT)) if a.profile and not look else None; a.profile = a.profile and look   # once per run
            try:
                late = None; shown = 0; was = ""; live = sys.stdout.isatty(); began = time.time()   # live: the bar stays on the last line of the window. late: when the time ran out; then the next checkpoint ends the run
                while p.poll() is None:
                    time.sleep(a.poll); print("\x1b[K" if live else "", end="", flush=True); why = why_wait(pmset("batt"), pmset("therm"), a.on_battery); set_pause(why); awake(not why); tidy(out)
                    now = time.time()
                    last = [x for x in open(log, encoding="utf-8", errors="replace").read().splitlines() if look or x.startswith("iter ")]
                    if look:
                        line = f"{job['name']}: running for {int((now - began) / 60)} min (these take minutes)"
                    else:
                        n, ready = progress(last, job["iters"], now); line = f"{job['name']} " + bar(n, job["iters"], None if why else ready, now, 12) + (f", waiting: {why}" if why else "")
                    if now - shown > 300 or why != was:
                        shown, was = now, why
                        print(f"{time.strftime('%H:%M')} {last[-1][:150] if last else 'starting'}", flush=True)
                        if not live and not look: print(line, flush=True)
                        say(line)
                    if live:   # the cursor stays at its start, so that the next line printed takes its place
                        print(line[:shutil.get_terminal_size().columns - 1] + "\r", end="", flush=True)
                    if now > end and late is None:
                        late = now
                    if late and (os.path.exists(PAUSE) or now - late > 900 or (os.path.exists(state) and os.path.getmtime(state) > late)):
                        stop(p); print(f"time is up; {job['name']} goes on from its last checkpoint next time", flush=True); return False
            finally:
                print("\x1b[K" if live else "", end="", flush=True); stop(p); set_pause(None); awake(False)
                if prof:
                    prof.close()
        if p.returncode:
            end_ = open(log, encoding="utf-8", errors="replace").read().splitlines()[-200:]
            with open(os.path.join(ROOT, time.strftime("error-%Y%m%d-%H%M%S.txt")), "w", encoding="utf-8") as f:
                f.write(f"{job['name']}: exit code {p.returncode}\n" + "\n".join(end_) + "\n")
            mac_share.send(ROOT)
            raise JobFailed(f"{job['name']} failed; the end of {log}:\n" + "\n".join(end_[-15:]))
    tidy(out)
    dest = os.path.join(ROOT, "results", job["name"] + ".zip"); pack(job, out, log, test, dest)
    print(f"finished: {dest} is the result", flush=True)
    mac_share.send(ROOT)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, help="default: 8, and no end with --watch"); ap.add_argument("--watch", action="store_true", help="wait for more jobs"); ap.add_argument("--workers", type=int, help="fewer game workers leave the Mac cooler and more usable")
    ap.add_argument("--precision", choices=["fp32", "bf16"]); ap.add_argument("--on-battery", action="store_true", help="do not wait while on battery")
    ap.add_argument("--profile", action="store_true", help="record what is busy for the first 15 minutes (python/mac_profile.py)"); ap.add_argument("--profile-minutes", type=float, default=15, help=argparse.SUPPRESS)
    ap.add_argument("--untested", action="store_true", help="run without a passed speed test (then give --workers)"); ap.add_argument("--poll", type=float, default=30, help=argparse.SUPPRESS); ap.add_argument("--idle", type=float, default=60, help=argparse.SUPPRESS)
    a = ap.parse_args(); hours = a.hours or (float("inf") if a.watch else 8)
    end = float(os.environ.pop("YOMI_UNTIL", 0)) or time.time() + hours * 3600   # YOMI_UNTIL: set by a watch that restarted for a new version
    lock = alone(ROOT)
    if not lock:
        raise SystemExit("already running in another window")
    test, rep = tested()
    if rep is None and not (a.untested and a.workers):
        raise SystemExit("no full speed test with passed checks in this folder: run  bash run.sh  first")
    w, prec = choose(rep) if rep else (a.workers, "fp32")
    tune = tuned(); w = tune.get("workers", w)
    if tune:
        os.environ.setdefault("YOMI_HUB_CPU_THREADS", str(tune["threads"])); print(f"tuned: {w} workers, {os.environ['YOMI_HUB_CPU_THREADS']} hub threads", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    set_pause(None)   # left by a run that was cut off
    try:
        work(a, a.workers or w, a.precision or prec, end, test)
    except KeyboardInterrupt:
        print("stopped; the same command goes on from the last checkpoint")
    say("stopped"); _say["t"].join(5)


def work(a, workers, precision, end, test):
    failed, idle, seen = set(), None, version(mac_share.share())   # failed: not tried again until the next start, or until they are queued anew
    while time.time() < end:
        share = mac_share.connect(ROOT); sync(ROOT, share)
        if share:
            mac_share.send(ROOT)   # what could not be copied before
        now = version(share)
        if a.watch and now and seen and now != seen:   # run.sh installs it, then watches on
            print("a new version is in the shared folder: restarting", flush=True)
            env = {k: v for k, v in os.environ.items() if k != "YOMI_NO_UPDATE"}
            os.execvpe("bash", ["bash", os.path.join(ROOT, "run.sh"), "watch", *(x for x in sys.argv[1:] if x not in ("--watch", "--profile"))], {**env, "YOMI_UNTIL": str(end)})
        seen = seen or now
        mac_engine.build(ROOT, share, say)
        todo = [j for j in waiting(ROOT) if (j["name"], j.get("order")) not in failed]
        why = why_wait(pmset("batt"), pmset("therm"), a.on_battery) if a.watch else None
        job = None if why else next((j for j in todo if fetch(j, ROOT, share)), None)
        if job is None:
            text = f"waiting: {why}" if why else ("its nets are not here: " + todo[0]["name"] if todo else "no jobs in the queue") + (f"; failed: {', '.join(n for n, _ in sorted(failed, key=str))}" if failed else "") + ("" if share else "; the shared folder is not connected (Finder, Cmd+K)")
            if text != idle:
                idle = text; print(f"{time.strftime('%H:%M')} {text}", flush=True)
            if not a.watch:
                return
            say(text); time.sleep(a.idle); continue
        idle = None
        try:
            if not run_job(job, workers, precision, end, a, test):
                return
        except JobFailed as e:
            print(e, flush=True); failed.add((job["name"], job.get("order")))


if __name__ == "__main__":
    main()
