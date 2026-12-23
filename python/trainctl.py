"""Start, stop and pause the league without chat. Also used by the dashboard's controls.

  python python/trainctl.py status          # what is running, current round and stage, disk space
  python python/trainctl.py pause           # hold training at the next iteration (GPU work stops; memory stays)
  python python/trainctl.py pause --wait --for 25
                                            # the same, then wait until training is idle (CPU and GPU quiet) and
                                            # lift the pause by itself after 25 minutes (a timing window)
  python python/trainctl.py resume          # lift a pause (also one the game watcher set)
  python python/trainctl.py stop            # finish the current round, then stop (up to ~1 hour)
  python python/trainctl.py stop --now      # stop at once; the cut-off stage restarts from scratch at the next start
  python python/trainctl.py start           # start (or resume) the league and the game watcher

Everything is resumable: the league supervisor (python/yomi/supervisor.py) picks up at the first unfinished round, reusing its
finished stages. Files: data/full/PAUSE (hold), PAUSE.user (a pause by hand, which the game watcher leaves alone),
STOP (stop after the round; its text says why), league.pid / gamewatch.pid, league.log (supervisor log).
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "data", "full")
T = os.path.join(F, "twopop2")
TRAINING = re.compile(r"league_two_pop|full_stream|full_selfplay|ladder\.py|char_breakdown|search_eval")


def _bash():
    for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
        if os.path.exists(p):
            return p
    return shutil.which("bash")


# Every program started here gets CREATE_NO_WINDOW (0x08000000), a hidden console its own children share: from pythonw or a detached process, which have no console, each one
# opened a terminal window for a moment (2026-12-22: ensure_service.py's watch loop did so every 20 seconds while Cale played).
def _pid(name):
    try:
        return int(open(os.path.join(F, name)).read().strip())
    except (OSError, ValueError):
        return None


def _alive(pid):
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, creationflags=0x08000000, text=True).stdout
    return f'"{pid}"' in out


def _training_pids():
    """Windows pids of python processes doing training work (by command line)."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, creationflags=0x08000000, text=True).stdout
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.partition("\t")
        if TRAINING.search(cmd) and "trainctl" not in cmd and "dashboard" not in cmd:
            pids.append(int(pid))
    return pids


def _flag(name, text=None):
    p = os.path.join(F, name)
    if text is None:
        if os.path.exists(p):
            os.remove(p)
    else:
        with open(p, "w") as f:
            f.write(text)


def _detach(script, log):
    """Start a bash script that outlives this process (and the dashboard, or the terminal it was started from)."""
    flags = 0x08000000 | 0x00000200   # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    out = open(os.path.join(F, log), "ab")
    for extra in (0x01000000, 0):     # CREATE_BREAKAWAY_FROM_JOB, if the job allows it
        try:
            return subprocess.Popen([_bash(), script], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, creationflags=flags | extra)
        except OSError:
            continue
    raise RuntimeError("could not start " + script)


def _detach_python(log):
    """The Python supervisor (python/yomi/supervisor.py, the only supervisor since 2026-12-18), detached the same way."""
    flags = 0x08000000 | 0x00000200
    out = open(os.path.join(F, log), "ab")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    for extra in (0x01000000, 0):
        try:
            return subprocess.Popen([py, "-m", "yomi", "supervise"], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, creationflags=flags | extra)
        except OSError:
            continue
    raise RuntimeError("could not start the python supervisor")


def _tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 20000))
            return [l for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()][-n:]
    except OSError:
        return []


def _capped(stage):
    """Games in this stage that reached the move cap (each a suspected loop: see "capped game" in its train.log)."""
    try:
        with open(os.path.join(stage, "train.log"), "rb") as f:
            return f.read().count(b"capped game ")
    except OSError:
        return 0


def _from_db():
    """The current stage, its newest iteration, the recent finished stages and the recent panel rows, from the run database (2026-12-13; this used to
    glob twopop2/r* and tail train.log, which shows a stage from December 7 now that the islands live elsewhere)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "python"))
    from yomi import db as yomidb
    c = yomidb.connect()
    cur = c.execute("SELECT id, dir FROM stages WHERE status='running' ORDER BY t_last DESC LIMIT 1").fetchone() or \
        c.execute("SELECT id, dir FROM stages ORDER BY t_last DESC LIMIT 1").fetchone()
    stage = cur[1] if cur else None
    last_iter = None
    if cur:
        r = c.execute("SELECT step, vs_hard, field_mean, kl, entropy, seconds FROM iters WHERE stage_id=? ORDER BY t DESC, step DESC LIMIT 1", (cur[0],)).fetchone()
        if r:
            last_iter = "iter %s" % r[0] + "".join(f"  {k} {v:.3f}" for k, v in zip(("vs_hard", "field", "kl", "entropy"), r[1:5]) if v is not None)
    rounds = [f"{d}: done, {n} iterations" for d, n in c.execute(
        "SELECT dir, rows FROM stages WHERE status='done' AND role='main' ORDER BY t_last DESC LIMIT 6")][::-1]
    panel = [f"{n:14s} hard {h:.3f}  | sealed {m:.3f}" for n, h, m in c.execute(
        "SELECT name, hard, json_extract(raw,'$.sealed') FROM panel WHERE hard IS NOT NULL AND raw LIKE '%\"sealed\"%' ORDER BY line DESC LIMIT 4")][::-1]
    return stage, last_iter, rounds, panel


def status():
    lp, gp = _pid("league.pid"), _pid("gamewatch.pid")
    league, watch = _alive(lp), _alive(gp)
    try:
        stage, last_iter, rounds, panel = _from_db()
    except Exception:
        stage, last_iter, rounds, panel = None, None, [], []
    stages = [os.path.join(F, stage)] if stage else []
    du = shutil.disk_usage(F)
    stop = open(os.path.join(F, "STOP")).read().strip() or "stop requested" if os.path.exists(os.path.join(F, "STOP")) else None
    return {
        "league_running": league, "gamewatch_running": watch,
        "training_processes": len(_training_pids()),
        "paused": os.path.exists(os.path.join(F, "PAUSE")),
        "paused_by_hand": os.path.exists(os.path.join(F, "PAUSE.user")),
        "stopping": stop,
        "stage": stage, "last_iter": last_iter, "capped_games": _capped(stages[-1]) if stages else 0,
        "recent_rounds": rounds[-6:],
        "supervisor_log": _tail(os.path.join(F, "league.log"), 8),
        "panel": panel[-4:],
        "hooks_pending": sorted(os.path.basename(h) for h in glob.glob(os.path.join(F, "hooks", "after-r*.sh"))),
        "disk_free_gb": round(du.free / 2**30, 1), "disk_total_gb": round(du.total / 2**30, 1),
        "code": _code(),
    }


def _code():
    """Which training code the league runs (the supervisor pins the last copy of python/ that passed its smoke
    test), and a warning if newer code failed it."""
    cur = os.path.join(ROOT, "data", "code", "current.txt")
    pin = open(cur).read().strip() if os.path.exists(cur) else None
    w = os.path.join(F, "CODE-WARNING")
    return {"pinned": pin, "warning": open(w).read().strip() if os.path.exists(w) else None}


def pause():
    _flag("PAUSE.user", time.strftime("%Y-%m-%d %H:%M:%S")); _flag("PAUSE", "")
    return "paused: training holds at its next iteration (python python/trainctl.py resume to continue)"


def _busy():
    """(CPU seconds used so far by training processes and their engines, GPU utilization %)."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'python.exe','Yomi.Headless.exe' } | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.UserModeTime + $_.KernelModeTime)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, creationflags=0x08000000, text=True).stdout
    cpu = 0.0
    for line in out.splitlines():
        pid, t, cmd = (line.split("	", 2) + ["", ""])[:3]
        if ("Yomi.Headless" in cmd or TRAINING.search(cmd)) and "trainctl" not in cmd and "dashboard" not in cmd:
            try:
                cpu += int(t) / 1e7
            except ValueError:
                pass
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, creationflags=0x08000000, text=True, timeout=30).stdout.split()
        gpu = float(g[0]) if g else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        gpu = 0.0
    return cpu, gpu


def wait_idle(timeout=1800, step=5, quiet=3):
    """Wait until training holds: `quiet` checks in a row with its processes under half a CPU core and the GPU
    under 5%. Returns seconds waited, or None on timeout."""
    t0 = time.time(); prev, _ = _busy(); n = 0
    while time.time() - t0 < timeout:
        time.sleep(step)
        cpu, gpu = _busy()
        n = n + 1 if (cpu - prev) / step < 0.5 and gpu < 5 else 0
        prev = cpu
        if n >= quiet:
            return time.time() - t0
    return None


def _expire(stamp, minutes):
    """(Detached) lift the pause after `minutes`, unless it was lifted or set again by hand since."""
    time.sleep(minutes * 60)
    try:
        if open(os.path.join(F, "PAUSE.user")).read().strip() == stamp:
            resume()
    except OSError:
        pass


def pause_for(wait, minutes):
    msg = pause()
    stamp = open(os.path.join(F, "PAUSE.user")).read().strip()
    if minutes:
        flags = 0x08000000 | 0x00000200   # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "_expire", "--stamp", stamp, "--for", str(minutes)],
                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags)
        msg += f"; lifts by itself after {minutes:g} minutes"
    if wait:
        print(msg, flush=True)
        t = wait_idle()
        return f"training is idle (after {t:.0f} s)" if t is not None else "still busy after 30 minutes (paused anyway)"
    return msg


def resume():
    _flag("PAUSE.user"); _flag("PAUSE")
    return "resumed"


def stop(now=False):
    _flag("STOP", f"stop requested {time.strftime('%Y-%m-%d %H:%M:%S')}" + (" (now)" if now else ""))
    if not now:
        return "stopping after the current round (up to about an hour); use stop --now to stop at once"
    killed = []
    lp = _pid("league.pid")
    if _alive(lp):
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(lp)], capture_output=True, creationflags=0x08000000); killed.append(lp)
    for pid in _training_pids():
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=0x08000000); killed.append(pid)
    _flag("league.pid")
    return f"stopped now ({len(killed)} process trees ended); python python/trainctl.py start resumes"


def start():
    msgs = []
    if _alive(_pid("league.pid")):
        if os.path.exists(os.path.join(F, "STOP")):
            _flag("STOP"); return "the league was finishing its round before stopping; the stop is cancelled and it keeps going"
        return "already running"
    if _training_pids():
        return "training processes are still running without the supervisor (stop --now first)"
    _flag("STOP")
    if not _alive(_pid("gamewatch.pid")):
        _detach("scripts/gamewatch.sh", "gamewatch.out"); msgs.append("game watcher started")
    _detach_python("league.out"); msgs.append("league started")   # the bash supervisor (scripts/league.sh) was retired 2026-12-18
    if os.path.exists(os.path.join(F, "PAUSE")):
        msgs.append("note: training is paused (resume to continue)")
    return "; ".join(msgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "pause", "resume", "stop", "start", "_expire"])
    ap.add_argument("--now", action="store_true", help="with stop: end the running round at once")
    ap.add_argument("--wait", action="store_true", help="with pause: return once training is idle")
    ap.add_argument("--for", dest="minutes", type=float, default=0, help="with pause: lift it after this many minutes")
    ap.add_argument("--stamp", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.cmd == "status":
        s = status()
        state = ("stopping: " + s["stopping"]) if s["stopping"] and s["league_running"] else \
            "running" if s["league_running"] else "stopped"
        if s["paused"]:
            state += ", paused" + (" by hand" if s["paused_by_hand"] else " (game running)")
        print(f"league: {state}; game watcher {'on' if s['gamewatch_running'] else 'off'}; "
              f"{s['training_processes']} training processes")
        print(f"disk: {s['disk_free_gb']} GB free of {s['disk_total_gb']} GB")
        print(f"code: {s['code']['pinned'] or 'python/ (no pinned copy yet)'}")
        if s["code"]["warning"]:
            print(f"  WARNING: {s['code']['warning']}")
        print(f"stage: {s['stage']}\n  {s['last_iter']}")
        if s["capped_games"]:
            print(f"  {s['capped_games']} games reached the move cap this stage (suspected loops: grep 'capped' in its train.log)")
        for l in s["recent_rounds"]:
            print("  " + l)
        for l in s["panel"]:
            print("  panel: " + l)
        if s["hooks_pending"]:
            print("pending:", ", ".join(s["hooks_pending"]))
        for l in s["supervisor_log"][-4:]:
            print("  " + l)
    elif a.cmd == "_expire":
        _expire(a.stamp, a.minutes)
    elif a.cmd == "pause":
        print(pause_for(a.wait, a.minutes))
    else:
        print({"pause": pause, "resume": resume, "start": start}.get(a.cmd, lambda: stop(a.now))())


if __name__ == "__main__":
    main()
