"""Run the training supervisor or the dashboard as a Windows scheduled task, so a Claude desktop update (which ends everything started from a Claude session)
cannot take them down (2026-12-16: it did, at 09:26). The tasks are made by scripts/install_tasks.ps1: at logon and every 5 minutes they run

    pythonw scripts/ensure_service.py league       the supervisor (and the game watcher), in the foreground of the task
    pythonw scripts/ensure_service.py dashboard    the dashboard on 0.0.0.0:8765

and each does nothing when its service is already up. The league one also does nothing while data/full/STOP exists (a stop by hand or a full disk:
`trainctl start` clears it), so a deliberate stop stays stopped. The supervisor restarts itself when its code changes; this waits for the new one.
"""
import os, socket, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "data", "full")
sys.path.insert(0, os.path.join(ROOT, "python"))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
NOWIN = 0x08000000   # CREATE_NO_WINDOW


def log(name, msg):
    with open(os.path.join(F, name), "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def league():
    import trainctl as T
    if os.path.exists(os.path.join(F, "STOP")):
        return 0
    if T._alive(T._pid("league.pid")) or T._training_pids():
        return 0
    watch = None
    if not T._alive(T._pid("gamewatch.pid")):
        watch = subprocess.Popen([T._bash(), "scripts/gamewatch.sh"], cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=NOWIN,
                                 stdout=open(os.path.join(F, "gamewatch.out"), "ab"), stderr=subprocess.STDOUT)
    log("service.log", "task: starting the league supervisor")
    out = open(os.path.join(F, "league.out"), "ab")
    rc = subprocess.run([PY, "-m", "yomi", "supervise"], cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python")),
                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, creationflags=NOWIN).returncode
    while True:   # a supervisor that restarted itself for new code is a new process: stay while one is up
        time.sleep(20)
        if not T._alive(T._pid("league.pid")):
            break
    if watch:
        watch.terminate()
    log("service.log", f"task: the league supervisor ended (exit {rc})")
    return 0 if os.path.exists(os.path.join(F, "STOP")) else (rc or 1)   # a stop is a success; anything else lets the task restart it


def dashboard():
    with socket.socket() as s:
        s.settimeout(2)
        if s.connect_ex(("127.0.0.1", 8765)) == 0:
            return 0
    log("service.log", "task: starting the dashboard")
    p = subprocess.Popen([PY, os.path.join("python", "dashboard.py"), "--host", "0.0.0.0"], cwd=ROOT, stdin=subprocess.DEVNULL, creationflags=NOWIN,
                         stdout=open(os.path.join(F, "dashboard.out"), "ab"), stderr=open(os.path.join(F, "dashboard.err"), "ab"))
    open(os.path.join(F, "dashboard.pid"), "w").write(str(p.pid))
    rc = p.wait()
    log("service.log", f"task: the dashboard ended (exit {rc})")
    return rc


if __name__ == "__main__":
    sys.exit({"league": league, "dashboard": dashboard}[sys.argv[1]]())
