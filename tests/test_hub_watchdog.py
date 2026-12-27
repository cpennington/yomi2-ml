"""The hub watchdog (python/hub.py Watchdog): ends a process whose hub call gets no reply in time, even with its main
thread stuck writing to a pipe and a kill that never returns; not while data/full/PAUSE exists, not after the call
has returned, and not after a call that ended during a pause. Runs small child processes; no engine or GPU."""
import os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(HERE), "python")

CHILD = r'''
import os, sys, time
sys.path.insert(0, sys.argv[1])
import engine, hub
engine.PAUSE_FILE = sys.argv[2]
mode = sys.argv[4]
w = hub.Watchdog(limit=float(sys.argv[3]), poll=0.1, on_fire=(lambda: time.sleep(3600)) if mode == "stuck-write" else None)
if mode == "returns":
    w.start("play"); time.sleep(0.5); w.stop(); time.sleep(3)
elif mode == "stop-in-pause":   # the call ends while paused; after the pause no clock may be left running
    w.start("play"); time.sleep(0.5); w.stop(); time.sleep(0.5); os.remove(engine.PAUSE_FILE); time.sleep(3)
elif mode == "stuck-write":     # the main thread blocks writing to a pipe nobody reads
    r, wr = os.pipe(); w.start("play")
    while True:
        os.write(wr, b"x" * 65536)
else:
    w.start("play"); time.sleep(3)
print("survived", flush=True)
'''


def run(limit, mode, paused):
    d = tempfile.mkdtemp(); pause = os.path.join(d, "PAUSE")
    if paused:
        open(pause, "w").close()
    env = {k: v for k, v in os.environ.items() if k != "YOMI_HUB_WATCHDOG"}
    t = time.time()
    r = subprocess.run([sys.executable, "-c", CHILD, PY, pause, str(limit), mode], capture_output=True, text=True, timeout=60, env=env)
    return r.returncode, r.stdout + r.stderr, time.time() - t


def main():
    code, out, _ = run(1.0, "stuck", False)
    assert code == 70 and "no reply to play" in out, (code, out)
    code, out, _ = run(1.0, "stuck", True)
    assert code == 0 and "survived" in out, (code, out)
    code, out, _ = run(1.0, "returns", False)
    assert code == 0 and "survived" in out, (code, out)
    code, out, _ = run(1.0, "stop-in-pause", True)
    assert code == 0 and "survived" in out, (code, out)
    code, out, secs = run(1.0, "stuck-write", False)
    assert code == 70 and secs < 30, (code, out, secs)
    sys.path.insert(0, PY); import hub
    a = hub.awake_seconds(); time.sleep(0.2); b = hub.awake_seconds()
    assert 0.1 < b - a < 1.0, (a, b)
    os.environ.pop("YOMI_HUB_WATCHDOG", None)
    assert hub.Watchdog().limit == 0   # off unless asked for
    print("ok")


if __name__ == "__main__":
    main()
