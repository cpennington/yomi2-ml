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


def test_only_a_stuck_call_ends_the_process():
    """The five cases side by side: each child loads torch first."""
    from concurrent.futures import ThreadPoolExecutor
    cases = {"stuck": False, "paused": True, "returns": False, "stop-in-pause": True, "stuck-write": False}
    with ThreadPoolExecutor(5) as ex:
        res = dict(zip(cases, ex.map(lambda k: run(1.0, "stuck" if k == "paused" else k, cases[k]), cases)))
    assert res["stuck"][0] == 70 and "no reply to play" in res["stuck"][1], res["stuck"]
    for k in ("paused", "returns", "stop-in-pause"):
        assert res[k][0] == 0 and "survived" in res[k][1], (k, res[k])
    assert res["stuck-write"][0] == 70, res["stuck-write"]


def test_the_clock_runs_and_the_watchdog_is_off_unless_asked_for():
    sys.path.insert(0, PY); import hub
    a = hub.awake_seconds(); time.sleep(0.2); b = hub.awake_seconds()
    assert 0.1 < b - a < 1.0, (a, b)
    old = os.environ.pop("YOMI_HUB_WATCHDOG", None)
    try:
        assert hub.Watchdog().limit == 0
    finally:
        if old is not None: os.environ["YOMI_HUB_WATCHDOG"] = old
