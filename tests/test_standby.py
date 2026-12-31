"""python/standby.py: the waiting process becomes the program it is handed, with that program's arguments, environment, output and exit code; without one the program is started as usual."""
import json, os, shutil, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import standby

PROGRAM = """import json, os, subprocess, sys
import beside
def f(): return [sys.argv, __name__, os.path.basename(__file__), os.environ.get("YOMI_X"), os.environ.get("YOMI_OLD"), "torch" in sys.modules, "standby" in sys.modules, beside.N]
if __name__ == "__main__":
    print(json.dumps(f()), flush=True); print("to stderr", file=sys.stderr, flush=True)
    subprocess.run([sys.executable, "-c", "print('a child')"]); sys.exit(int(sys.argv[1]))
"""


def pool(tmp_path):
    d = os.path.join(str(tmp_path), "p r"); os.makedirs(d); open(os.path.join(d, "prog.py"), "w").write(PROGRAM); open(os.path.join(d, "beside.py"), "w").write("N = 7\n")
    p = standby.Pool(os.path.join(str(tmp_path), "pool"), dict(os.environ, YOMI_OLD="1")); p.fill(); return p, os.path.join(d, "prog.py")


def wait_ready(p):
    end = time.time() + 60
    while not os.path.exists(os.path.join(p.folder, "waiting.json")): assert time.time() < end and p.proc.poll() is None; time.sleep(0.05)


def lines(log):
    s = open(log).read().splitlines(); return json.loads(s[0]), sorted(s[1:])


def test_it_becomes_the_program_and_another_waits(tmp_path):
    if os.name != "nt": return
    p, prog = pool(tmp_path); env = {**{k: v for k, v in os.environ.items() if k != "YOMI_OLD"}, "YOMI_X": "new"}
    try:
        wait_ready(p); first, folder, log = p.proc, p.folder, str(tmp_path / "log"); p.fill(); assert p.proc is first, "one is enough"
        assert standby.run([sys.executable, "-u", prog, "3", "a b"], env=env, log=log, folder=folder) == 3
        assert lines(log) == ([[prog, "3", "a b"], "__main__", "prog.py", "new", None, True, False, 7], ["a child", "to stderr"]) and os.path.exists(os.path.join(folder, "taken"))
        assert standby.run([sys.executable, prog, "0"], env=env, log=log, folder=folder) == 0, "the folder is used: started as usual"
        assert lines(log)[0][5] is False
        first.wait(timeout=30); p.fill(); assert p.folder != folder and p.proc is not first and not os.path.exists(folder)
        wait_ready(p)
        assert standby.hand_over(p.folder, [sys.executable, prog, "0"], dict(env, OMP_NUM_THREADS="3"), log) is None, "torch has read another value"
        q = standby.hand_over(p.folder, [sys.executable, prog, "4"], env, log, append=True); assert q.wait(timeout=30) == 4 and len(open(log).read().splitlines()) == 6
    finally:
        if p.proc.poll() is None: p.proc.wait(timeout=60) if os.path.exists(os.path.join(p.folder, "taken")) else subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.proc.pid)], capture_output=True)


def test_it_ends_with_the_supervisor(tmp_path):
    if os.name != "nt": return
    code = f"import sys, time; sys.path.insert(0, {os.path.join(ROOT, 'python')!r}); import os, standby; p = standby.Pool({str(tmp_path / 'pool')!r}, dict(os.environ)); p.fill(); print(p.folder, flush=True)\nwhile not os.path.exists(os.path.join(p.folder, 'waiting.json')): time.sleep(0.05)"
    folder = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        w = standby.Process(json.load(open(os.path.join(folder, "waiting.json")))["pid"])
    except OSError:
        return   # it has gone already
    assert w.wait(timeout=20) == 0


def test_it_ends_when_told_unless_a_program_has_it(tmp_path):
    if os.name != "nt": return
    p, prog = pool(tmp_path); env = {**os.environ, "YOMI_X": "new"}; log = str(tmp_path / "log")
    p.empty(); p.empty(); assert p.proc.wait(timeout=60) == 0, "told while it loads"
    first = p.folder; p.fill(); assert p.folder != first
    wait_ready(p); q = standby.hand_over(p.folder, [sys.executable, prog, "5"], env, log); p.empty(); assert q.wait(timeout=30) == 5 and lines(log)[0][3] == "new"


def test_the_supervisor_keeps_none_during_a_pause(tmp_path):
    from yomi import supervisor as S
    calls, old = [], S.F
    class P:
        folder = str(tmp_path / "pool")
        def fill(self): calls.append("fill")
        def empty(self): calls.append("empty")
    s = S.Supervisor.__new__(S.Supervisor); s.dry, s.pool = False, P(); S.F = str(tmp_path)
    try:
        assert s.warm() == {} and calls == ["empty"]
        open(tmp_path / "STANDBY", "w").close(); assert s.warm() == {standby.KEY: P.folder} and calls[-1] == "fill"
        open(tmp_path / "PAUSE", "w").close(); assert s.warm() == {} and calls[-1] == "empty"
    finally:
        S.F = old


def test_the_switch_and_the_folder_have_different_names(tmp_path):
    """Windows takes STANDBY and standby for one name (2026-12-31: the first live try could not make the folder)."""
    from yomi import supervisor as S
    made, old, real = [], S.F, standby.Pool.fill
    s = S.Supervisor.__new__(S.Supervisor); s.dry, s.pool, s.env, s.say = False, None, dict(os.environ), made.append; S.F = str(tmp_path); open(tmp_path / "STANDBY", "w").close()
    def fill(self): os.makedirs(self.root); self.folder = self.root
    standby.Pool.fill = fill
    try:
        assert s.warm() == {standby.KEY: os.path.abspath(s.pool.root)} and not made
    finally:
        S.F, standby.Pool.fill = old, real


def test_nothing_waits(tmp_path):
    log = str(tmp_path / "log")
    assert standby.run([sys.executable, "-c", "print(1); raise SystemExit(2)"], log=log, folder=str(tmp_path / "none")) == 2 and open(log).read().strip() == "1"
