"""The process that stays (python/one_process.py), with small stand-ins for the programs, the hubs and torch: jobs one after another in one process with their own arguments, settings and logs;
stages inside it; and when it makes way for a new one."""
import json, os, shutil, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..", "python")
sys.path.insert(0, CODE)
import hub, hub_eval, one_process

STUBS = {
    "torch.py": "class cuda:\n    is_initialized = staticmethod(lambda: False)\n", "numpy.py": "",
    "engine.py": "import os\ndef builds(): return open('published').read() if os.path.exists('published') else ''\n", "dd_live.py": "_live = None\n",
    "ledger_log.py": "def finish(): print('rows stored', flush=True)\n", "hub.py": "KEEP = None\n", "hub_eval.py": "SHARE = None\ndef let_go(): print('hub let go', flush=True)\n",
    "ddspan.py": "SERVICE = '-'\ndef program(s): pass\n",
    "full_stream.py": "import os, sys\ndef main(argv):\n    print('stage', *argv, os.getpid(), flush=True)\n    if 'bad' in argv: raise ValueError('no such net')\n",
    "league_two_pop.py": "TRAIN = None\nPAUSE = 'PAUSE'\n",
    "loop_league.py": ("import os, sys, league_two_pop as L\ndef main(argv=None):\n    a = sys.argv[1:]; print('turn', a, os.environ.get('YOMI_X'), os.getpid(), flush=True); os.environ['YOMI_LEFT'] = '1'\n"
                       "    rc = L.TRAIN('x/full_stream.py', a, 'train.log'); print('stage gave', rc, flush=True)\n    if rc: sys.exit(rc)\n    if 'held' in a: sys.exit(75)\n"),
    "panel.py": "import os\ndef main(): print('panel', os.environ.get('YOMI_LEFT'), os.environ.get('YOMI_X'), os.getpid(), flush=True)\n", "tournament.py": "def main(): sys.exit(1)\n"}


def room(tmp):
    d = os.path.join(tmp, "code"); os.makedirs(d)
    for f, text in STUBS.items(): open(os.path.join(d, f), "w").write(text)
    for f in ("one_process.py", "standby.py", "cpu_share.py"): shutil.copy(os.path.join(CODE, f), d)
    r = one_process.Room(os.path.join(tmp, "room"), dict(os.environ)); r.fill(os.path.join(d, "one_process.py")); return r, d


def give(r, d, what, *argv, **env):
    log = os.path.join(os.path.dirname(d), what + ".log")
    return r.hand_over([sys.executable, "-u", os.path.join(d, what + ".py"), *argv], dict(os.environ, **env), log), log


def test_jobs_stages_and_a_new_process():
    if os.name != "nt": return
    tmp, old = tempfile.mkdtemp(), os.getcwd(); os.chdir(tmp); r = None
    try:
        r, d = room(tmp); j, log = give(r, d, "loop_league", "one", YOMI_X="1"); assert j is not None and j.wait(30) == 0
        first = open(log).read().split("\n")[0].split()[-1]; assert open("train.log").read().split() == ["stage", "one", first], "the stage ran in the same process, into its own log"
        j, plog = give(r, d, "panel", YOMI_X="2"); assert j.wait(30) == 0 and open(plog).read().split() == ["panel", "None", "2", first], "the same process, without what the job before left in the environment"
        j, _ = give(r, d, "loop_league", "two", YOMI_X="1"); assert j.wait(30) == 0 and r.alive() and "two" in open("train.log").read() and len(open(log).read().split("turn")) == 3, "logs are appended to"
        assert give(r, d, "elite")[0] is None and r.hand_over([sys.executable, os.path.join(tmp, "panel.py")], dict(os.environ), "x")is None, "no program of its, or another folder's code"
        j, _ = give(r, d, "loop_league", "three", YOMI_X="other"); assert j.wait(30) == 0 and "stage gave None" in open(log).read(), "other settings: not in this process"
        r.proc.wait(20); assert not r.alive() and "rows stored" in open(os.path.join(r.folder, "log.txt")).read(), "and a new process takes over"
        r.fill(r.script); j, _ = give(r, d, "loop_league", "four"); assert j.wait(30) == 0 and r.alive()
        open("published", "w").write("new"); j, _ = give(r, d, "loop_league", "five"); assert j.wait(30) == 0 and "five" not in open("train.log").read(), "a new hub or engine: not by the hub in this process"
        r.proc.wait(20); r.fill(r.script); j, _ = give(r, d, "loop_league", "six"); assert j.wait(30) == 0 and r.alive() and "six" in open("train.log").read(); r.empty(wait=20)
        r.fill(r.script)
        j, _ = give(r, d, "loop_league", "bad"); assert j.wait(30) == 1 and "no such net" in open("train.log").read(); r.proc.wait(20)
        r.fill(r.script); j, _ = give(r, d, "loop_league", "held"); assert j.wait(30) == one_process.HELD; r.proc.wait(20)
        r.fill(r.script); j, _ = give(r, d, "panel"); assert j.wait(30) == 0; r.empty(wait=20); assert not r.alive() and give(r, d, "panel")[0] is None, "told to go"
        r.fill(r.script); j, _ = give(r, d, "panel"); j.wait(30); here = r.proc; r.fill(os.path.join(d, "other.py")); here.wait(20)   # new code: the old one goes
    finally:
        os.chdir(old)
        if r and r.alive(): r.proc.kill(); r.proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)


def test_it_makes_way_for_a_game_and_never_loses_a_job():
    if os.name != "nt": return
    tmp, old = tempfile.mkdtemp(), os.getcwd(); os.chdir(tmp); r = None
    try:
        r, d = room(tmp); j, _ = give(r, d, "panel"); assert j.wait(30) == 0
        open("PAUSE", "w").close(); r.proc.wait(10); assert not r.alive(), "a pause while it is idle: it ends by itself"
        os.remove("PAUSE"); open(os.path.join(d, "panel.py"), "w").write("import time\ndef main(): time.sleep(4)\n"); r.fill(r.script); j, _ = give(r, d, "panel")
        r.empty(wait=1); assert r.alive() and j.wait(20) == 0, "a job is never cut off"
        r.proc.wait(10); r.fill(r.script); j, _ = give(r, d, "panel"); assert j.wait(30) == 0
        r._tell = lambda job: False; r.empty(wait=1); assert not r.alive(), "one that is idle and does not go is ended"
    finally:
        os.chdir(old)
        if r and r.alive(): r.proc.kill(); r.proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_process_that_dies_gives_an_error():
    if os.name != "nt": return
    tmp = tempfile.mkdtemp(); r = None
    try:
        r, d = room(tmp); open(os.path.join(d, "panel.py"), "w").write("import time\ndef main(): time.sleep(60)\n"); j, _ = give(r, d, "panel"); assert j.poll() is None
        import subprocess
        subprocess.run(["taskkill", "/F", "/PID", str(json.load(open(os.path.join(r.folder, "waiting.json")))["pid"])], capture_output=True); assert j.wait(20) not in (0, None)
    finally:
        if r and r.alive(): r.proc.kill(); r.proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)


class FakeHub:
    opened = []
    def __init__(self, workdir=None, exe=None): self.F, self.A, self.closed = 3, 2, False; FakeHub.opened.append(self)
    def close(self): self.closed = True


def test_the_scores_share_a_hub_only_with_the_same_settings():
    old = hub_eval.Hub, hub_eval.SHARE, dict(os.environ); hub_eval.Hub, hub_eval.SHARE, FakeHub.opened = FakeHub, {}, []
    try:
        os.environ["YOMI_EXE"] = "x"; a = hub_eval.HubEval(exe="x"); a.models = [1]; a.close(); b = hub_eval.HubEval(exe="x"); assert a.hub is b.hub and not a.hub.closed and b.models == [] and a.files is b.files
        os.environ["YOMI_GEMS8"] = "1"; c = hub_eval.HubEval(exe="x"); assert c.hub is not a.hub and a.hub.closed and c.files == {} and not os.path.exists(a.dir)
        hub_eval.let_go(); assert c.hub.closed and not hub_eval.SHARE and len(FakeHub.opened) == 2
        hub_eval.SHARE = None; d = hub_eval.HubEval(exe="x"); d.close(); assert d.hub.closed, "without it as before"
    finally:
        hub_eval.Hub, hub_eval.SHARE = old[:2]; os.environ.clear(); os.environ.update(old[2])


def test_a_new_hub_or_engine_reaches_the_scores():
    import engine
    old = hub_eval.Hub, hub_eval.SHARE, dict(os.environ), engine.ROOT, engine.ENGINE_FILE; tmp = tempfile.mkdtemp(); e = os.path.join(tmp, "data", "engine"); os.makedirs(e)
    hub_eval.Hub, hub_eval.SHARE, FakeHub.opened, engine.ROOT, engine.ENGINE_FILE = FakeHub, {}, [], tmp, os.path.join(e, "current.txt")
    try:
        os.environ.pop("YOMI_ENGINE_DLL", None); os.environ["YOMI_EXE"] = "auto"
        write = lambda f, t: open(os.path.join(e, f), "w").write(t); exes = [os.path.join(tmp, x) for x in ("a.exe", "b.exe")]
        for x in exes: open(x, "w").close()
        write("current.txt", exes[0]); write("yomi2_engine.txt", "one.dll"); a = hub_eval.HubEval(); assert hub_eval.HubEval().hub is a.hub and engine.builds() == (exes[0], "one.dll")
        write("yomi2_engine.txt", "two.dll"); b = hub_eval.HubEval(); assert b.hub is not a.hub and a.hub.closed
        write("current.txt", exes[1]); c = hub_eval.HubEval(); assert c.hub is not b.hub and b.hub.closed and hub_eval.HubEval().hub is c.hub
        hub_eval.let_go()
    finally:
        hub_eval.Hub, hub_eval.SHARE = old[:2]; os.environ.clear(); os.environ.update(old[2]); engine.ROOT, engine.ENGINE_FILE = old[3:]; shutil.rmtree(tmp, ignore_errors=True)


def test_the_kept_hub_goes_on_counting_the_nets():
    """The hub tells the learner's weights apart by their number alone: a second stage that began at 1 again would have played with the first one's nets."""
    import inproc_hub

    class P:
        class stdin: write = flush = staticmethod(lambda *a: None)
        class stdout: readline = staticmethod(lambda: '{"ready": true, "features": 5, "actions": 4}')
        pid = 0
    old = hub.KEEP, inproc_hub.start, os.environ.get("YOMI_HUB_INPROC"), hub.save_weights; starts = []
    hub.KEEP, inproc_hub.start, hub.save_weights = {}, lambda *a: starts.append(1) or P, lambda *a: None; os.environ["YOMI_HUB_INPROC"] = "1"; os.environ.pop("YOMI_ROWS_PIPE", None)
    try:
        if os.name != "nt": return
        net = type("N", (), {"state_dict": lambda s: {}})(); a = hub.Hub(tempfile.mkdtemp(), exe="x", inproc=True); assert [a.put_weights(net)[1] for _ in range(3)] == ["1", "2", "3"]; a.close()
        b = hub.Hub(tempfile.mkdtemp(), exe="x", inproc=True); assert b.p is a.p and b.F == 5 and len(starts) == 1 and b.put_weights(net)[1] == "4"
    finally:
        hub.KEEP, inproc_hub.start, hub.save_weights = old[0], old[1], old[3]
        os.environ.pop("YOMI_HUB_INPROC", None) if old[2] is None else os.environ.update(YOMI_HUB_INPROC=old[2])
