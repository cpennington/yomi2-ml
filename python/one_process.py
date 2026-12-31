"""One Python process that stays and runs the loop's turns, their training, the panel and the tournament one after another (2026-12-31, Cale: unify the Python scripts), instead of a
process for each. Torch, the game hub inside this process and, between the scores of one turn, the evaluation hub stay loaded.

  python one_process.py <folder> [names]     waits in <folder> for jobs; names: the programs it runs, for what looks for running programs by command line (trainctl.py, yomi/retire.py)

The supervisor's side is Room: hand_over() gives it a command (loop_league.py, panel.py or tournament.py) with its environment and log, and returns something to wait() for, or None: the
caller then starts the command as a process of its own, as without the switch data/full/ONEPROCESS. What starts afresh, and when:
  - a job that fails ends this process, so the retry has a new one; so does growing past MEMORY or LIMIT jobs;
  - a pause (data/full/PAUSE): it ends by itself within a second when it is idle, and a turn that has not begun training ends and is run again afterwards;
  - new pinned code and a queue job: the supervisor tells it to quit and waits; one that is idle and still there after that time is ended by force (Room.empty). It holds about 4 GB of GPU memory;
  - a stage whose settings, or published hub or engine, differ from those the hub in this process was started with trains in a process of its own (the hub reads its settings once)."""
import contextlib, gc, json, os, shutil, subprocess, sys, time, traceback

import standby

KEY, NAMES = "YOMI_ONE_PROCESS", "full_stream.py,panel.py,tournament.py"
PROGRAMS = ("loop_league", "panel", "tournament")
LIMIT, MEMORY = 60, 14e9   # jobs; bytes committed
HELD = 75   # exit code: training is paused, so the turn has not trained; run it again after the pause


def name(cmd):
    """The program's name in [python, (-u,) script, ...], and its arguments."""
    words = [str(w) for w in cmd[1:]]
    if words[:1] == ["-u"]: words = words[1:]
    return (os.path.splitext(os.path.basename(words[0]))[0], words) if words else ("", [])


class Job:
    """A job in the room: wait() gives its exit code, as a Popen's does."""
    def __init__(self, p, done): self.p, self.done, self.returncode = p, done, None

    def poll(self):
        if self.returncode is None:
            ended = not self.p.running()   # asked first: a process that ends right after its answer has answered
            try:
                self.returncode = json.load(open(self.done))["rc"]
            except (OSError, ValueError, KeyError):
                if ended: self.returncode = self.p.wait() or 1   # it ended without an answer
        return self.returncode

    def wait(self, timeout=None):
        end = None if timeout is None else time.time() + timeout
        while self.poll() is None:
            if end is not None and time.time() >= end: raise subprocess.TimeoutExpired("one_process", timeout)
            time.sleep(0.05)
        return self.returncode


class Room:
    """The supervisor's: fill() has the process there, hand_over() gives it a job, empty() tells it to end once it is idle."""
    def __init__(self, root, env): self.root, self.env, self.proc, self.folder, self.script, self.n, self.job = root, env, None, None, None, 0, None

    def alive(self): return self.proc is not None and self.proc.poll() is None

    def fill(self, script):
        script = os.path.abspath(script)
        if self.alive() and self.script == script: return
        self.empty(wait=30); os.makedirs(self.root, exist_ok=True)
        for d in os.listdir(self.root):
            if os.path.join(self.root, d) != self.folder: self._sweep(os.path.join(self.root, d))
        self.script, self.n, self.folder = script, 0, os.path.join(self.root, f"{os.getpid()}-{time.time_ns()}"); os.makedirs(self.folder)
        with open(os.path.join(self.folder, "log.txt"), "wb") as out:
            self.proc = subprocess.Popen([sys.executable, "-u", script, self.folder, NAMES], env=self.env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)

    @staticmethod
    def _sweep(d):
        """Removes the folder of a process that has gone; its log is kept for a day (a crash's last words)."""
        try:
            p = standby.Process(json.load(open(os.path.join(d, "waiting.json")))["pid"]); gone = not p.running(); p.close()
        except (OSError, ValueError, KeyError):
            gone = True
        if gone and time.time() - os.path.getmtime(d) > 86400: shutil.rmtree(d, ignore_errors=True)

    def _tell(self, job):
        go, tmp = os.path.join(self.folder, "go.json"), os.path.join(self.folder, "go.tmp"); json.dump(job, open(tmp, "w"))
        try:
            os.rename(tmp, go); return True
        except OSError:
            os.remove(tmp); return False

    def hand_over(self, cmd, env, log, append=True, patience=30):
        """The room runs cmd: a Job, or None if it cannot (it is still loading after `patience` s, has ended, or cmd is no program of its)."""
        what, words = name(cmd)
        if os.name != "nt" or what not in PROGRAMS or not self.alive() or os.path.dirname(os.path.abspath(words[0])) != os.path.dirname(self.script): return None
        end, waiting = time.time() + patience, os.path.join(self.folder, "waiting.json")
        while not os.path.exists(waiting):
            if time.time() > end or not self.alive(): return None
            time.sleep(0.05)
        me = json.load(open(waiting))
        if me["early"] != standby.early(env): return None
        p = standby.Process(me["pid"]); self.n += 1
        job = {"n": self.n, "argv": words, "env": {k: v for k, v in env.items() if k != standby.KEY}, "cwd": os.getcwd(), "log": os.path.abspath(log), "append": append}
        taken = os.path.join(self.folder, f"taken-{self.n}")
        if self._tell(job):
            end = time.time() + 5
            while time.time() < end and p.running():
                if os.path.exists(taken): self.job = Job(p, os.path.join(self.folder, f"done-{self.n}.json")); return self.job
                time.sleep(0.01)
            try:
                os.rename(os.path.join(self.folder, "go.json"), os.path.join(self.folder, f"withdrawn-{self.n}"))   # it did not answer: the caller starts the command itself
            except OSError:
                if p.running() or os.path.exists(taken): self.job = Job(p, os.path.join(self.folder, f"done-{self.n}.json")); return self.job   # it took it just now
        p.close(); return None

    def empty(self, wait=0):
        """Tells the process to end when it is idle; wait: seconds to wait until it has gone (its GPU memory is free then). Still there after that, and without a job: ended by force, with its game workers."""
        if not self.alive(): return
        self._tell({"quit": True})
        if wait:
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                if self.job is not None and self.job.poll() is None: return   # it works: never cut off
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True, creationflags=0x08000000)
                with contextlib.suppress(subprocess.TimeoutExpired): self.proc.wait(10)


# --- in the process -------------------------------------------------------------------------------------------
@contextlib.contextmanager
def environment(env):
    """os.environ is env meanwhile."""
    old = dict(os.environ)
    try:
        os.environ.clear(); os.environ.update(env); yield
    finally:
        os.environ.clear(); os.environ.update(old)


@contextlib.contextmanager
def output(path, append=False):
    """What Python prints goes to the file meanwhile. (The hubs' own lines go to this process's log.txt.)"""
    with open(path, "a" if append else "w", buffering=1, encoding="utf-8", errors="replace") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        yield


def call(main, script, argv):
    """main() as the program script with argv: its exit code. An error is printed, as Python would."""
    import ddspan
    old, service, sys.argv = sys.argv, ddspan.SERVICE, [script, *map(str, argv)]
    try:
        ddspan.program(script); main(); return 0
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int): return e.code or 0
        print(e.code, file=sys.stderr, flush=True); return 1
    except BaseException:
        traceback.print_exc(); return 1
    finally:
        sys.argv, ddspan.SERVICE = old, service


def settings(env):
    """What a hub reads when it starts (and more: any YOMI_ or HUB_ variable counts, but those that a program here sets for itself)."""
    return {k: v for k, v in env.items() if k.startswith(("YOMI_", "HUB_")) and k not in ("YOMI_HUB_LISTEN", "YOMI_DDTRACE", "YOMI_HUB_STREAM_PRIORITY")}


class Stages:
    """Training stages in this process (league_two_pop.run calls it): the exit code, or None if this stage needs a process of its own."""
    def __init__(self): self.first, self.stale = None, False   # the first stage's settings; stale: they have changed, so a new process should take over

    def __call__(self, script, args, log):
        import engine, hub, hub_eval
        mine = settings(os.environ), engine.builds()   # a newly published hub or engine too: the one in this process would go on with the old
        if self.first is None: self.first = mine
        if mine != self.first or os.path.basename(script) != "full_stream.py": self.stale = True; return None
        import full_stream
        hub.KEEP = hub.KEEP if hub.KEEP is not None else {}; hub_eval.let_go()   # the scores' hub gives its GPU memory back
        with output(log):
            rc = call(lambda: full_stream.main([str(x) for x in args]), script, args)
        self.tidy(); return rc

    @staticmethod
    def tidy():
        """The stage's memory back, and this thread at normal priority again (cpu_share.py raised it)."""
        import torch
        gc.collect()
        if torch.cuda.is_initialized(): torch.cuda.empty_cache()
        if os.name == "nt":
            import cpu_share
            k = cpu_share._k32(); k.SetThreadPriority(k.GetCurrentThread(), 0)


def committed():
    """Bytes of memory this process has committed, 0 if unknown."""
    if os.name != "nt": return 0
    import ctypes

    class Counters(ctypes.Structure):   # PROCESS_MEMORY_COUNTERS
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), *((n, ctypes.c_size_t) for n in ("peak_set", "set", "a", "b", "c", "d", "committed", "peak"))]
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    c = Counters(size=ctypes.sizeof(Counters)); return c.committed if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.size) else 0


def run_job(job):
    """One program of PROGRAMS, start to end; its exit code."""
    import importlib
    what, _ = name(["python", *job["argv"]])
    with environment(job["env"]), output(job["log"], job["append"]):
        return call(lambda: importlib.import_module(what).main(), job["argv"][0], job["argv"][1:])


def main(folder):
    boss = standby.Process(int(os.path.basename(folder).split("-")[0])); mine = standby.early(os.environ)
    import numpy, torch   # noqa: F401
    import full_stream, hub_eval, league_two_pop, loop_league, panel, tournament   # noqa: F401
    stages = league_two_pop.TRAIN = Stages(); hub_eval.SHARE = {}
    tmp = os.path.join(folder, "waiting.tmp"); json.dump({"pid": os.getpid(), "early": mine}, open(tmp, "w")); os.replace(tmp, os.path.join(folder, "waiting.json"))
    go, n = os.path.join(folder, "go.json"), 0; pause = league_two_pop.PAUSE
    while True:
        n += 1; taken = os.path.join(folder, f"taken-{n}")
        while True:
            try:
                os.rename(go, taken); break
            except OSError:
                if not boss.running(0.02) or os.path.exists(pause): hub_eval.let_go(); return   # the supervisor has gone, or a game begins: its memory is the game's
        job = json.load(open(taken))
        if job.get("quit"): hub_eval.let_go(); return
        os.chdir(job["cwd"]); t0 = time.time(); rc = run_job(job); used = committed()
        print(f"{time.strftime('%F %T')} job {n} {os.path.basename(job['argv'][0])}: exit {rc}, {time.time() - t0:.1f} s, {used / 1e9:.1f} GB committed", flush=True)
        last = rc != 0 or n >= LIMIT or used > MEMORY or stages.stale
        if last: hub_eval.let_go()
        tmp = os.path.join(folder, "done.tmp"); json.dump({"rc": rc}, open(tmp, "w")); os.replace(tmp, os.path.join(folder, f"done-{n}.json"))
        if last: return


def last_words():
    """What other threads still have to store or send, which a program's normal end would wait for."""
    import dd_live, ledger_log
    ledger_log.finish()
    if dd_live._live is not None: dd_live._live.drain()


if __name__ == "__main__":
    main(sys.argv[1]); last_words(); sys.stdout.flush(); os._exit(0)   # not through the interpreter's end: the hub's threads and CUDA are still there
