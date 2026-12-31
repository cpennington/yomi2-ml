"""A Python process that has torch loaded and waits for the next program, so that a stage or a panel starts without the 2.5 s import (2026-12-31, Cale: "Can we consolidate the programs into something that just
stays always running?"). It runs one program and ends with it, so nothing carries over to the next; the supervisor then starts another.

  python standby.py <folder> [names]     waits in <folder>; names: the programs it may become, for what looks for running programs by command line (trainctl.py, yomi/retire.py)

Pool (the supervisor) keeps one waiting. run(cmd, env, log) hands it a command, or starts the command as usual if none is waiting, this is not Windows, or the environment differs in a variable that torch reads
while it loads. The program gets its own arguments, environment, output file and __main__, as if started by itself."""
import json, os, shutil, subprocess, sys, time

EARLY = ("OMP_", "MKL_", "KMP_", "CUDA_", "PYTORCH_", "TORCH_", "PYTHON")   # read while Python or torch loads: must be the same
KEY = "YOMI_STANDBY"   # the folder of the one waiting, for the programs the supervisor starts
NAMES = "full_stream.py,panel.py,tournament.py"


def _k32():
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p; k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]; k.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]; k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.SetStdHandle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    return k


class Process:
    """Another process, by pid: running() and wait(), its exit code."""
    def __init__(self, pid):
        self.k = _k32(); self.h = self.k.OpenProcess(0x00100000 | 0x1000, 0, pid)   # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        if not self.h:
            raise OSError(f"no process {pid}")

    def running(self, seconds=0):
        return self.k.WaitForSingleObject(self.h, int(seconds * 1000)) == 0x102   # WAIT_TIMEOUT

    def wait(self, timeout=None):
        import ctypes
        end = None if timeout is None else time.time() + timeout
        while self.running(1 if end is None else max(0, min(1, end - time.time()))):
            if end is not None and time.time() >= end: raise subprocess.TimeoutExpired("standby", timeout)
        code = ctypes.c_uint32(); self.k.GetExitCodeProcess(self.h, ctypes.byref(code))
        return code.value if code.value < 1 << 31 else code.value - (1 << 32)

    def close(self): self.k.CloseHandle(self.h)


def early(env):
    return {k.upper(): v for k, v in env.items() if k.upper().startswith(EARLY) and k.upper() != "PYTHONPATH"}


def hand_over(folder, cmd, env, log, append=False, patience=5):
    """The process waiting in folder becomes cmd ([python, (-u,) script, ...]). Returns it (a Process), or None if there is none to take it."""
    if os.name != "nt" or not folder:
        return None
    try:
        me = json.load(open(os.path.join(folder, "waiting.json"))); p = Process(me["pid"])
    except (OSError, ValueError, KeyError):
        return None
    words = [str(w) for w in cmd[1:]]
    if words[:1] == ["-u"]: words = words[1:]
    if not p.running() or me["early"] != early(env) or not words or not words[0].endswith(".py"):
        p.close(); return None
    go, tmp = os.path.join(folder, "go.json"), os.path.join(folder, f"go-{os.getpid()}.tmp")
    json.dump({"argv": words, "env": dict(env), "cwd": os.getcwd(), "log": os.path.abspath(log), "append": append}, open(tmp, "w"))
    try:
        os.rename(tmp, go)   # fails if another program was first
    except OSError:
        os.remove(tmp); p.close(); return None
    end = time.time() + patience
    while time.time() < end:
        if os.path.exists(os.path.join(folder, "taken")): return p
        if not p.running(): break
        time.sleep(0.02)
    try:
        os.rename(go, go + ".withdrawn")   # it did not answer: the caller starts the command itself
    except OSError:
        return p   # it took it just now
    p.close(); return None


def run(cmd, env=None, log=None, cwd=None, folder=None):
    """subprocess.run(cmd, output to the file log).returncode, by the process waiting in folder (default: YOMI_STANDBY) if there is one."""
    env = dict(os.environ if env is None else env); p = hand_over(folder or env.get(KEY), cmd, env, log)
    if p is None:
        with open(log, "w") as out:
            return subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=cwd).returncode
    try:
        return p.wait()
    finally:
        p.close()


class Pool:
    """The supervisor's: fill() starts a waiting process if none is there, empty() ends it (it holds 540 MB of memory, 1.4 GB committed)."""
    def __init__(self, root, env):
        self.root, self.env, self.proc, self.folder = root, env, None, None

    def fill(self):
        if os.name != "nt" or (self.proc is not None and self.proc.poll() is None and not os.path.exists(os.path.join(self.folder, "go.json")) and not os.path.exists(os.path.join(self.folder, "taken"))):
            return
        os.makedirs(self.root, exist_ok=True)
        for d in os.listdir(self.root):   # those of processes that have gone (a used one's folder stays until then)
            f = os.path.join(self.root, d)
            try:
                p = Process(json.load(open(os.path.join(f, "waiting.json")))["pid"]); gone = not p.running(); p.close()
            except (OSError, ValueError, KeyError):
                gone = os.path.exists(os.path.join(f, "waiting.json")) or time.time() - os.path.getmtime(f) > 600   # without the file: still loading
            if gone: shutil.rmtree(os.path.join(self.root, d), ignore_errors=True)
        self.folder = os.path.join(self.root, f"{os.getpid()}-{time.time_ns()}"); os.makedirs(self.folder)
        with open(os.path.join(self.folder, "log.txt"), "wb") as out:
            self.proc = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), self.folder, NAMES], env=self.env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)

    def empty(self):
        if self.proc is None or self.proc.poll() is not None: return
        go, tmp = os.path.join(self.folder, "go.json"), os.path.join(self.folder, f"go-{os.getpid()}.tmp"); json.dump({"quit": True}, open(tmp, "w"))
        try:
            os.rename(tmp, go)
        except OSError:
            os.remove(tmp)   # a program has it, or it was told before


def main(folder):
    # the supervisor, by the folder's name: the parent process is the venv's launcher
    boss = Process(int(os.path.basename(folder).split("-")[0])); mine = early(os.environ)
    import numpy, torch   # noqa: F401
    tmp = os.path.join(folder, "waiting.tmp"); json.dump({"pid": os.getpid(), "early": mine}, open(tmp, "w")); os.replace(tmp, os.path.join(folder, "waiting.json"))
    go, taken = os.path.join(folder, "go.json"), os.path.join(folder, "taken")
    while True:
        try:
            os.rename(go, taken); break
        except OSError:
            if not boss.running(0.02): sys.exit(0)   # the supervisor has gone
    boss.close(); job = json.load(open(taken))
    if job.get("quit"): sys.exit(0)
    out = open(job["log"], "ab" if job["append"] else "wb", buffering=0); sys.stdout.flush(); sys.stderr.flush()
    import msvcrt
    os.dup2(out.fileno(), 1); os.dup2(out.fileno(), 2); out.close()
    k = _k32(); k.SetStdHandle(0xFFFFFFF5, msvcrt.get_osfhandle(1)); k.SetStdHandle(0xFFFFFFF4, msvcrt.get_osfhandle(2))   # for the hub in this process and the programs it starts
    os.environ.clear(); os.environ.update({k: v for k, v in job["env"].items() if k != KEY}); os.chdir(job["cwd"])
    script = os.path.abspath(job["argv"][0]); sys.argv = job["argv"]; sys.path[0] = os.path.dirname(script)
    sys.path[1:1] = [p for p in job["env"].get("PYTHONPATH", "").split(os.pathsep) if p and p not in sys.path]
    return script


if __name__ == "__main__":
    _script = main(sys.argv[1])
    _g = globals()
    for _n in [n for n in _g if not (n.startswith("__") and n.endswith("__")) and n not in ("_script", "_g")]: del _g[_n]
    del _n
    __file__ = _script; __doc__ = None
    exec(compile(open(_script, "rb").read(), _script, "exec"), _g)
