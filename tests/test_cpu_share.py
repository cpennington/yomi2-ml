"""python/cpu_share.py and the speed parts' switches: off by default and off Windows, the worker limit from the machine's thread count, and what they do to real threads and processes."""
import os, shutil, subprocess, sys, threading
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import torch
import cpu_share
from cpu_share import CpuShare, worker_mask

ON = {"YOMI_UPDATE_PRIORITY": "2", "YOMI_WORKER_CORES": "1"}


def test_the_worker_limit_comes_from_the_thread_count():
    assert worker_mask(16) == 0xfff and worker_mask(8) == 0x3f and worker_mask(12) == 0xff and worker_mask(32) == (1 << 24) - 1
    assert worker_mask(4) is None and worker_mask(None) is None and worker_mask(128) is None


def test_off_by_default_and_off_windows():
    for c in (CpuShare(1, env={}, cpus=16), CpuShare(1, env=ON, windows=False, cpus=16)):
        assert c.priority == 0 and c.mask is None and c.k is None
        c.before_update(None)   # touches nothing
    try: CpuShare(1, env={"YOMI_UPDATE_PRIORITY": "3"})
    except SystemExit: pass
    else: raise AssertionError("priority 3 (time critical) must be refused")


def test_the_update_threads_priority_is_raised_once():
    if os.name != "nt": return
    seen = {}

    def run():   # a thread of its own, so the test's stays as it is
        k = cpu_share._k32(); c = CpuShare(os.getpid(), env={"YOMI_UPDATE_PRIORITY": "2"}); net = torch.nn.Linear(2, 1)
        seen["before"] = k.GetThreadPriority(k.GetCurrentThread())
        c.before_update(net); seen["after"] = k.GetThreadPriority(k.GetCurrentThread())
        assert c.hook is not None
        net(torch.ones(1, 2)).sum().backward()
        seen["hook"] = c.hook; c.before_update(net); seen["again"] = c.hook
    t = threading.Thread(target=run); t.start(); t.join()
    assert seen == {"before": 0, "after": 2, "hook": None, "again": None}


def test_only_this_hubs_workers_are_confined(tmp_path):
    if os.name != "nt" or (os.cpu_count() or 1) < 8: return
    exe = str(tmp_path / "Yomi.Headless.exe"); shutil.copy(os.path.join(os.environ["SystemRoot"], "System32", "ping.exe"), exe)
    start = lambda e: subprocess.Popen([e, "-n", "30", "127.0.0.1"], stdout=subprocess.DEVNULL)
    ps = [start(exe), start("ping")]
    k = cpu_share._k32()

    def mask(p):
        import ctypes
        a, s = ctypes.c_size_t(), ctypes.c_size_t()
        k.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        assert k.GetProcessAffinityMask(int(p._handle), ctypes.byref(a), ctypes.byref(s))
        return a.value, s.value
    try:
        c = CpuShare(os.getpid(), env={"YOMI_WORKER_CORES": "1"}, cpus=8)
        c.before_update(None)
        assert mask(ps[0])[0] == 0x3f and mask(ps[1])[0] == mask(ps[1])[1] and c.confined == {ps[0].pid}
        ps.append(start(exe)); c.before_update(None)   # one that started later
        assert mask(ps[2])[0] == 0x3f
        other = CpuShare(ps[0].pid, env={"YOMI_WORKER_CORES": "1"}, cpus=8); other.before_update(None)
        assert other.confined == set()
        for _ in range(4): c.before_update(None)
        ps.append(start(exe)); c.before_update(None); assert ps[3].pid not in c.confined   # after the first updates only every 50th looks
        while c.updates < 50: c.before_update(None)
        assert ps[3].pid in c.confined
    finally:
        for p in ps: p.kill(); p.wait()


def test_each_part_has_its_own_switch(tmp_path):
    from yomi import supervisor as S
    names = [v[0] for v in S.Supervisor.SPEED.values()]
    old = S.F; S.F = str(tmp_path); on = lambda I, n, **k: {x for x in names if x in S.Supervisor.rules_env(I, n=n, **k)}
    try:
        assert on("U", 40) == set()
        (tmp_path / "SPEED").write_text("sooner UWX\nonce UWX\n\npriority UW\ncores U 40\nbehind U\nengine U\ngraph U\nlive U\nahead U\noneload U\nonepass U\nsteps U\ndirect U\ncap U\nunknown U\nonce\n")
        assert on("U", 40) == set(names) and on("U", 41) == set(names) - {"YOMI_WORKER_CORES"}
        assert on("X", 4) == {"YOMI_START_SOONER", "YOMI_UPDATE_ONCE"} and on("V", 6) == set() and on("U", 40, panel=True) == set()
    finally:
        S.F = old
