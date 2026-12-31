"""Rows decoded beside the update (full_stream.GamesInFlight, YOMI_DECODE_AHEAD) and the winners' lookup."""
import os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import numpy as np
import full_stream as F


class Rows:
    def __init__(self, fail=False): self.by, self.fail, self.n = None, fail, 0
    def __call__(self):
        self.by, self.n = threading.current_thread(), self.n + 1
        if self.fail: raise ValueError("broken rows")
        return {"key": 1}


def flight(rows, ahead=True, gate=None):
    return F.GamesInFlight([], [], lambda: (gate and gate.wait(), rows, 1.0, {}), ahead=ahead)


def until(done):
    end = time.time() + 5
    while not done() and time.time() < end: time.sleep(0.001)


def test_the_games_of_many_iterations_leave_no_threads_behind():
    """A thread's first torch operation on the CPU starts helpers that never end: 3,500 a turn were left when every iteration's games had a thread of their own."""
    import ctypes, torch
    from ctypes import wintypes as w
    if os.name != "nt": return
    k = ctypes.WinDLL("kernel32"); k.CreateToolhelp32Snapshot.restype = w.HANDLE

    def threads():
        class E(ctypes.Structure): _fields_ = [("size", w.DWORD), ("use", w.DWORD), ("tid", w.DWORD), ("pid", w.DWORD), ("a", w.LONG), ("b", w.LONG), ("f", w.DWORD)]
        s, e, n = w.HANDLE(k.CreateToolhelp32Snapshot(4, 0)), E(size=ctypes.sizeof(E)), 0; more = k.Thread32First(s, ctypes.byref(e))
        while more: n += e.pid == os.getpid(); more = k.Thread32Next(s, ctypes.byref(e))
        k.CloseHandle(s); return n
    x = torch.ones(4_000_000); play = lambda: (float((x * 2).sum()), Rows(), 1.0, {})

    def iteration():
        g = F.GamesInFlight([], [], play, ahead=True); return g.wait()
    for _ in range(3): iteration()
    n = threads()
    for _ in range(12): iteration()
    assert threads() - n <= 16, "at most one more thread with its helpers"


def test_games_done_first_are_decoded_on_their_thread():
    rows = Rows(); g = flight(rows); until(lambda: rows.n)
    assert rows.n == 1 and rows.by is not threading.current_thread()
    out = g.wait()[1]
    assert out() == {"key": 1} and rows.n == 1


def test_games_waited_for_and_without_ahead_are_decoded_by_the_caller():
    rows, gate = Rows(), threading.Event(); g = flight(rows, gate=gate); got = []
    t = threading.Thread(target=lambda: got.append(g.wait())); t.start()
    while not g._waited: time.sleep(0.001)
    gate.set(); t.join(5)
    assert got[0][1] is rows and rows.n == 0
    rows = Rows(); g = flight(rows, ahead=False); assert g.wait()[1] is rows and rows.n == 0


def test_errors_reach_the_trainer():
    r = Rows(fail=True); g = flight(r); until(lambda: r.n); rows = g.wait()[1]
    for f in (rows, F.GamesInFlight([], [], lambda: 1 / 0, ahead=True).wait):
        try: f()
        except (ValueError, ZeroDivisionError): continue
        raise AssertionError("no error")


def test_winners_are_the_dictionarys():
    rng = np.random.default_rng(1)
    res = [{"worker": int(w), "game": int(g), "winner": int(rng.integers(-1, 2))} for w in range(5) for g in rng.permutation(40)[:30]]
    key = rng.integers(0, 6, 4000) * 1_000_000 + rng.integers(0, 42, 4000)
    d = {r["worker"] * 1_000_000 + r["game"]: r["winner"] for r in res}
    assert (F.winners(res, key) == np.array([d.get(k, -1) for k in key])).all() and (F.winners([], key) == -1).all()
