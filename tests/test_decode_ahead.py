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


def test_games_done_first_are_decoded_on_their_thread():
    rows = Rows(); g = flight(rows); g._thread.join(5)
    assert rows.n == 1 and rows.by is g._thread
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
    g = flight(Rows(fail=True)); g._thread.join(5); rows = g.wait()[1]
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
