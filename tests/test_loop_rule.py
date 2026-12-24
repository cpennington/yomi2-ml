"""python/loop_rule.py: when a main or an exploiter of the alternating loop has trained enough."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import loop_rule as L


def test_recent_forgets_old_games_and_waits_for_enough():
    r = L.Recent(need=100)
    r.add("x", 0, 60); assert r.rate("x") is None and r.rate("y") is None
    r.add("x", 60, 60); assert abs(r.rate("x") - 0.5) < 1e-9
    r.add("x", 60, 60); assert r.rate("x") == 1.0


def test_main_is_done_only_when_no_exploiter_beats_it():
    assert L.main_verdict(900, {"a": 0.55, "b": 0.50}, [])[0] == "goal"
    assert L.main_verdict(900, {"a": 0.9, "b": 0.45}, [])[0] is None
    assert L.main_verdict(900, {"a": 0.9, "b": None}, []) == (None, None), "an exploiter not judged yet keeps the stage going"
    assert L.main_verdict(100, {"a": 0.9, "b": 0.6}, [])[0] is None, "not before the least number of iterations"
    assert L.main_verdict(900, {}, []) == (None, None)


def test_a_gain_against_a_beaten_net_is_no_progress():
    h = [(i, L.main_verdict(i, {"a": 0.5 + i / 4000, "b": 0.35}, [])[1]) for i in range(1, 1000)]
    assert L.main_verdict(1000, {"a": 0.75, "b": 0.35}, h)[0] == "stuck"
    h = [(i, L.main_verdict(i, {"a": 0.6, "b": 0.30 + i / 10000}, [])[1]) for i in range(1, 1000)]
    assert L.main_verdict(1000, {"a": 0.6, "b": 0.40}, h)[0] is None


def test_exploiter():
    rise = [(i, 0.4 + i / 10000) for i in range(0, 1510, 10)]
    assert L.exploiter_verdict(1500, rise, 0.6) is None
    assert L.exploiter_verdict(1500, rise, 0.54) == "goal"
    assert L.exploiter_verdict(1500, [(i, 0.5) for i, _ in rise], 0.6) == "stuck"
    assert L.exploiter_verdict(500, [(i, 0.5) for i in range(0, 510, 10)], 0.6) is None, "too early to call it stuck"
    assert L.exploiter_verdict(500, [(i, 0.5) for i in range(0, 500, 10)] + [(500, 0.99)], 0.6) is None, "one lucky eval is not enough"


def test_the_trainer_judges_only_the_exploiters_in_its_pool():
    import types
    import full_stream as FS
    t = FS.Trainer.__new__(FS.Trainer)
    t.a = types.SimpleNamespace(stop_main=0.5, stop_exploiter=0, group_exploiters=False, group_own=[], out="data/full/x/r02-reader-main")
    x, m = "data/full/x/r01-reader-exploiter/snapshot.pt", "data/full/x/r01-reader-main/best.pt"
    t.pool, t.elite, t.recent, t.stop_hist = [x, m], set(), L.Recent(), []
    t.recent.add(m, 0, 1000); row = {}
    assert t.loop_stop(500, row) is None and row["loop_open"] == 1
    t.recent.add(x, 700, 1000); assert t.loop_stop(500, row) == "goal" and row["loop_open"] == 0 and row["loop_worst"] == 0.7


def test_the_trainer_judges_an_exploiter_by_its_first_field_net():
    import types
    import full_stream as FS
    t = FS.Trainer.__new__(FS.Trainer); t.a = types.SimpleNamespace(stop_main=0, stop_exploiter=0.6); t.field = [("target", "t.pt")]; t.stop_hist = []
    got = [t.loop_stop(i, {"vs_target": 0.62}) for i in range(260, 310, 10)]
    assert got == [None] * 4 + ["goal"]
