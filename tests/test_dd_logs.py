"""python/dd_logs.py: the lines sent to Datadog."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import dd_logs as L
import registry


def test_a_rescored_round_is_sent_once_with_its_newest_score():
    p = "data/full/fresh/r%02d-reader-main/best.pt"
    rows = [(1, "", "", p % 1, 0.9, "1"), (2, "", "", p % 2, 0.5, "2"), (3, "", "", p % 2, 0.6, "2"), (4, "", "", "data/full/other/r02-reader-main/best.pt", 0.6, "2")]
    assert L.score_rows(rows, {"data/full/fresh": "D"}, registry.round_of) == [dict(kind="score", island="D", round=2, sealed=0.6, net="D-r2")]


def test_one_line_per_ordered_pair_that_was_played():
    r = L.pair_rows([("D-r2", "D", "d"), ("E-r1", "E", "e"), ("F-r1", "F", "f")], {("d", "e"): 0.625, ("e", "d"): 0.375})
    assert r == [dict(kind="pair", island="D", net="D-r2", opponent="E", opponent_net="E-r1", win_rate=62.5), dict(kind="pair", island="E", net="E-r1", opponent="D", opponent_net="D-r2", win_rate=37.5)]


def test_a_test_send_changes_copies_and_carries_one_send_time():
    rows = [dict(kind="score", island="D", round=2, sealed=0.6, net="D-r2"), dict(kind="pair", island="D", net="D-r2", opponent="E", opponent_net="E-r1", win_rate=62.5)]
    out = L.envelope(L.changed(rows, ["D-r2.sealed=0.1", "D-E.win_rate=10"]), 7, "x")
    assert [r["sent"] for r in out] == [7, 7] and out[0]["sealed"] == 0.1 and out[1]["win_rate"] == 10 and out[0]["service"] == "x"
    assert rows[0]["sealed"] == 0.6
    try:
        L.changed(rows, ["Z.sealed=1"]); assert False
    except SystemExit:
        pass


def test_a_failed_or_slow_send_never_stops_the_supervisor():
    import subprocess, types
    from yomi import supervisor as S
    said, real, ex = [], subprocess.run, os.path.exists
    sup = types.SimpleNamespace(dry=False, env={}, say=said.append); send = S.Supervisor.send_results
    def boom(*a, **k): raise subprocess.TimeoutExpired("dd_logs", 60)
    try:
        os.path.exists = lambda p: True
        subprocess.run = boom; send(sup)
        subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=1, stderr="x\nConnectionRefusedError: refused\n"); send(sup)
        subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=0, stderr=""); send(sup)
        os.path.exists = lambda p: False; send(sup)
    finally:
        subprocess.run, os.path.exists = real, ex
    assert said == ["results to Datadog: failed, TimeoutExpired", "results to Datadog: failed, ConnectionRefusedError: refused", "results to Datadog: sent"]
