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


def test_the_supervisor_starts_a_send_and_goes_on():
    import subprocess, types
    from yomi import supervisor as S
    said, ran, real, ex, f = [], [], subprocess.Popen, os.path.exists, S.F
    sup = types.SimpleNamespace(dry=False, env={}, say=said.append); send = S.Supervisor.send_results
    def boom(*a, **k): raise OSError("no")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        try:
            S.F = d; send(sup, "--jobs"); assert not ran   # no DDLOGS: off
            open(os.path.join(d, "DDLOGS"), "w").close()
            subprocess.Popen = lambda cmd, **k: ran.append(cmd[1:]); send(sup, "--jobs", "--island", "T")
            subprocess.Popen = boom; send(sup)
        finally:
            subprocess.Popen, S.F = real, f
    assert ran == [["python/dd_logs.py", "--send", "--jobs", "--island", "T"]] and said == ["results to Datadog: not started, OSError"]


def test_all_islands_go_once_a_week():
    """The first version looked the time up under another name than it was stored under, so every round sent every island."""
    from yomi import db
    real = db.connect
    import sqlite3, tempfile
    with tempfile.TemporaryDirectory() as d:
        def con():
            c = sqlite3.connect(os.path.join(d, "t.db")); c.execute("CREATE TABLE IF NOT EXISTS blobs(name TEXT PRIMARY KEY, t REAL, body TEXT)"); return c
        try:
            db.connect = con
            assert L.week_passed(1e9)
            db.put_blob(L.BLOB, dict(sent=1e9)); assert not L.week_passed(1e9 + 6 * 86400) and L.week_passed(1e9 + 8 * 86400)
        finally:
            db.connect = real


def test_a_finished_round_goes_again_only_when_it_changed():
    row = lambda kind, r, w, I="D": dict(kind=kind, island=I, round=r, win_rate=w)
    rows = [row("mix_opponent", 1, 0.5), row("mix_opponent", 1, 0.6), row("panel_part", 1, 0.7), row("mix", 1, 0.1)]; old = {"D": {k: v for k, v in L.unit_marks(rows)["D"].items() if k != "mix 1"}}
    assert L.unsent(rows, old, {}) == rows   # an island that never sent its rounds
    assert L.unsent(rows, old, old) == [row("mix", 1, 0.1)]
    new = [row("mix_opponent", 1, 0.6), row("mix_opponent", 1, 0.5), row("panel_part", 1, 0.8), row("mix", 1, 0.1), row("mix_opponent", 2, 0.4), row("panel_part", 1, 0.7, "E")]   # rescored; a new round; another island
    assert L.unsent(new, L.unit_marks(new), old) == new[2:]


def test_a_send_for_one_island_keeps_what_the_others_have_sent():
    from yomi import db
    row = lambda kind, r, w, I: dict(kind=kind, island=I, round=r, win_rate=w)
    u, w = [row("loop_main", 1, 0.6, "U"), row("char_round", 1, 0.5, "U")], [row("loop_main", 1, 0.6, "W"), row("gem_round", 1, 0.5, "W")]
    store = {}; real = db.get_blob, db.put_blob; db.get_blob, db.put_blob = store.get, store.__setitem__
    def send(rows):
        marks = L.unit_marks(rows); out = L.unsent(rows, marks, {I: store.get(L.MARKS % I) or {} for I in marks}); L.keep_marks(marks); return out
    try:
        assert send(u + w[:1]) == u + w[:1] and send(w + u[:1]) == w[1:], "each send holds one island's rounds and every island's loop_main"
        assert send(u + w[:1]) == [] and send(w + u[:1]) == [], "nothing changed, so nothing goes again"
        assert send([u[0], row("char_round", 1, 0.7, "U")] + w[:1]) == [row("char_round", 1, 0.7, "U")], "a changed round still does"
    finally:
        db.get_blob, db.put_blob = real


def test_what_goes_together_when_something_changed():
    f = lambda kind, w=0.5, **k: dict(kind=kind, **k, win_rate=w)
    rows = [f("gen_score", generation=4, island="U", round=1), f("gen_score", generation=5, island="U", round=1), f("pair", island="U", opponent="W"), f("pair", island="U", opponent="X"),
            f("loop_turn", island="U", turn=1, round=1), f("loop_turn", island="U", turn=2, round=1), f("loop_turn", island="W", turn=1, round=1), f("mix", island="U", round=1, owner="a"), f("mix", island="U", round=1, owner="b"),
            f("job", job="1"), f("job", job="2"), f("settled", island="U"), f("settled", island="W"), f("score", island="U", round=1), f("score", island="U", round=2)]
    old = L.unit_marks(rows); assert L.unsent(rows, old, old) == []
    def goes(*at):
        new = [dict(r, win_rate=0.6) if i in at else r for i, r in enumerate(rows)]; out = L.unsent(new, L.unit_marks(new), old); return [i for i, r in enumerate(new) if r in out]
    assert goes(0) == [0] and goes(2) == [2] and goes(13) == [13], "a generation's round, an opponent, a round"
    assert goes(5) == [4, 5] and goes(7) == [7, 8], "an island's whole set of turns, every owner of a round"
    assert goes(9) == [9, 10] and goes(12) == [11, 12], "whole tables"
    fewer = rows[:9] + rows[10:]; assert L.unsent(fewer, L.unit_marks(fewer), old) == [rows[10]], "a row that left its table: the rest goes again"


def test_a_job_queued_again_leaves_the_queue():
    """shutil.move refused to replace the earlier run's file in done/, so 0412a stayed queued and ran twice (2026-12-22)."""
    import tempfile, types
    from yomi import supervisor as S
    f = S.F
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "queue"); os.makedirs(os.path.join(q, "done"))
        for p, t in (("a.sh", "new"), ("done/a.sh", "old")):
            open(os.path.join(q, p), "w").write(t)
        sup = types.SimpleNamespace(dry=False, room=None, say=lambda m: None, run=lambda *a, **k: 0, stop=lambda: False, send_results=lambda *a: None)
        try:
            S.F = d; assert S.Supervisor.run_queue(sup)
        finally:
            S.F = f
        assert os.listdir(q) == ["done"] and open(os.path.join(q, "done", "a.sh")).read() == "new"
