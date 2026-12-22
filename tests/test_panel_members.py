"""Sealed panel members (python/panel_members.py): no pool or exploiter opponent list contains them; the panel and the member tool load."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_sealed_nets_leave_every_list():
    import registry
    keep, gone = "data/full/seedE/r01-reader-main/best.pt", "data/full/lm1/r20-reader-main/best.pt"
    real = registry.sealed_paths
    registry.sealed_paths = lambda: {registry._key(gone)}
    try:
        assert registry.without_sealed([keep, gone, "builtin"]) == [keep, "builtin"]
        assert registry.without_sealed([keep]) == [keep]
    finally:
        registry.sealed_paths = real


def test_tools_load():
    for f in ("panel.py", "panel_members.py"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "python", f), "--help"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-300:]


def test_panel_generations_endpoint():
    import json
    import dashboard
    d = json.loads(dashboard.panel_generations())
    assert isinstance(d["gens"], list) and isinstance(d["data"], dict)
    assert all(set(g) >= {"gen", "members"} for g in d["gens"])


def test_saturation_is_the_mean_of_the_three_best_active_islands():
    import panel_members as M
    assert abs(M.top_rate({"E": 0.72, "Q": 0.70, "R": 0.71, "I": 0.30, "D": 0.99}, ["E", "Q", "R", "I"]) - 0.71) < 1e-9
    assert M.top_rate({"E": 0.9, "Q": 0.9}, ["E", "Q", "R"]) is None


def test_a_replacement_is_old_enough_from_a_family_with_room():
    import panel_members as M
    members = {"E-r14": "E", "H-r8": "H", "R-r5": "R", "J-r20": "J", "D-r43": "D"}
    s = [("q", "Q", 0.70, 5, True), ("p", "P", 0.69, 1, True), ("d", "D", 0.64, 0, False), ("f", "F", 0.60, 4, True), ("j", "J", 0.55, 2, True), ("n", "F", 0.66, 9, True)]
    assert M.eligible(s, "J-r20", members) == [("n", "F"), ("d", "D"), ("f", "F")], "E's family is full, J's net is too new"
    assert M.eligible(s, "R-r5", members)[0] == ("q", "Q"), "a slot of E's family is free when one of its members retires"


def test_a_row_is_extended_with_only_the_new_members():
    import panel_members as M
    rec = {"hard": 0.8, "xholdout": 0.7, "sealed": 0.6, "sealed_by": {"a": 0.5, "b": 0.7}, "by_char_of": "sealed", "by_char": {"c": {"1": [3, 4]}, "g": {}}}
    new = M.extension(rec, ["a", "b", "x"], {"x": 0.3}, {"c": {"1": [1, 4], "2": [1, 2]}, "g": {}})
    assert abs(new["sealed"] - 0.5) < 1e-9 and new["worst"] == "x" and new["by_char"]["c"] == {"1": [4, 8], "2": [1, 2]} and abs(new["headline"] - 2 / 3) < 1e-9
    swapped = M.extension(rec, ["b", "x"], {"x": 0.3}, {"c": {}, "g": {}})
    assert abs(swapped["sealed"] - 0.5) < 1e-9 and "by_char" not in swapped, "a retired member's games cannot be taken out of the counts"
    assert M.extension(rec, ["a", "z"], {}) is None


def test_extension_and_cooldown_read_the_rows():
    import json, sqlite3
    import panel_members as M
    db = sqlite3.connect(":memory:"); db.execute("CREATE TABLE panel(id INTEGER PRIMARY KEY, line INTEGER, tag TEXT, path TEXT, raw TEXT)"); db.execute("CREATE TABLE panel_gen(gen INTEGER, line INTEGER)")
    db.execute("INSERT INTO panel_gen VALUES(2, 2)")
    r = lambda i, tag, p, by, g: db.execute("INSERT INTO panel VALUES(?,?,?,?,?)", (i, i, tag, p, json.dumps({"sealed_by": by, "sealed": 0.5, "panel_gen": g})))
    ab = {"a": 0.5, "b": 0.5}
    r(1, "E-r01", "d/r01-reader-main/best.pt", ab, "1"); r(2, "E-r02", "d/r02-reader-main/best.pt", ab, "1"); r(3, "E-r02", "d/r02-reader-main/best.pt", {**ab, "x": 0.5}, "2"); r(4, "E-r03", "d/r03-reader-main/best.pt", ab, "1")
    r(5, "exp1", "d/r04-reader-main/best.pt", ab, "1")
    real = M.os.path.exists; M.os.path.exists = lambda p: True
    try:
        assert [(x["path"], m) for x, m in M.to_extend(db, 2, ["a", "b", "x"])] == [("d/r03-reader-main/best.pt", ["x"]), ("d/r01-reader-main/best.pt", ["x"])]
    finally:
        M.os.path.exists = real
    r(6, "E-r01", "d/r01-reader-main/best.pt", {"a": 0.1, "b": 0.1}, "2")
    assert M.member_rates(db)["a"] == {"E": 0.5}, "the highest round counts, not the last row"
    assert M.rounds_since_change(db) == 1, "E round 3 is new; round 2 was only rescored"


def test_the_home_advantage_is_taken_out_of_the_sealed_score():
    import panel_members as M
    import numpy as np
    names = ["E-r14", "F-r18", "J-r20", "D-r43"]; off = dict(zip(names, (0.1, 0.0, 0.5, -0.6))); sig = lambda x: 1 / (1 + np.exp(-x))
    def row(I, a, home=0.0):
        return I, {n: float(sig(a + off[n] + (home if M.family(n[0]) == M.family(I) else 0))) for n in names}
    rows = [row(I, a, 0.5) for I in "EFJDRK" for a in (0.1, 0.4, 0.8)]
    fit = M.fit_offsets(rows, names)
    assert all(abs(fit[n] - off[n]) < 1e-3 for n in names), "the home games do not enter the fit"
    fair = float(np.mean(list(row("I", 0.4)[1].values())))
    for I in "ERJD":
        by = row(I, 0.4, 0.5)[1]
        assert abs(M.corrected(by, I, fit) - fair) < 1e-3 and np.mean(list(by.values())) > fair + 0.02
    by = row("E", 0.4, 0.5)[1]; plain = float(np.mean(list(by.values())))
    assert M.corrected(by, None, fit) == plain and M.corrected(by, "E", {}) == plain, "an experiment's net, or no offsets yet: the plain mean"
    assert M.rescored({"sealed_by": by}, "E", fit)["sealed_raw"] == plain
