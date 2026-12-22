"""python/tournament.py (Cale 2026-12-21): the roster, the lineage-weighted score and the ratings."""
import json, os, sqlite3, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import registry
import tournament as T


def test_roster_is_newest_and_best():
    db = sqlite3.connect(":memory:"); db.execute("CREATE TABLE panel(id INTEGER PRIMARY KEY, tag TEXT, name TEXT, path TEXT, raw TEXT)")
    d = registry.ISLANDS["E"]["dir"]; ps = [f"{d}/r{r:02d}-reader-main" for r in (1, 2, 3)]
    db.executemany("INSERT INTO panel(path, raw) VALUES(?,?)", [(p + "/best.pt", json.dumps({"sealed": q})) for p, q in zip(ps, (0.8, 0.9, 0.85))])
    old = registry.finished_mains; registry.finished_mains = lambda I: ps
    try:
        assert [n for n, _, _ in T.roster(db, "E")] == ["E-r3", "E-r2"]
        assert T.latest(T.roster(db, "E")) == ["E-r3"]
    finally:
        registry.finished_mains = old


def test_score_counts_each_lineage_once_and_leaves_its_own_out():
    nets = [("D-r1", "D", "d"), ("E-r1", "E", "e"), ("H-r1", "H", "h"), ("R-r1", "R", "r"), ("F-r1", "F", "f")]
    win = {("d", "e"): 0.6, ("d", "h"): 0.6, ("d", "r"): 0.6, ("d", "f"): 0.8, ("e", "h"): 0.9, ("e", "r"): 0.5, ("e", "f"): 0.7, ("h", "r"): 0.3, ("h", "f"): 0.6, ("r", "f"): 0.7}
    res = {**win, **{(b, a): 1 - p for (a, b), p in win.items()}}
    rows = {r[0]: r for r in T.table(nets, res)}
    assert abs(rows["D-r1"][3] - 0.7) < 1e-9                    # E's family 0.6, F 0.8
    assert abs(rows["E-r1"][3] - (0.4 + 0.7) / 2) < 1e-9        # its 0.9 against H does not count
    assert rows["D-r1"][4] > rows["F-r1"][4] and all(r[5] == 4 for r in rows.values())
