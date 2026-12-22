"""2026-12-21 (Cale): the sealed score drives the planner and the elite set, never the old panel mean; generations are not mixed; a sealed member is never an elite net."""
import json, os, sqlite3, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import elite
from yomi import db as D, planner


def _db(rows):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE panel(id INTEGER PRIMARY KEY, tag TEXT, name TEXT, path TEXT, raw TEXT)"); db.execute("CREATE TABLE exploit_results(island TEXT, round INTEGER, pop TEXT, best REAL)")
    db.executemany("INSERT INTO panel(tag, name, path, raw) VALUES(?,?,?,?)", [(t, n, p, json.dumps(r)) for t, n, p, r in rows])
    return db


def test_planner_uses_the_newest_generation_with_enough_rounds():
    row = lambda r, s, g: (f"E-r{r:02d}", f"E-r{r}r", "x", {"sealed": s, "panel_mean": 0.9, "panel_gen": g})
    rows = [row(r, 0.6 + r / 100, "1") for r in range(1, 6)] + [("E-r00", "E-r0r", "x", {"panel_mean": 0.9})]
    pan = lambda more: planner.panel_and_exploit_db(_db(rows + more), "seedE", "E")[0]
    assert pan([]) == {r: 0.6 + r / 100 for r in range(1, 6)}
    assert pan([row(5, 0.5, "2")]) == pan([]), "one round of a new generation: the old one still serves"
    assert pan([row(r, 0.5, "2") for r in (3, 4, 5, 6)]) == {r: 0.5 for r in (3, 4, 5, 6)}


def test_elite_candidates_are_this_generation_and_never_sealed():
    old = D.current_gen, D.sealed_members, elite.os.path.exists
    D.current_gen, D.sealed_members = (lambda *a: 2), (lambda *a: [{"path": "d/s-main/best.pt"}]); elite.os.path.exists = lambda p: True
    try:
        r = lambda p, s, g: ("t", "n", p, {"sealed": s, "panel_gen": g})
        db = _db([r("d/a-main/best.pt", 0.6, "2"), r("d/a-main/best.pt", 0.7, "2"), r("d/b-main/best.pt", 0.9, "1"), r("d/s-main/best.pt", 0.8, "2")])
        assert elite.panel_candidates(db) == {"d/a-main/best.pt": 0.7}
    finally:
        D.current_gen, D.sealed_members, elite.os.path.exists = old
