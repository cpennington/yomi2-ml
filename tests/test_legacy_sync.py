"""yomi.legacy: historical files (run logs) are stored in the database once and read back from it; new data is written to the database directly."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from yomi import db as D, legacy


def test_old_logs_are_imported_once_and_read_from_the_database(tmp_path):
    root = tmp_path / "repo"; data = root / "data"
    (data / "mini" / "x").mkdir(parents=True)
    (data / "mini" / "x" / "run.log").write_text("iter 10  1.5s  exploitability last 0.30, average 0.25\niter 20  3.0s  exploitability last 0.20, average 0.22\n")
    old = (legacy.DATA, D.F, D.ROOT)
    legacy.DATA, D.F, D.ROOT = str(data), str(data / "full"), str(root)
    try:
        db = D.connect(str(tmp_path / "t.db"))
        assert legacy.sync(db) > 0
        assert legacy.sync(db) == 0   # nothing changed: nothing written
        logs = {rel: v for rel, k, mt, size, v in legacy.rows(["log"], db)}
        pts = logs["mini/x/run.log"]["points"]
        assert [p["step"] for p in pts] == [10, 20] and pts[-1]["exploitability"] == 0.20
        db.close()
    finally:
        legacy.DATA, D.F, D.ROOT = old


def test_progress_ladder_and_job_log_are_database_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DB", str(tmp_path / "w.db"))
    monkeypatch.setattr(D, "connect", (lambda orig: (lambda path=None: orig(str(tmp_path / "w.db"))))(D.connect))
    from progress import Progress
    pr = Progress("data/full/queue/0999-demo.progress.json", total=10, unit="steps")
    pr.update(4, force=True)
    D.put_blob("data/full/exp/ladder-demo.json", {"engine": "hub", "hard": {"a": 0.6}, "h2h": {}})
    D.set_job_log("0999-demo", ["one", "two"])
    db = D.connect()
    assert __import__("json").loads(db.execute("SELECT body FROM job_progress WHERE job_id='0999-demo'").fetchone()[0])["done"] == 4
    assert D.get_blob("full/exp/ladder-demo.json")["hard"] == {"a": 0.6}
    assert D.get_job_log("0999-demo") == ["one", "two"]
    assert not os.path.exists("data/full/queue/0999-demo.progress.json")
    db.close()
