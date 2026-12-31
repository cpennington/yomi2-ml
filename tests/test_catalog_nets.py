"""The catalog's nets table (python/yomi/db_import.py import_nets): what is on disk is present, what has gone is missing, archived stays, and nothing is written when nothing changed."""
import os, sqlite3, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from yomi import db as store, db_import


def test_nets_follow_the_folders(tmp_path):
    old = store.ROOT, store.F; store.ROOT, store.F = str(tmp_path), str(tmp_path / "data" / "full")
    try:
        d = tmp_path / "data" / "full" / "exabW" / "r01-reader-main"; os.makedirs(d); os.makedirs(tmp_path / "data" / "full" / "sp6")
        for n, size in (("best.pt", 5), ("best.belief.bin", 1), ("net-00010.pt", 2), ("ema-00010.pt", 3), ("note.txt", 1)): (d / n).write_bytes(b"x" * size)
        (tmp_path / "data" / "full" / "sp6" / "best.pt").write_bytes(b"x")
        db = sqlite3.connect(":memory:"); db.execute("CREATE TABLE nets(path TEXT PRIMARY KEY, island, round, pop, role, kind, bytes, mtime, has_belief, state)")
        gone = "data/full/exabW/r01-reader-main/gone.pt"
        for p, s in ((gone, "present"), ("data/full/exabW/r00-x/best.pt", "archived")): db.execute("INSERT INTO nets(path,state) VALUES(?,?)", (p, s))
        run = lambda: db_import.import_nets(db, ["exabW/r01-reader-main", "exabW/r09-not-there"], {}); run()
        rows = {r[0]: r[1:] for r in db.execute("SELECT path, kind, bytes, has_belief, state FROM nets")}; at = "data/full/exabW/r01-reader-main/"
        assert rows[at + "best.pt"] == ("best", 5, 1, "present") and rows[at + "net-00010.pt"] == ("iter", 2, 0, "present") and rows[at + "ema-00010.pt"][0] == "ema-iter"
        assert rows["data/full/sp6/best.pt"] == ("best", 1, 0, "present") and rows[gone][-1] == "missing" and rows["data/full/exabW/r00-x/best.pt"][-1] == "archived" and len(rows) == 6
        run(); n = db.total_changes; run(); assert db.total_changes == n, "nothing changed, nothing written"
        (d / "best.pt").write_bytes(b"x" * 9); os.remove(d / "net-00010.pt"); run()
        assert dict(db.execute("SELECT kind, bytes FROM nets WHERE state='present' AND island IS NOT 'misc'"))["best"] == 9 and db.execute("SELECT state FROM nets WHERE kind='iter'").fetchone() == ("missing",)
    finally:
        store.ROOT, store.F = old
