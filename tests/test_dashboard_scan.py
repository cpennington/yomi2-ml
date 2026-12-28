"""The dashboard's scan (what its refresh thread runs) completes on the real database: a name left undefined in it only shows as a traceback in data/full/dashboard.err."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_scan_runs_on_the_real_data():
    import dashboard
    r = dashboard.scan(os.path.join(os.environ.get("YOMI_ROOT") or ROOT, "data"))
    assert isinstance(r, dict) and r


def test_matchup_sums_leave_no_transaction_open(tmp_path):
    """Filling the temp table opens a transaction: a connection left open with it held yomi.db's log back until it was 10 GB (2026-12-27)."""
    import sqlite3
    import dash_islands
    from yomi import db
    made, real = [], db.connect
    db.connect = lambda *a: made.append(real(str(tmp_path / "t.db"))) or made[-1]
    try:
        dash_islands.island_matchups_db()
    finally:
        db.connect = real
    assert len(made) == 1
    try:
        made[0].execute("SELECT 1"); closed = False
    except sqlite3.ProgrammingError:
        closed = True
    assert closed


if __name__ == "__main__":
    test_scan_runs_on_the_real_data(); print("ok")
