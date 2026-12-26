"""The trainers' direct database path (python -m pytest tests/test_direct_db.py, or: python tests/test_direct_db.py).
Uses a scratch stage folder under data/full/exp (removed afterwards, rows and all) and a pinned-style copy of the code (the closure of the training
roots in a temp folder, found through YOMI_ROOT), the way a league stage runs it."""
import json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = "exp/zz-direct-test"
DATA_ROOT = os.path.abspath(os.environ.get("YOMI_ROOT") or ROOT)   # the tree with data/: another one when a worktree or clone is checked
OUT = os.path.join(DATA_ROOT, "data", "full", *REL.split("/"))

CHILD = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
from runlog import RunLog
log = RunLog(sys.argv[2], config={"a": 1}, game="full")
for i in range(6):
    log.log(i, kl=0.1 * i, p0_win=float("nan") if i == 2 else 0.5, vs_target=0.1 * i, vs_hard=0.4,
            games={"games": 10, "matchups": {"A|B": [10, 6, 4, 0]}}, league={"hard": [5, 3, 0.6]})
log.close()
'''


def clean():
    sys.path.insert(0, os.path.join(ROOT, "python"))
    from yomi import db
    c = db.connect()
    for (sid,) in c.execute("SELECT id FROM stages WHERE dir=?", (REL,)).fetchall():
        for t in ("iters", "stage_matchups", "league_play", "iter_league", "stage_curve"):
            c.execute(f"DELETE FROM {t} WHERE stage_id=?", (sid,))
        c.execute("DELETE FROM stages WHERE id=?", (sid,))
    c.commit(); shutil.rmtree(OUT, ignore_errors=True)


def test_pinned_copy_writes_rows_to_the_database_only():
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import pinned
    from yomi import db
    clean()
    tmp = tempfile.mkdtemp()
    try:
        for f in pinned.closure():   # the copy a league stage runs
            os.makedirs(os.path.dirname(os.path.join(tmp, f)), exist_ok=True)
            shutil.copy(os.path.join(ROOT, "python", f), os.path.join(tmp, f))
        os.makedirs(OUT, exist_ok=True)
        open(os.path.join(tmp, "child.py"), "w").write(CHILD)
        env = dict(os.environ, YOMI_ROOT=DATA_ROOT)
        r = subprocess.run([sys.executable, os.path.join(tmp, "child.py"), tmp, OUT], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert not os.path.exists(os.path.join(OUT, "metrics.jsonl")), "the rows should be in the database, not a file"
        c = db.connect()
        pts = db.stage_points(OUT, c)
        assert [p["step"] for p in pts] == list(range(6)) and "p0_win" not in pts[2] and pts[3]["league"]["hard"] == [5, 3, 0.6]
        cur = db.stage_curves(c, only=[REL])[REL]
        assert cur["games"]["games"] == 60 and cur["config"] == {"a": 1} and cur["game"] == "full"
        assert c.execute("SELECT rows, last_step, status FROM stages WHERE dir=?", (REL,)).fetchone() == (6, 5, "running")
        assert c.execute("SELECT n, wins_a FROM stage_matchups m JOIN stages s ON s.id=m.stage_id WHERE s.dir=? AND label='all'", (REL,)).fetchone() == (60, 36)
        # a second run of the same folder starts fresh
        r = subprocess.run([sys.executable, os.path.join(tmp, "child.py"), tmp, OUT], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and c.execute("SELECT rows FROM stages WHERE dir=?", (REL,)).fetchone() == (6,)
    finally:
        shutil.rmtree(tmp, ignore_errors=True); clean()


def test_failed_write_goes_to_a_file_and_comes_back():
    sys.path.insert(0, os.path.join(ROOT, "python"))
    from yomi import db
    clean(); os.makedirs(OUT, exist_ok=True)
    try:
        w = db.StageWriter(OUT)
        w.append({"config": {}, "game": "full", "start": 1.0})
        real, w._ingest = w._ingest, (lambda rows: (_ for _ in ()).throw(RuntimeError("database is locked")))
        w.append({"step": 0, "t": 1.0, "kl": 0.1})   # fails: kept in the file
        assert os.path.exists(os.path.join(OUT, "metrics.jsonl"))
        w._ingest = real
        w.append({"step": 1, "t": 2.0, "kl": 0.2})   # succeeds: takes the kept row with it
        assert not os.path.exists(os.path.join(OUT, "metrics.jsonl"))
        assert [p["step"] for p in db.stage_points(OUT)] == [0, 1]
    finally:
        clean()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
