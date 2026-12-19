"""The dashboard's file-based data, stored in the database (table file_parsed), so the dashboard reads the database and nothing else.

What lived only in files: mini-game and older runs (*.log, curve.json, summary.json, metrics.jsonl of folders the stages table does not hold), game batches
(part-*.jsonl.gz shards, imitation .res files), head-to-head ladders (data/full/ladder.json, data/full/exp/ladder*.json) and the test queue (job scripts, each
job's progress file and log tails). `sync()` parses what changed since the last sync with the dashboard's own parsers and stores the result; rows are never
removed when a file goes (the database is authoritative, a file may be deleted once it is in).

A one-off migration of files written before 2026-12-14 (python -m yomi sync). Writers do not go through here: they put their data in the database directly
(RunLog/StageWriter, panel.py, ladder.py and payoff_mix.py -> blobs, progress.py -> job_progress, the supervisor's queue runner -> job_log, job_done.sh -> jobs.result).
"""
import json, os, sys, time

from . import db as D

DATA = os.path.join(D.ROOT, "data")

TABLE = """CREATE TABLE IF NOT EXISTS file_parsed(rel TEXT PRIMARY KEY, kind TEXT, mtime REAL, size INTEGER, body TEXT);
CREATE INDEX IF NOT EXISTS file_parsed_kind ON file_parsed(kind);"""


def _dash():
    sys.path.insert(0, os.path.join(D.ROOT, "python"))
    import dashboard
    return dashboard


def ensure(db):
    db.executescript(TABLE)


def _put(db, rel, kind, mtime, size, body):
    old = db.execute("SELECT mtime, size, body FROM file_parsed WHERE rel=?", (rel,)).fetchone()
    if old and old[0] == mtime and old[1] == size and old[2] == body:
        return 0
    db.execute("INSERT OR REPLACE INTO file_parsed VALUES(?,?,?,?,?)", (rel, kind, mtime, size, body))
    return 1


def _stage_dirs(db):
    return {r[0] for r in db.execute("SELECT dir FROM stages")}


def _in_stages(rel_dir, stages):
    """rel_dir is relative to data/ ("full/league/r09-m1-main"); stages.dir is relative to data/full."""
    return rel_dir[5:] in stages if rel_dir.startswith("full/") else False


def sync(db=None):
    """Import every changed historical file; returns how many rows were written. A one-off migration (python -m yomi sync): nothing that is written now goes
    through here, the writers (trainers, ladder.py, progress.py, the supervisor's queue runner) write the database themselves."""
    dash = _dash()
    db = db or D.connect()
    ensure(db)
    stages = _stage_dirs(db)
    known = {r[0]: (r[1], r[2]) for r in db.execute("SELECT rel, mtime, size FROM file_parsed")}
    n = 0
    for d, dirs, files in os.walk(DATA):
        dirs[:] = [x for x in dirs if x not in dash.SKIP_DIRS]
        reld = os.path.relpath(d, DATA).replace("\\", "/")
        for fn in files:
            rel = (reld + "/" + fn) if reld != "." else fn
            if fn.startswith("part-") and fn.endswith(".jsonl.gz"):
                kind, parse = "shard", dash.parse_shard
            elif fn.endswith(".res"):
                kind, parse = "res", lambda p: dash.parse_res(p, DATA)
            elif fn == "train.log" and _in_stages(reld, stages):
                continue   # a stage's stdout: its curves are rows of the iters table
            elif fn.endswith(".log"):
                kind, parse = "log", dash.parse_log
            elif fn == "metrics.jsonl":
                if _in_stages(reld, stages):
                    continue
                kind, parse = "metrics", dash.parse_jsonl
            elif fn == "curve.json" or fn == "summary.json":
                kind, parse = ("curve" if fn == "curve.json" else "summary"), dash.parse_curve
            elif rel == "full/ladder.json" or (reld == "full/exp" and fn.startswith("ladder") and fn.endswith(".json")):
                kind, parse = "ladder", lambda p: {"ladder": json.load(open(p, encoding="utf-8"))}
            else:
                continue
            path = os.path.join(d, fn)
            try:
                st = os.stat(path)
            except OSError:
                continue
            if known.get(rel) == (st.st_mtime, st.st_size):
                continue
            try:
                v = parse(path)
            except Exception:   # a file mid-write or locked by its writer: the next sync retries
                continue
            n += _put(db, rel, kind, st.st_mtime, st.st_size, json.dumps(v, default=str))
    db.commit()
    return n


_parsed = {}   # rel -> ((mtime, size, len(body)), value): a poll every 2 s should not parse megabytes of JSON again


def rows(kinds, db=None):
    """(rel, kind, mtime, size, parsed value) of every stored row of these kinds."""
    db = db or D.connect()
    ensure(db)
    q = ",".join("?" * len(kinds))
    for rel, kind, mt, size, body in db.execute(f"SELECT rel, kind, mtime, size, body FROM file_parsed WHERE kind IN ({q})", list(kinds)):
        key = (mt, size, len(body))
        c = _parsed.get(rel)
        if c is None or c[0] != key:
            c = _parsed[rel] = (key, json.loads(body))
        yield rel, kind, mt, size, c[1]
    if "curve" in kinds:   # curves the mini-game trainers store themselves (blobs named <run>/curve.json)
        import dashboard
        for name, t, body in db.execute("SELECT name, t, body FROM blobs WHERE name LIKE '%/curve.json'"):
            yield name, "curve", t, len(body), dashboard.parse_curve_obj(json.loads(body))
