"""SQLite store for the league's run metadata (data/full/yomi.db): what the metrics.jsonl / panel.jsonl files, the round folders and
the queue folders say, as tables that can be queried. The database is the authority (Cale 2026-12-13); the old folders and jsonl files are
left as they are and `import` brings new rows in from them (incrementally: a jsonl file is read from the byte offset where the last import stopped).
Facts that only the database holds: a stage once seen finished stays done, a net moved to the archive host is `archived`, `forget` removes a stage.
`import --rebuild` starts over from the files, so it first copies the old database aside.

    python python/yomidb.py import          # mirror the files into the database (safe to run any time, also while training)
    python python/yomidb.py import --rebuild  # delete the database first
    python python/yomidb.py status          # row counts, and for each island its rounds and last stage
    python python/yomidb.py parity          # compare the database with the files (row counts per stage, nets, panel rows)

Tables:
  stages    one training/exploiter stage or experiment arm: island, round, pop, role, dir, config, first/last time, rows, last step, status
  iters     one row per logged step of a stage (the common columns; the rest of the numeric keys in `extra`, JSON)
  stage_matchups  per stage, summed over its steps: game label ('all' = the games.matchups of every row; the others from matchups_by, logged
            since 2026-12-11), character A vs B: games, wins of A, wins of B, draws
  league_play  per step: games and wins against each league opponent (the rows' "league" dict); exploit_results: the logs' "exploiter vs <pop> best x"
  round_stats  an island's own summary rows (<island dir>/metrics.jsonl): one per round and key
  panel     held-out panel rows (data/full/panel.jsonl); panel_opp has one row per opponent
  nets      every .pt in a stage folder: island, round, pop, role, kind (best, best-raw, last, ema, iter), size, belief sidecar, state
  jobs      the experiment queue (data/full/queue and queue/done): id, state, description, result text
  experiments  the research log's entries (docs/research-log.md), one row per heading: day, title, tags, body, and the queue jobs it names; the dashboard's experiment history
  import_state  the byte offset per jsonl file
"""
import glob, json, os, re, sqlite3, sys, time

# python/yomi/db.py -> the repo; a pinned copy of the code (data/code/<hash>/python/yomi/db.py) finds the repo by YOMI_ROOT
ROOT = os.path.abspath(os.environ["YOMI_ROOT"]) if os.environ.get("YOMI_ROOT") else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "full")
DB = os.path.join(F, "yomi.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS stages(
  id INTEGER PRIMARY KEY, dir TEXT UNIQUE, island TEXT, round INTEGER, pop TEXT, role TEXT, name TEXT,
  config TEXT, game TEXT, t_start REAL, t_first REAL, t_last REAL, rows INTEGER DEFAULT 0, last_step INTEGER, status TEXT);
CREATE INDEX IF NOT EXISTS stages_island ON stages(island, round, pop, role);
CREATE TABLE IF NOT EXISTS iters(
  stage_id INTEGER, step INTEGER, t REAL, seconds REAL, games INTEGER, decisions INTEGER, kl REAL, entropy REAL, p0_win REAL,
  belief_gain REAL, vs_hard REAL, vs_target REAL, field_mean REAL, field_min REAL, field_worst TEXT, eval_games INTEGER, extra TEXT,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stage_matchups(
  stage_id INTEGER, label TEXT, a TEXT, b TEXT, n INTEGER, wins_a INTEGER, wins_b INTEGER, draws INTEGER,
  PRIMARY KEY(stage_id, label, a, b)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stage_pairs(   -- 2026-12-18: self-play ("net vs net") games by both characters and both gems, summed over the stage
  stage_id INTEGER, c0 TEXT, g0 TEXT, c1 TEXT, g1 TEXT, n INTEGER, wins0 INTEGER, wins1 INTEGER, draws INTEGER,
  PRIMARY KEY(stage_id, c0, g0, c1, g1)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS iter_run(   -- 2026-12-18: the keys nearly every row has (what iters.extra held for them)
  stage_id INTEGER, step INTEGER, t REAL, play_seconds REAL, decisions_per_s REAL, draws REAL, wait_seconds REAL, update_seconds REAL, league_hard_share REAL, league_wr_hard REAL,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS iter_extra(stage_id INTEGER, step INTEGER, t REAL, key TEXT, value, PRIMARY KEY(stage_id, step, t, key)) WITHOUT ROWID;   -- the other keys of a row, one each (vs_<opponent>, dormant_l0, holdout_nll, ...)
CREATE TABLE IF NOT EXISTS hub_calls(   -- the hub's profile of a row's play call (seconds and counts), for the hub speed work
  stage_id INTEGER, step INTEGER, t REAL, total REAL, nets REAL, setup REAL, loop REAL, write REAL, wait REAL, gpu REAL, cpu REAL, build REAL, fill REAL, up REAL, netq REAL, post REAL, batches REAL, decisions REAL, worker_cpu REAL, hub_cpu REAL, local REAL, remote REAL, remote_games REAL, backups REAL, backup_wins REAL, aborted REAL, remote_dropped REAL, remote_pool REAL, gpu_timed REAL, gpu_in_ms REAL, gpu_run_ms REAL, gpu_wall_ms REAL,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS league_opp(stage_id INTEGER, step INTEGER, t REAL, opp TEXT, games INTEGER, wins INTEGER, rate REAL, PRIMARY KEY(stage_id, step, t, opp)) WITHOUT ROWID;   -- the row's league dict as logged: games, wins and the running win rate against each opponent
CREATE TABLE IF NOT EXISTS stage_totals(stage_id INTEGER PRIMARY KEY, games INTEGER, turns INTEGER, decisions INTEGER, errors INTEGER, unfinished INTEGER, counted_to INTEGER);   -- a stage's game mix summed over its steps; counted_to = metrics.jsonl byte offset it covers. A row here means the stage is stored in the table format
CREATE TABLE IF NOT EXISTS stage_tally(stage_id INTEGER, kind TEXT, key TEXT, a REAL, b REAL, c REAL, d REAL, PRIMARY KEY(stage_id, kind, key)) WITHOUT ROWID;   -- kind: gems, agents (a = count), chargems, chargemopp (seats, wins, decisive), gempairs (games, wins 0, wins 1, draws)
CREATE TABLE IF NOT EXISTS league_play(stage_id INTEGER, step INTEGER, opp TEXT, games INTEGER, wins INTEGER, PRIMARY KEY(stage_id, step, opp)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stage_curve(stage_id INTEGER PRIMARY KEY, games_json TEXT, counted_to INTEGER);   -- per-iteration game mix summed over the stage; counted_to = metrics.jsonl byte offset it covers
CREATE TABLE IF NOT EXISTS iter_league(stage_id INTEGER, t REAL, league TEXT, PRIMARY KEY(stage_id, t)) WITHOUT ROWID;   -- the row's league dict as logged: opponent -> [games, wins, running win rate]
CREATE TABLE IF NOT EXISTS exploit_results(island TEXT, round INTEGER, pop TEXT, best REAL, PRIMARY KEY(island, round, pop)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS round_stats(island TEXT, round INTEGER, t REAL, key TEXT, value REAL, text TEXT);
CREATE INDEX IF NOT EXISTS round_stats_i ON round_stats(island, round, key);
CREATE TABLE IF NOT EXISTS panel(
  id INTEGER PRIMARY KEY, line INTEGER UNIQUE, t REAL, tag TEXT, name TEXT, path TEXT, engine TEXT, arm TEXT, variant TEXT, raw TEXT, panel_mean REAL, held_out_mean REAL, worst TEXT, hard REAL);
CREATE INDEX IF NOT EXISTS panel_tag ON panel(tag, name);
CREATE INDEX IF NOT EXISTS panel_arm ON panel(arm, variant);
CREATE TABLE IF NOT EXISTS panel_opp(panel_id INTEGER, opp TEXT, win REAL, PRIMARY KEY(panel_id, opp)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS nets(
  path TEXT PRIMARY KEY, island TEXT, round INTEGER, pop TEXT, role TEXT, kind TEXT, bytes INTEGER, mtime REAL, has_belief INTEGER, state TEXT, archive TEXT);
CREATE INDEX IF NOT EXISTS nets_i ON nets(island, round, pop, role, kind);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, state TEXT, file TEXT, description TEXT, expect TEXT, owner TEXT, result TEXT, mtime REAL);
CREATE TABLE IF NOT EXISTS experiments(day TEXT, title TEXT, tags TEXT, body TEXT, jobs TEXT, PRIMARY KEY(day, title));   -- the research log's entries (import_experiments)
CREATE TABLE IF NOT EXISTS guests(island TEXT, round INTEGER, path TEXT, PRIMARY KEY(island, round, path));   -- cross-island guests: sent at round % 3 == 0 and kept in the island's pool for every later round (registry.guests)
CREATE TABLE IF NOT EXISTS thinned(path TEXT PRIMARY KEY, island TEXT, round INTEGER, twin TEXT, dist REAL, t REAL);   -- near-duplicate mains (python/yomi/thin.py)
CREATE TABLE IF NOT EXISTS pool_thin(island TEXT PRIMARY KEY, on_ INTEGER);   -- per island: 1 = pool_for leaves the thinned nets out (default off)
CREATE TABLE IF NOT EXISTS thin_keep(path TEXT PRIMARY KEY, t REAL);          -- thinned nets a cross-play check found different: never thinned again
CREATE TABLE IF NOT EXISTS char_opps(island TEXT PRIMARY KEY, beta REAL);   -- per island: beta > 0 draws league opponents by skill with the dealt character and gem (python/charskill.py; default off)
CREATE TABLE IF NOT EXISTS exploit_state(key TEXT PRIMARY KEY, cont TEXT, chunks INTEGER, iters INTEGER, gen INTEGER, since INTEGER, snap REAL, win_rate REAL, round INTEGER, t REAL);   -- an exploiter that trains across rounds (key: dir/reader-exploiter, dir/league-exploiter1, xexp/e1); was a .state file
CREATE TABLE IF NOT EXISTS exploit_hist(key TEXT, scope TEXT, ix INTEGER, win_rate REAL, PRIMARY KEY(key, scope, ix));   -- its win rates this run (scope '' = the run's own measure, else one target island)
CREATE TABLE IF NOT EXISTS exploit_snap(key TEXT, scope TEXT, win_rate REAL, PRIMARY KEY(key, scope));   -- the win rate of the last snapshot (scope '' or a target island)
CREATE TABLE IF NOT EXISTS exploit_target(key TEXT, ix INTEGER, island TEXT, PRIMARY KEY(key, ix));   -- a shared exploiter's current target set
CREATE TABLE IF NOT EXISTS snapshot_targets(stage TEXT, island TEXT, PRIMARY KEY(stage, island));   -- the islands a shared exploiter's snapshot joined (registry.pool_for)
CREATE TABLE IF NOT EXISTS shared_exploit(k INTEGER, gen INTEGER, chunk INTEGER, t REAL, stage TEXT, targets TEXT, iters INTEGER, status TEXT, win_rate REAL, per_target TEXT, PRIMARY KEY(k, gen, chunk));   -- python/shared_exploiter.py: one row per chunk of a shared exploiter (status: running, training, snapshot, dropped)
CREATE TABLE IF NOT EXISTS panel_sealed(name TEXT PRIMARY KEY, path TEXT, since REAL, retired REAL, note TEXT);   -- sealed panel members (python/panel_members.py): strong nets no pool contains; retired = unsealed, may join pools again
CREATE TABLE IF NOT EXISTS panel_gen(gen INTEGER PRIMARY KEY, t REAL, members TEXT, note TEXT, line INTEGER);   -- panel generations: a new one whenever the sealed set changes; line = the newest panel row then
CREATE TABLE IF NOT EXISTS archived(island TEXT PRIMARY KEY, t REAL);   -- islands hidden from the dashboard (python -m yomi archive); data and nets stay
CREATE TABLE IF NOT EXISTS job_progress(job_id TEXT PRIMARY KEY, t REAL, body TEXT);   -- python/progress.py writes here: {done, total, unit, stage, started, updated, finished}
CREATE TABLE IF NOT EXISTS job_log(job_id TEXT PRIMARY KEY, t REAL, body TEXT);        -- the supervisor streams a queue job's output here: JSON list of its last 200 lines
CREATE TABLE IF NOT EXISTS blobs(name TEXT PRIMARY KEY, t REAL, body TEXT);            -- small results other tools write and read (ladders, mixtures): JSON
CREATE TABLE IF NOT EXISTS import_state(path TEXT PRIMARY KEY, offset INTEGER, size INTEGER);
CREATE TABLE IF NOT EXISTS iter_hub(stage_id INTEGER, step INTEGER, prof TEXT, PRIMARY KEY(stage_id, step)) WITHOUT ROWID;   -- the hub's profile of the row's play call (seconds and counts, JSON), for the hub speed work
"""

COLS = ("seconds", "games", "decisions", "kl", "entropy", "p0_win", "belief_gain", "vs_hard", "vs_target", "field_mean", "field_min",
        "field_worst", "eval_games")
SKIP = {"step", "t", "matchups_by", "hub", "config", "league", "games"} | set(COLS)


def connect(path=DB):
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA synchronous=NORMAL"); db.execute("PRAGMA busy_timeout=30000")
    db.executescript(SCHEMA)
    if "archive" not in [r[1] for r in db.execute("PRAGMA table_info(nets)")]:   # a database made before nets.archive existed
        db.execute("ALTER TABLE nets ADD COLUMN archive TEXT")
    if "meta" not in [r[1] for r in db.execute("PRAGMA table_info(jobs)")]:
        db.execute("ALTER TABLE jobs ADD COLUMN meta TEXT")   # the job script's facts (comment, arms, progress log, ...), JSON
    if "blocks" not in [r[1] for r in db.execute("PRAGMA table_info(char_opps)")]:   # 2026-12-16: characters drawn per iteration (0 = all)
        db.execute("ALTER TABLE char_opps ADD COLUMN blocks INTEGER")
    if "raw" not in [r[1] for r in db.execute("PRAGMA table_info(panel)")]:   # a database made before panel.raw existed: re-read the panel file
        db.execute("ALTER TABLE panel ADD COLUMN raw TEXT"); db.execute("DELETE FROM import_state WHERE path LIKE '%panel.jsonl'")
    return db


def island_dirs():
    """letter -> directory (from registry.ISLANDS), plus the old league folders."""
    sys.path.insert(0, os.path.join(ROOT, "python"))   # registry.py is still a plain module there
    import registry
    d = {k: os.path.join(ROOT, v["dir"]) for k, v in registry.ISLANDS.items()}
    return d


STAGE_RE = re.compile(r"^r(\d+)-(.+)$")


def classify(rel):
    """data/full-relative stage folder -> (island, round, pop, role, name), by the folder's name."""
    parts = rel.replace("\\", "/").split("/")
    if len(parts) == 1:
        return "misc", None, None, None, rel
    top, leaf = parts[0], parts[-1]
    if top == "exp":
        return "exp", None, None, "arm", "/".join(parts[1:])
    m = STAGE_RE.match(leaf)
    if not m:
        return top, None, None, None, "/".join(parts[1:])
    rest = m.group(2)
    broken = ".broken" in rest
    rest = rest.split(".broken")[0]
    if rest.startswith("league-exploiter"):
        pop, role = "le" + (rest[len("league-exploiter"):] or "1"), "league-exploiter"
    elif rest.endswith("-exploiter"):
        pop, role = rest[:-len("-exploiter")], "exploiter"
    elif rest.endswith("-main"):
        pop, role = rest[:-len("-main")], "main"
    else:
        pop, role = rest, rest
    return top, int(m.group(1)), pop, role, leaf + (" (broken)" if broken else "")


def _letters():
    d = island_dirs()
    return {os.path.basename(v): k for k, v in d.items()}


def _ISLAND_DIRS():
    return {os.path.relpath(v, F).replace("\\", "/") for v in island_dirs().values()}   # their metrics.jsonl is the island's own round summary


def stage_dirs():
    out = []
    for root, dirs, files in os.walk(F):
        rel = os.path.relpath(root, F).replace("\\", "/")
        if rel.startswith("queue") or rel.startswith("smoke") or "_hub" in rel.split("/") or "_ema_eval" in rel.split("/"):   # smoke: the pinned-code smoke tests
            dirs[:] = []; continue
        if "metrics.jsonl" in files and rel != "." and rel not in _ISLAND_DIRS():
            out.append(rel)
    return sorted(out)


def _read_new(db, path):
    """Lines of a jsonl appended since the last import: (list of (lineno, obj)), new offset."""
    size = os.path.getsize(path)
    row = db.execute("SELECT offset FROM import_state WHERE path=?", (path,)).fetchone()
    off = row[0] if row else 0
    if off > size:
        off = 0
    out, n0 = [], 0
    with open(path, "rb") as f:
        f.seek(off)
        data = f.read()
    end = data.rfind(b"\n") + 1   # only whole lines (a writer may be mid-line)
    for line in data[:end].split(b"\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out, off + end, off


def add_counts(dst, src):
    """dst += src for numbers, and for the numbers inside one level of dicts (lists add element by element)."""
    for k, v in src.items():
        if isinstance(v, dict):
            d = dst.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = [a + b for a, b in zip(d[kk], vv)] if isinstance(vv, list) and kk in d else (d.get(kk, 0) + vv if not isinstance(vv, list) else list(vv))
        elif isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


RUN_KEYS = ("play_seconds", "decisions_per_s", "draws", "wait_seconds", "update_seconds", "league_hard_share", "league_wr_hard")
HUB_KEYS = ('total', 'nets', 'setup', 'loop', 'write', 'wait', 'gpu', 'cpu', 'build', 'fill', 'up', 'netq', 'post', 'batches', 'decisions', 'worker_cpu', 'hub_cpu', 'local', 'remote', 'remote_games', 'backups', 'backup_wins', 'aborted', 'remote_dropped', 'remote_pool', 'gpu_timed', 'gpu_in_ms', 'gpu_run_ms', 'gpu_wall_ms')


def put_extra(db, sid, step, t, extra, hub=None):
    """The keys of one iteration row that have no column of iters: the common ones in iter_run, the hub profile in hub_calls, the rest one row each in iter_extra."""
    run = [extra.get(k) for k in RUN_KEYS]
    if any(v is not None for v in run):
        db.execute("INSERT OR REPLACE INTO iter_run VALUES(?,?,?,?,?,?,?,?,?,?)", (sid, step, t, *run))
    for k, v in extra.items():
        if k not in RUN_KEYS:
            db.execute("INSERT OR REPLACE INTO iter_extra VALUES(?,?,?,?,?)", (sid, step, t, k, v))
    if hub:
        known = [hub.get(k) for k in HUB_KEYS]
        db.execute("INSERT OR REPLACE INTO hub_calls VALUES(?,?,?," + ",".join("?" * len(HUB_KEYS)) + ")", (sid, step, t, *known))
        for k, v in hub.items():
            if k not in HUB_KEYS and isinstance(v, (int, float)):
                db.execute("INSERT OR REPLACE INTO iter_extra VALUES(?,?,?,?,?)", (sid, step, t, "hub_" + k, v))


def ingest_row(db, sid, o, games, agg):
    """One logged iteration row (a dict with "step") into iters / iter_run / iter_extra / hub_calls / league_play / league_opp; its game mix is added to `games` and its matchups
    to `agg` (the caller stores both with flush_agg / flush_games: import_stage once per file, StageWriter once per row)."""
    extra = {k: v for k, v in o.items() if k not in SKIP and isinstance(v, (int, float, str)) and not isinstance(v, bool)}
    vals = [o.get(c) if not isinstance(o.get(c), (dict, list)) else None for c in COLS]
    db.execute("INSERT OR REPLACE INTO iters VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (sid, o["step"], o.get("t"), *vals[:3], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9], vals[10], vals[11], vals[12], None))
    put_extra(db, sid, o["step"], o.get("t"), extra, o.get("hub") if isinstance(o.get("hub"), dict) else None)
    for opp, v in (o.get("league") or {}).items():
        db.execute("INSERT OR REPLACE INTO league_play VALUES(?,?,?,?,?)", (sid, o["step"], opp, v[0], v[1]))
        if len(v) > 2:
            db.execute("INSERT OR REPLACE INTO league_opp VALUES(?,?,?,?,?,?,?)", (sid, o["step"], o.get("t"), opp, v[0], v[1], v[2]))
    g = o.get("games")
    if isinstance(g, dict):   # the per-iteration game mix, summed over the stage (what the dashboard shows as the stage's games)
        add_counts(games, {k: x for k, x in g.items() if k not in ("pairs", "matchups") and isinstance(x, (int, float, dict))})
        for k, v in (g.get("pairs") or {}).items():   # the self-play four-way table goes to stage_pairs (flush_agg)
            c = agg.setdefault(("pairs", k, ""), [0, 0, 0, 0])
            for i in range(4): c[i] += v[i]
    if isinstance(g, dict) and isinstance(g.get("matchups"), dict):
        for k, v in g["matchups"].items():
            if "|" in k:
                c = agg.setdefault(("all", *k.split("|", 1)), [0, 0, 0, 0]); c[0] += v[0]; c[1] += v[1]; c[2] += v[2]; c[3] += v[3] if len(v) > 3 else 0
    mb = o.get("matchups_by")
    if isinstance(mb, dict):
        for lb, cells in mb.items():
            for k, v in cells.items():
                if "|" in k:
                    c = agg.setdefault((lb, *k.split("|", 1)), [0, 0, 0, 0]); c[0] += v[0]; c[1] += v[1]; c[2] += v[2]; c[3] += v[3] if len(v) > 3 else 0


SCALARS = ("games", "turns", "decisions", "errors", "unfinished")


def flush_games(db, sid, games, counted_to=None):
    """Adds a batch's summed game mix (the `games` dict ingest_row filled) to the stage's stage_totals / stage_tally rows."""
    db.execute("""INSERT INTO stage_totals VALUES(?,?,?,?,?,?,?) ON CONFLICT(stage_id) DO UPDATE SET games=games+excluded.games, turns=turns+excluded.turns,
                  decisions=decisions+excluded.decisions, errors=errors+excluded.errors, unfinished=unfinished+excluded.unfinished,
                  counted_to=COALESCE(excluded.counted_to, counted_to)""", (sid, *[int(games.get(k, 0)) for k in SCALARS], counted_to))
    rows = []
    for kind, d in games.items():
        if kind in SCALARS or not isinstance(d, dict):
            continue
        for k, v in d.items():
            v = list(v) if isinstance(v, list) else [v]
            rows.append((sid, kind, k, *(v + [0] * 4)[:4]))
    db.executemany("""INSERT INTO stage_tally VALUES(?,?,?,?,?,?,?) ON CONFLICT(stage_id,kind,key) DO UPDATE SET a=a+excluded.a, b=b+excluded.b,
                      c=c+excluded.c, d=d+excluded.d""", rows)


def stage_games_of(db, sids):
    """{stage id: games dict} (the summed game mix in the shape ingest_row's `games` has) for stages stored in the table format."""
    out = {}
    ids = "(%s)" % ",".join(map(str, sids)) if sids else "(-1)"
    for sid, *vals in db.execute(f"SELECT stage_id, {', '.join(SCALARS)} FROM stage_totals WHERE stage_id IN {ids}"):
        out[sid] = dict(zip(SCALARS, vals)) if any(vals) else {}   # a stage that logged no games has an empty mix, as before
    for sid, kind, k, a, b, c, d in db.execute(f"SELECT stage_id, kind, key, a, b, c, d FROM stage_tally WHERE stage_id IN {ids}"):
        if sid not in out:
            continue
        if not out[sid]:
            out[sid].update(dict.fromkeys(SCALARS, 0))
        n = {"gempairs": 4, "chargems": 3, "chargemopp": 3}.get(kind)
        out[sid].setdefault(kind, {})[k] = int(a) if n is None else [int(x) for x in (a, b, c, d)[:n]]
    for sid, a, b, n, wa, wb, dr in db.execute(f"SELECT stage_id, a, b, n, wins_a, wins_b, draws FROM stage_matchups WHERE label='all' AND stage_id IN {ids}"):
        if sid in out:
            out[sid].setdefault("matchups", {})[f"{a}|{b}"] = [n, wa, wb, dr]
    return out


def to_tables(db, sid):
    """Moves a stage that is stored in the old JSON columns (iters.extra, iter_hub, iter_league, stage_curve) into the tables. Safe to repeat; the old rows stay until
    they are dropped. Only for a stage nothing is writing in the old format."""
    if db.execute("SELECT 1 FROM stage_totals WHERE stage_id=?", (sid,)).fetchone():
        return False
    ts = {}
    for step, t, ex in db.execute("SELECT step, t, extra FROM iters WHERE stage_id=?", (sid,)).fetchall():
        ts[t] = step
        if ex:
            put_extra(db, sid, step, t, json.loads(ex))
    for step, pj in db.execute("SELECT step, prof FROM iter_hub WHERE stage_id=?", (sid,)).fetchall():
        t = next((tt for tt, ss in ts.items() if ss == step), None)
        if t is not None:
            put_extra(db, sid, step, t, {}, json.loads(pj))
    for t, lj in db.execute("SELECT t, league FROM iter_league WHERE stage_id=?", (sid,)).fetchall():
        for opp, v in json.loads(lj).items():
            if t in ts:
                db.execute("INSERT OR REPLACE INTO league_opp VALUES(?,?,?,?,?,?,?)", (sid, ts[t], t, opp, *v[:3]))
    gj = db.execute("SELECT games_json, counted_to FROM stage_curve WHERE stage_id=?", (sid,)).fetchone()
    games = json.loads(gj[0]) if gj and gj[0] else {}
    games.pop("matchups", None)   # stage_matchups 'all' holds them
    flush_games(db, sid, games, gj[1] if gj else None)
    return True


def flush_agg(db, sid, agg):
    db.executemany("""INSERT INTO stage_pairs VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(stage_id,c0,g0,c1,g1) DO UPDATE SET n=n+excluded.n,
                      wins0=wins0+excluded.wins0, wins1=wins1+excluded.wins1, draws=draws+excluded.draws""",
                   [(sid, *k.split("|"), *v) for (lb, k, _), v in agg.items() if lb == "pairs"])
    agg = {k: v for k, v in agg.items() if k[0] != "pairs"}
    db.executemany("""INSERT INTO stage_matchups VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(stage_id,label,a,b) DO UPDATE SET n=n+excluded.n,
                      wins_a=wins_a+excluded.wins_a, wins_b=wins_b+excluded.wins_b, draws=draws+excluded.draws""",
                   [(sid, lb, a, b, *v) for (lb, a, b), v in agg.items()])


def import_stage(db, rel, letters):
    path = os.path.join(F, rel, "metrics.jsonl")
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")   # the write lock before the offset is read: a trainer's own write-through and an importer never both take the same new bytes
    top = rel.split("/")[0]
    island, rnd, pop, role, name = classify(rel)
    island = letters.get(top, island)
    # stage_curve / league_wr were added after the first imports (and an older program may have imported rows since): a stage whose game mix does not
    # cover exactly the bytes already imported is read again from the start
    st = db.execute("SELECT o.offset, COALESCE(g.counted_to, c.counted_to) FROM import_state o LEFT JOIN stages s ON s.dir=? LEFT JOIN stage_totals g ON g.stage_id=s.id LEFT JOIN stage_curve c ON c.stage_id=s.id WHERE o.path=?",
                    (rel, path)).fetchone()
    if st and st[0] != st[1]:
        db.execute("DELETE FROM import_state WHERE path=?", (path,))
    rows, end, off = _read_new(db, path)
    sid = db.execute("SELECT id FROM stages WHERE dir=?", (rel,)).fetchone()
    if sid is None:
        db.execute("INSERT INTO stages(dir,island,round,pop,role,name) VALUES(?,?,?,?,?,?)", (rel, island, rnd, pop, role, name))
        sid = db.execute("SELECT id FROM stages WHERE dir=?", (rel,)).fetchone()
    sid = sid[0]
    if off == 0:   # a re-read from the start: replace what the stage had
        for t in ("iters", "stage_matchups", "stage_pairs", "league_play", "iter_league", "stage_curve", "iter_run", "iter_extra", "hub_calls", "league_opp", "stage_totals", "stage_tally"):
            db.execute(f"DELETE FROM {t} WHERE stage_id=?", (sid,))
        db.execute("UPDATE stages SET rows=0 WHERE id=?", (sid,))
    n = 0; agg = {}
    to_tables(db, sid)
    games = {}
    for o in rows:
        if "step" not in o:   # the first line: config, game, start
            db.execute("UPDATE stages SET config=?, game=?, t_start=? WHERE id=?",
                       (json.dumps(o.get("config")), o.get("game"), o.get("start"), sid)); continue
        ingest_row(db, sid, o, games, agg)
        n += 1
    flush_games(db, sid, games, end)
    flush_agg(db, sid, agg)
    db.execute("""UPDATE stages SET rows = (SELECT COUNT(*) FROM iters WHERE stage_id=?), last_step = (SELECT MAX(step) FROM iters WHERE stage_id=?),
                  t_first = (SELECT MIN(t) FROM iters WHERE stage_id=?), t_last = (SELECT MAX(t) FROM iters WHERE stage_id=?) WHERE id=?""",
               (sid, sid, sid, sid, sid))
    done = os.path.exists(os.path.join(F, rel, "last.pt"))
    was = db.execute("SELECT status FROM stages WHERE id=?", (sid,)).fetchone()[0]
    # A stage that was ever seen finished stays done, whatever happens to its files later (archiving, cleaning): the supervisor's round
    # counter no longer depends on last.pt still being there (2026-12-12: deleting old last.pt files restarted F at round 1).
    # `yomidb.py forget <dir>` takes a stage out of the database when it is meant to be run again.
    status = "broken" if ".broken" in rel else "done" if (done or was == "done") else "running"   # a folder renamed *.broken-<date> was set aside by hand
    db.execute("UPDATE stages SET status=? WHERE id=?", (status, sid))
    db.execute("INSERT OR REPLACE INTO import_state VALUES(?,?,?)", (path, end, os.path.getsize(path)))
    return n


def ingest_round_row(db, letter, o):
    """An island's own summary row (<island dir>/metrics.jsonl): one round_stats row per key."""
    for k, v in o.items():
        if k in ("step", "t", "config", "game", "start"):
            continue
        if isinstance(v, bool):
            v = float(v)
        if isinstance(v, (int, float)):
            db.execute("INSERT INTO round_stats VALUES(?,?,?,?,?,NULL)", (letter, o["step"], o.get("t"), k, v))
        elif isinstance(v, str):
            db.execute("INSERT INTO round_stats VALUES(?,?,?,?,NULL,?)", (letter, o["step"], o.get("t"), k, v))


class StageWriter:
    """How a trainer logs: RunLog hands every row it is given to append(), and the row goes into the database (2026-12-13). The database is the only
    store; there is no metrics.jsonl any more unless YOMI_JSONL=1 asks for a copy. If a write fails (database locked or full) the row is kept in
    <out>/metrics.jsonl and goes in with the next row that succeeds, so no row is lost. A stage folder starts a fresh run: its old rows are cleared
    (a stage that was cut off restarts from scratch); an island folder keeps its rows across runs (round_stats)."""
    def __init__(self, out_dir):
        import threading
        self.out = os.path.abspath(out_dir)
        self.rel = os.path.relpath(self.out, F).replace("\\", "/")
        inside = not self.rel.startswith("..") and self.rel != "." and os.path.exists(DB)
        self.island = inside and self.rel in _ISLAND_DIRS()
        self.stage = inside and not self.island and not (self.rel.startswith(("queue", "smoke")) or "_hub" in self.rel.split("/") or "_ema_eval" in self.rel.split("/"))
        self.on = os.environ.get("YOMI_DB_WRITE", "1") != "0" and (self.island or self.stage)
        self.mirror = os.environ.get("YOMI_JSONL") == "1" or not self.on   # also keep a metrics.jsonl: asked for, or nowhere else to put the rows
        self.spool = os.path.join(self.out, "metrics.jsonl")
        self.db, self.letters, self.fails, self.lock, self.sid = None, None, 0, threading.Lock(), None
        if self.on and self.stage:
            self._try(self._start_run)

    def _connect(self):
        if self.db is None:
            self.db = sqlite3.connect(DB, timeout=30, check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL"); self.db.execute("PRAGMA synchronous=NORMAL"); self.db.execute("PRAGMA busy_timeout=30000")
            self.letters = _letters()
        return self.db

    def _stage_id(self, db):
        island, rnd, pop, role, name = classify(self.rel)
        island = self.letters.get(self.rel.split("/")[0], island)
        r = db.execute("SELECT id FROM stages WHERE dir=?", (self.rel,)).fetchone()
        if r is None:
            db.execute("INSERT INTO stages(dir,island,round,pop,role,name,status) VALUES(?,?,?,?,?,?,'running')", (self.rel, island, rnd, pop, role, name))
            r = db.execute("SELECT id FROM stages WHERE dir=?", (self.rel,)).fetchone()
        return r[0]

    def _start_run(self):
        db = self._connect(); db.execute("BEGIN IMMEDIATE")
        sid = self._stage_id(db)
        for t in ("iters", "stage_matchups", "stage_pairs", "league_play", "iter_league", "stage_curve", "iter_run", "iter_extra", "hub_calls", "league_opp", "stage_totals", "stage_tally"):
            db.execute(f"DELETE FROM {t} WHERE stage_id=?", (sid,))
        db.execute("UPDATE stages SET rows=0, last_step=NULL, t_first=NULL, t_last=NULL, config=NULL, status=? WHERE id=?",
                   ("broken" if ".broken" in self.rel else "running", sid))
        db.commit()
        if os.path.exists(self.spool) and not self.mirror:   # a leftover from an earlier run of this folder
            os.remove(self.spool)

    def _ingest(self, rows):
        db = self._connect(); db.execute("BEGIN IMMEDIATE")
        if self.island:
            letter = self.letters.get(self.rel)
            for o in rows:
                if "step" in o and letter:
                    ingest_round_row(db, letter, o)
            db.commit(); return
        sid = self._stage_id(db)
        to_tables(db, sid)   # a stage an older program began in the JSON format moves over first
        games = {}
        agg = {}
        for o in rows:
            if "step" not in o:
                db.execute("UPDATE stages SET config=?, game=?, t_start=? WHERE id=?", (json.dumps(o.get("config")), o.get("game"), o.get("start"), sid))
            else:
                ingest_row(db, sid, o, games, agg)
        flush_games(db, sid, games)
        flush_agg(db, sid, agg)
        db.execute("""UPDATE stages SET rows=(SELECT COUNT(*) FROM iters WHERE stage_id=?), last_step=(SELECT MAX(step) FROM iters WHERE stage_id=?),
                      t_first=(SELECT MIN(t) FROM iters WHERE stage_id=?), t_last=(SELECT MAX(t) FROM iters WHERE stage_id=?) WHERE id=?""", (sid, sid, sid, sid, sid))
        db.commit()

    def _try(self, fn, *a):
        try:
            fn(*a); self.fails = 0; return True
        except Exception as e:
            try:
                self.db.rollback()
            except Exception:
                pass
            self.fails += 1
            if self.fails in (1, 20):
                print(f"yomi db write failed ({self.rel}): {e!r}" + ("; rows go to metrics.jsonl for now" if self.fails == 20 else ""), flush=True)
            return False

    def finish(self):
        """The stage ran to its end (its last.pt is saved): status 'done' in the database. A stage re-run clears it again at its start."""
        if not (self.on and self.stage):
            return
        with self.lock:
            def mark():
                db = self._connect(); db.execute("BEGIN IMMEDIATE")
                db.execute("UPDATE stages SET status='done' WHERE id=?", (self._stage_id(db),)); db.commit()
            self._try(mark)

    def append(self, obj):
        """Store one row: a dict with "step" (an iteration) or the first {"config", "game", "start"} line."""
        with self.lock:
            ok = False
            if self.on:
                pending = []
                if os.path.exists(self.spool) and not self.mirror:   # rows an earlier failure left in the file go first
                    pending = [json.loads(l) for l in open(self.spool, encoding="utf-8") if l.strip()]
                ok = self._try(self._ingest, pending + [obj])
                if ok and pending:
                    os.remove(self.spool)
            if not ok or self.mirror:
                with open(self.spool, "a", encoding="utf-8") as f:
                    f.write(json.dumps(obj) + "\n")


def stage_points(out_dir, db=None):
    """The logged iteration rows of a stage folder, oldest first (what open(<out>/metrics.jsonl) used to give): from the database, else from the file."""
    rel = os.path.relpath(os.path.abspath(out_dir), F).replace("\\", "/")
    try:
        db = db or connect()
        if db.execute("SELECT 1 FROM stages WHERE dir=?", (rel,)).fetchone():
            pts = stage_curves(db, only=[rel])[rel]["points"]
            spool = os.path.join(out_dir, "metrics.jsonl")   # rows a failed write left in the file
            if os.path.exists(spool):
                pts += [json.loads(l) for l in open(spool, encoding="utf-8") if '"step"' in l]
            return pts
    except Exception:
        pass
    p = os.path.join(out_dir, "metrics.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if '"step"' in l] if os.path.exists(p) else []


def exploit_key(out, name):
    """The key of an exploiter's state: its league folder (relative to data/full) and its name (reader-exploiter, league-exploiter1, e1 in xexp)."""
    return os.path.relpath(os.path.abspath(out), F).replace("\\", "/") + "/" + name


def load_exploit(key, db=None):
    """An exploiter's state as a dict (cont, chunks, iters, gen, since, snap, win_rate, round, t, hist, hists, snaps, targets), or {} when it has none yet.
    Missing numbers are left out of the dict, as the old .state files left them out."""
    db = db or connect()
    r = db.execute("SELECT cont, chunks, iters, gen, since, snap, win_rate, round, t FROM exploit_state WHERE key=?", (key,)).fetchone()
    f = os.path.join(F, key + ".state")   # a stage still running the code from before the table existed keeps writing the file: a file newer than the row wins
    if os.path.exists(f) and (not r or os.path.getmtime(f) > (r[8] or 0) + 1):
        try:
            save_exploit(key, json.load(open(f)), db, t=os.path.getmtime(f))
            r = db.execute("SELECT cont, chunks, iters, gen, since, snap, win_rate, round, t FROM exploit_state WHERE key=?", (key,)).fetchone()
        except (OSError, ValueError):
            pass
    if not r:
        return {}
    out = {k: v for k, v in zip(("cont", "chunks", "iters", "gen", "since", "snap", "win_rate", "round", "t"), r) if v is not None}
    out.setdefault("cont", ""); out["snap"] = r[5]
    hist, hists = [], {}
    for scope, wr in db.execute("SELECT scope, win_rate FROM exploit_hist WHERE key=? ORDER BY scope, ix", (key,)):
        (hist if scope == "" else hists.setdefault(scope, [])).append(wr)
    out["hist"], out["hists"] = hist, hists
    out["snaps"] = {sc: wr for sc, wr in db.execute("SELECT scope, win_rate FROM exploit_snap WHERE key=? AND scope!=''", (key,))}
    tg = [i for (i,) in db.execute("SELECT island FROM exploit_target WHERE key=? ORDER BY ix", (key,))]
    out["targets"] = tg or None
    return out


def save_exploit(key, st, db=None, t=None):
    """Replace an exploiter's state (the dict load_exploit returns; the same keys the old .state files had)."""
    db = db or connect()
    with db:
        db.execute("INSERT OR REPLACE INTO exploit_state VALUES(?,?,?,?,?,?,?,?,?,?)", (key, st.get("cont") or "", st.get("chunks"), st.get("iters"), st.get("gen"), st.get("since"),
                                                                                    st.get("snap"), st.get("win_rate"), st.get("round"), t or time.time()))
        for t in ("exploit_hist", "exploit_snap", "exploit_target"):
            db.execute(f"DELETE FROM {t} WHERE key=?", (key,))
        db.executemany("INSERT INTO exploit_hist VALUES(?,?,?,?)", [(key, "", i, w) for i, w in enumerate(st.get("hist") or [])]
                       + [(key, sc, i, w) for sc, ws in (st.get("hists") or {}).items() for i, w in enumerate(ws)])
        db.executemany("INSERT INTO exploit_snap VALUES(?,?,?)", [(key, sc, w) for sc, w in (st.get("snaps") or {}).items()])
        db.executemany("INSERT INTO exploit_target VALUES(?,?,?)", [(key, i, t) for i, t in enumerate(st.get("targets") or [])])


def import_exploit_states(db):
    """The .state files the exploiters wrote before they used the database (files in, rows out; a row newer than its file is not overwritten)."""
    for f in glob.glob(os.path.join(F, "*", "*exploiter*.state")) + glob.glob(os.path.join(F, "xexp", "e*.state")):
        key = os.path.relpath(f, F).replace("\\", "/")[:-len(".state")]
        r = db.execute("SELECT t FROM exploit_state WHERE key=?", (key,)).fetchone()
        if r and os.path.getmtime(f) <= (r[0] or 0) + 1:
            continue
        try:
            save_exploit(key, json.load(open(f)), db, t=os.path.getmtime(f))
        except (OSError, ValueError):
            pass


def record_snapshot(stage, islands):
    """A shared exploiter's snapshot (stage xexp/e<K>-g<gen>-c<chunk>) and the islands whose pools take it."""
    db = connect()
    db.executemany("INSERT OR IGNORE INTO snapshot_targets VALUES(?,?)", [(stage, i) for i in islands])
    db.commit()


def import_snapshot_targets(db):
    """Snapshots made before the table existed: their targets.json (inputs: files in, rows out; never removed)."""
    for f in glob.glob(os.path.join(F, "xexp", "e*-g*-c*", "targets.json")):
        stage = os.path.relpath(os.path.dirname(f), F).replace("\\", "/")
        if db.execute("SELECT 1 FROM snapshot_targets WHERE stage=?", (stage,)).fetchone():
            continue
        try:
            for isl in json.load(open(f))["targets"]:
                db.execute("INSERT OR IGNORE INTO snapshot_targets VALUES(?,?)", (stage, isl))
        except (OSError, ValueError, KeyError):
            pass


def record_shared(k, gen, chunk, stage, targets, iters, status, win_rate=None, per_target=None):
    """A shared exploiter's chunk (python/shared_exploiter.py): written when it starts (status running) and again when it ends (training: keeps going, snapshot, dropped)."""
    db = connect()
    db.execute("INSERT OR REPLACE INTO shared_exploit VALUES(?,?,?,?,?,?,?,?,?,?)", (int(k), int(gen), int(chunk), time.time(), stage, json.dumps(list(targets)), int(iters), status,
                                                                                      None if win_rate is None else float(win_rate), json.dumps(per_target) if per_target else None))
    db.commit()


def sealed_members(db=None):
    """The active sealed panel members: [{name, path, since, note}], oldest first."""
    db = db or connect()
    return [dict(name=n, path=p, since=t, note=c or "") for n, p, t, c in db.execute("SELECT name, path, since, note FROM panel_sealed WHERE retired IS NULL ORDER BY since, name")]


def current_gen():
    """The current panel generation (1 = the first sealed set, 2026-12-16). Created from the sealed set when none is recorded yet."""
    db = connect()
    r = db.execute("SELECT gen FROM panel_gen ORDER BY gen DESC LIMIT 1").fetchone()
    if r:
        return r[0]
    mem = sealed_members(db)
    if not mem:
        return 0
    db.execute("INSERT OR IGNORE INTO panel_gen VALUES(1, ?, ?, ?, ?)", (time.time(), json.dumps([m["name"] for m in mem]), "first sealed set", db.execute("SELECT COALESCE(MAX(line),0) FROM panel").fetchone()[0]))
    db.commit()
    return 1


def new_gen(note=""):
    """Record that the sealed set changed: the next panel rows belong to a new generation."""
    db = connect()
    g = (db.execute("SELECT COALESCE(MAX(gen),0) FROM panel_gen").fetchone()[0] or 0) + 1
    db.execute("INSERT INTO panel_gen VALUES(?,?,?,?,?)", (g, time.time(), json.dumps([m["name"] for m in sealed_members(db)]), note,
                                                         db.execute("SELECT COALESCE(MAX(line),0) FROM panel").fetchone()[0]))
    db.commit()
    return g


def seal_member(name, path, note=""):
    db = connect()
    db.execute("INSERT OR REPLACE INTO panel_sealed(name, path, since, retired, note) VALUES(?,?,?,NULL,?)", (name, path, time.time(), note))
    db.commit()


def retire_member(name):
    db = connect()
    db.execute("UPDATE panel_sealed SET retired=? WHERE name=? AND retired IS NULL", (time.time(), name))
    db.commit()


def record_exploit(out_dir, rnd, pop, best):
    """An island round's exploiter result (what the log line 'round N: exploiter vs <pop> best X' says)."""
    db = connect()
    letter = _letters().get(os.path.basename(os.path.abspath(out_dir)))
    if letter:
        db.execute("INSERT OR REPLACE INTO exploit_results VALUES(?,?,?,?)", (letter, int(rnd), pop, float(best))); db.commit()


def sealed_rows(db, where="1", args=()):
    """[(id, tag, name, path, sealed score, panel generation)] of the panel rows that have a sealed score (from 2026-12-16), oldest first. The sealed score, the mean win rate
    against the sealed panel mains, is THE quality of a net (Cale 2026-12-21); the old panel_mean (Hard, bots, early nets) is history. Scores compare within a generation."""
    return [(i, tag, name, (path or "").replace("\\", "/"), float(s), str(g or "1")) for i, tag, name, path, s, g in db.execute(
        "SELECT id, tag, name, path, json_extract(raw,'$.sealed'), json_extract(raw,'$.panel_gen') FROM panel "
        f"WHERE raw LIKE '%\"sealed\"%' AND {where} ORDER BY id", args) if isinstance(s, (int, float))]


def add_panel_row(rec):
    """A held-out panel result (what panel.py used to append to data/full/panel.jsonl)."""
    db = connect(); db.execute("BEGIN IMMEDIATE")
    line_no = db.execute("SELECT COALESCE(MAX(line),0) FROM panel").fetchone()[0] + 1
    meta = {"t", "tag", "name", "path", "engine", "panel_mean", "held_out_mean", "worst", "hard", "xholdout_n"}
    cur = db.execute("INSERT INTO panel(line,t,tag,name,path,engine,arm,variant,raw,panel_mean,held_out_mean,worst,hard) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (line_no, rec.get("t"), rec.get("tag"), rec.get("name"), rec.get("path"), str(rec.get("engine")), *_arm(rec.get("tag")), json.dumps(rec),
                      rec.get("panel_mean"), rec.get("held_out_mean"), rec.get("worst"), rec.get("hard")))
    db.executemany("INSERT OR REPLACE INTO panel_opp VALUES(?,?,?)", [(cur.lastrowid, k, v) for k, v in rec.items() if k not in meta and isinstance(v, (int, float))])
    db.commit()


def panel_has(tag):
    return connect().execute("SELECT 1 FROM panel WHERE tag=? LIMIT 1", (tag,)).fetchone() is not None


def catalog(db=None):
    """Facts about files the database does not get from a trainer: the nets in each stage folder, the queue's jobs, which stages have finished
    (a last.pt appeared). Run by the supervisor between rounds (cheap); nothing here reads a metrics file."""
    db = db or connect()
    rels = [r[0] for r in db.execute("SELECT dir FROM stages")]
    letters = _letters()
    for sid, rel in db.execute("SELECT id, dir FROM stages WHERE status='running'").fetchall():
        if os.path.exists(os.path.join(F, rel, "last.pt")):
            db.execute("UPDATE stages SET status='done' WHERE id=?", (sid,))
    import_nets(db, rels, letters); import_snapshot_targets(db); import_exploit_states(db); import_jobs(db); import_experiments(db)
    db.commit()
    return db


def import_island_summaries(db, letters):
    """<island dir>/metrics.jsonl: the island's own per-round rows."""
    for letter, d in island_dirs().items():
        path = os.path.join(d, "metrics.jsonl")
        if not os.path.exists(path):
            continue
        rows, end, off = _read_new(db, path)
        if off == 0:
            db.execute("DELETE FROM round_stats WHERE island=?", (letter,))
        for o in rows:
            if "step" not in o:
                continue
            for k, v in o.items():
                if k in ("step", "t", "config", "game", "start"):
                    continue
                if isinstance(v, bool):
                    v = float(v)
                if isinstance(v, (int, float)):
                    db.execute("INSERT INTO round_stats VALUES(?,?,?,?,?,NULL)", (letter, o["step"], o.get("t"), k, v))
                elif isinstance(v, str):
                    db.execute("INSERT INTO round_stats VALUES(?,?,?,?,NULL,?)", (letter, o["step"], o.get("t"), k, v))
        db.execute("INSERT OR REPLACE INTO import_state VALUES(?,?,?)", (path, end, os.path.getsize(path)))


def import_exploit_results(db):
    for letter, d in island_dirs().items():
        lp = d + ".log"
        if not os.path.exists(lp):
            continue
        txt = open(lp, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r"round (\d+): exploiter vs (\w+) best ([\d.]+)", txt):
            db.execute("INSERT OR REPLACE INTO exploit_results VALUES(?,?,?,?)", (letter, int(m.group(1)), m.group(2), float(m.group(3))))


def _arm(tag):
    """Panel tag of an experiment arm 'exp-<arm>[-best|-ema]' -> (arm, variant); (None, None) for the island rows ('F-r07') and baselines."""
    m = re.match(r"^exp-(.+?)(?:-(best|ema))?$", tag or "")
    return (m.group(1), m.group(2) or "last") if m else (None, None)


def import_panel(db):
    path = os.path.join(F, "panel.jsonl")
    if not os.path.exists(path):
        return
    size = os.path.getsize(path)
    row = db.execute("SELECT offset FROM import_state WHERE path=?", (path,)).fetchone()
    off = row[0] if row else 0
    if off > size:
        off = 0
    if off == 0:
        db.execute("DELETE FROM panel"); db.execute("DELETE FROM panel_opp")
    with open(path, "rb") as f:
        f.seek(off); data = f.read()
    end = data.rfind(b"\n") + 1
    line_no = db.execute("SELECT COALESCE(MAX(line),0) FROM panel").fetchone()[0]
    meta = {"t", "tag", "name", "path", "engine", "panel_mean", "held_out_mean", "worst", "hard", "xholdout_n"}
    for line in data[:end].split(b"\n"):
        if not line.strip():
            continue
        line_no += 1
        try:
            o = json.loads(line)
        except ValueError:
            continue
        cur = db.execute("INSERT INTO panel(line,t,tag,name,path,engine,arm,variant,raw,panel_mean,held_out_mean,worst,hard) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (line_no, o.get("t"), o.get("tag"), o.get("name"), o.get("path"), str(o.get("engine")), *_arm(o.get("tag")), line.decode("utf-8", errors="replace"), o.get("panel_mean"),
                          o.get("held_out_mean"), o.get("worst"), o.get("hard")))
        db.executemany("INSERT OR REPLACE INTO panel_opp VALUES(?,?,?)",
                       [(cur.lastrowid, k, v) for k, v in o.items() if k not in meta and isinstance(v, (int, float))])
    db.execute("INSERT OR REPLACE INTO import_state VALUES(?,?,?)", (path, off + end, size))


def _put_net(db, row):
    db.execute("INSERT INTO nets(path,island,round,pop,role,kind,bytes,mtime,has_belief,state) VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET island=excluded.island, round=excluded.round, pop=excluded.pop, "
               "role=excluded.role, kind=excluded.kind, bytes=excluded.bytes, mtime=excluded.mtime, has_belief=excluded.has_belief, state='present'", row)


def import_nets(db, rels, letters):
    db.execute("UPDATE nets SET state='missing' WHERE state='present'")   # re-marked present below if the file is still there; archived ones keep their state
    for rel in rels:
        island, rnd, pop, role, name = classify(rel)
        island = letters.get(rel.split("/")[0], island)
        for f in glob.glob(os.path.join(F, rel, "*.pt")):
            b = os.path.basename(f)
            kind = "iter" if b.startswith("net-") else "ema-iter" if b.startswith("ema-0") else b[:-3]
            sidecar = f[:-3] + ".belief.bin"
            _put_net(db, (os.path.relpath(f, ROOT).replace("\\", "/"), island, rnd, pop, role, kind, os.path.getsize(f), os.path.getmtime(f),
                          int(os.path.exists(sidecar)), "present"))
    # nets outside stage folders (base nets, seeds, samples)
    for f in glob.glob(os.path.join(F, "*", "*.pt")) + glob.glob(os.path.join(F, "*.pt")):
        rel = os.path.relpath(f, ROOT).replace("\\", "/")
        if not db.execute("SELECT 1 FROM nets WHERE path=?", (rel,)).fetchone():
            _put_net(db, (rel, "misc", None, None, "sample", os.path.basename(f)[:-3], os.path.getsize(f), os.path.getmtime(f),
                          int(os.path.exists(f[:-3] + ".belief.bin")), "present"))


def import_jobs(db):
    """The test queue's scripts (inputs: they stay files) into the jobs table: state, description, and the script's facts (meta). A job's result lives in the
    table only (jobs.result, written by scripts/job_done.sh); an older .result file is read once if the row has none."""
    sys.path.insert(0, os.path.join(ROOT, "python"))
    import dashboard
    for state, pat in (("pending", "queue/*.sh"), ("done", "queue/done/*.sh"), ("held", "queue/hold/*.sh")):
        for f in glob.glob(os.path.join(F, pat)):
            txt = open(f, encoding="utf-8", errors="ignore").read()
            jid = os.path.basename(f)[:-3]
            desc = "\n".join(l[2:] for l in txt.splitlines()[:6] if l.startswith("# ") and not l.startswith(("# owner", "# expect")))[:1500]
            g = lambda key: next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith(f"# {key}")), None)
            old = db.execute("SELECT result FROM jobs WHERE id=?", (jid,)).fetchone()
            rtxt = old[0] if old and old[0] else None
            if rtxt is None:
                res = os.path.join(os.path.dirname(f), jid + ".result")
                rtxt = open(res, encoding="utf-8", errors="ignore").read()[:4000] if os.path.exists(res) else None
            meta = json.dumps(dashboard.read_job(f, ROOT), default=str)
            db.execute("INSERT OR REPLACE INTO jobs(id, state, file, description, expect, owner, result, mtime, meta) VALUES(?,?,?,?,?,?,?,?,?)",
                       (jid, state, os.path.relpath(f, ROOT).replace("\\", "/"), desc, g("expect"), g("owner-session"), rtxt, os.path.getmtime(f), meta))
    # 2026-12-20: a job whose script was renamed or removed (and that never produced a result) left its row behind, with its old description, pending forever
    for jid, f, res in db.execute("SELECT id, file, result FROM jobs").fetchall():
        if res is None and not os.path.exists(os.path.join(ROOT, f)):
            db.execute("DELETE FROM jobs WHERE id=?", (jid,))


def parse_research_log(text):
    """The research log's entries: [(day, title, tags, body)]. An entry starts at a '##'/'###' heading 'YYYY-MM-DD[ to MM-DD]: title'; its body runs to the next heading."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"#{2,3} (\d{4}-\d{2}-\d{2})[^:]*:\s*(.+)$", line)
        if m:
            cur = [m.group(1), m.group(2).strip(), []]; out.append(cur)
        elif line.startswith("#") and cur is not None:
            cur = None
        elif cur is not None:
            cur[2].append(line)
    rows = []
    for day, title, lines in out:
        body = "\n".join(lines).strip()
        tags = next((l[5:].strip() for l in lines if l.startswith("Tags:")), "")
        rows.append((day, title, tags, body))
    return rows


def parse_result_note(text):
    """A docs/results/*.md write-up: (day, title, body, jobs line), or None without a '# title' and a 'Date: YYYY-MM-DD' line."""
    lines = text.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), None)
    day = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Date:")), None)
    if not title or not day or not re.match(r"\d{4}-\d{2}-\d{2}$", day):
        return None
    jobs = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Jobs:")), "")
    body = "\n".join(l for l in lines if not l.startswith(("# ", "Date:")) or False).strip()
    return day, title, body, jobs


def import_experiments(db):
    """docs/research-log.md (an input file: it stays a file) into the experiments table, so the dashboard shows the history of experiments from the database.
    Each entry names the queue jobs it concerns by their numbers (0350, 0354-0358, ...): those job ids go in `jobs`."""
    path = os.path.join(ROOT, "docs", "research-log.md")
    if not os.path.exists(path):
        return
    rows = parse_research_log(open(path, encoding="utf-8", errors="ignore").read())
    ids = [r[0] for r in db.execute("SELECT id FROM jobs")]
    def named(body):
        found = set(re.findall(r"\b(\d{4})(?:[a-z0-9]*)\b", body)) | {f"{a:04d}" for a, b in ((int(x), int(y)) for x, y in re.findall(r"\b(\d{4})-(\d{4})\b", body)) if 0 < b - a < 30 for a in range(a, b + 1)}
        return sorted(i for i in ids if i.split("-")[0][:4] in found and i.split("-")[0][:1] == "0")
    db.execute("DELETE FROM experiments")
    for day, title, tags, body in rows:
        db.execute("INSERT OR REPLACE INTO experiments(day, title, tags, body, jobs) VALUES(?,?,?,?,?)", (day, title, tags, body, json.dumps(named(body))))
    for f in sorted(glob.glob(os.path.join(ROOT, "docs", "results", "*.md"))):   # one write-up per finished experiment
        got = parse_result_note(open(f, encoding="utf-8", errors="ignore").read())
        if got:
            day, title, body, jobs = got
            db.execute("INSERT OR REPLACE INTO experiments(day, title, tags, body, jobs) VALUES(?,?,?,?,?)",
                       (day, title, "results: " + os.path.basename(f), body, json.dumps(sorted(set(named(jobs) + named(body))))))


_last_import = [0.0]


def do_import(rebuild=False, quiet=False, min_age=0):
    """Bring the database up to date with the files. min_age: skip if the last import in this process was that many seconds ago or less."""
    if min_age and time.time() - _last_import[0] < min_age and os.path.exists(DB):
        return connect()
    _last_import[0] = time.time()
    if rebuild and os.path.exists(DB):
        # The database is authoritative (Cale 2026-12-13): it holds what the files cannot (finished stages, archived nets, forgotten stages).
        # A rebuild from the files loses that, so it keeps a copy of the old database first.
        import shutil
        shutil.copy(DB, DB + ".before-rebuild-" + time.strftime("%Y%m%d-%H%M%S"))
        for x in (DB, DB + "-wal", DB + "-shm"):
            if os.path.exists(x):
                os.remove(x)
    db = connect()
    letters = _letters()
    rels = stage_dirs()
    t0 = time.time(); total = 0
    for i, rel in enumerate(rels):
        total += import_stage(db, rel, letters)
        if i % 25 == 0 and not quiet:
            db.commit(); print(f"  {i + 1}/{len(rels)} stages, {total} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    import_island_summaries(db, letters); import_exploit_results(db); import_panel(db); import_nets(db, rels, letters); import_jobs(db); import_experiments(db)
    db.execute("INSERT OR REPLACE INTO import_state VALUES('last_import', ?, 0)", (int(time.time()),))
    db.commit()
    if not quiet:
        print(f"imported {len(rels)} stage folders, {total} new rows in {time.time() - t0:.0f}s", file=sys.stderr)
    return db


def _blob_name(name):
    name = str(name).replace("\\", "/")
    if os.path.isabs(name) or name[1:3] == ":/":
        name = os.path.relpath(name, os.path.join(ROOT, "data")).replace("\\", "/")
    return name[5:] if name.startswith("data/") else name


def blob_names(like):
    db = connect(); r = [x[0] for x in db.execute("SELECT name FROM blobs WHERE name LIKE ?", (like,))]; db.close()
    return r


def put_blob(name, obj):
    """Store a small result under a name (a path such as data/full/exp/mix/ladder.json is the name, no file is written)."""
    db = connect(); db.execute("INSERT OR REPLACE INTO blobs VALUES(?,?,?)", (_blob_name(name), time.time(), json.dumps(obj))); db.commit(); db.close()


def get_blob(name):
    db = connect(); r = db.execute("SELECT body FROM blobs WHERE name=?", (_blob_name(name),)).fetchone(); db.close()
    return json.loads(r[0]) if r else None


def set_progress(job_id, body):
    db = connect(); db.execute("INSERT OR REPLACE INTO job_progress VALUES(?,?,?)", (job_id, time.time(), json.dumps(body))); db.commit(); db.close()


def set_job_log(job_id, lines):
    db = connect(); db.execute("INSERT OR REPLACE INTO job_log VALUES(?,?,?)", (job_id, time.time(), json.dumps(lines[-200:]))); db.commit(); db.close()


def set_job_result(job_id, text):
    db = connect()
    if db.execute("UPDATE jobs SET result=? WHERE id=?", (text[:4000], job_id)).rowcount == 0:
        db.execute("INSERT INTO jobs(id, state, result, mtime) VALUES(?,?,?,?)", (job_id, "done", text[:4000], time.time()))
    db.commit(); db.close()


def get_job_log(job_id):
    db = connect(); r = db.execute("SELECT body FROM job_log WHERE job_id=?", (job_id,)).fetchone(); db.close()
    return json.loads(r[0]) if r else []


def panel_rows(db=None):
    """The rows of panel.jsonl in file order, as parsed JSON objects (exactly what was written)."""
    db = db or connect()
    return [json.loads(raw) for (raw,) in db.execute("SELECT raw FROM panel WHERE raw IS NOT NULL ORDER BY line")]


def stage_curves(db=None, only=None):
    """dir -> what dashboard.parse_jsonl returns for that stage's metrics.jsonl ({points, config, game, games, mby}), read from the database."""
    db = db or connect()
    out, ids = {}, {}
    sel = "" if only is None else " WHERE s.dir IN (%s)" % ",".join("?" * len(only))
    new = {r[0] for r in db.execute("SELECT t.stage_id FROM stage_totals t JOIN stages s ON s.id=t.stage_id" + sel, list(only or ()))}   # stages stored in the table format
    for sid, d, config, game, gj in db.execute("SELECT s.id, s.dir, s.config, s.game, g.games_json FROM stages s LEFT JOIN stage_curve g ON g.stage_id=s.id" + sel, list(only or ())):
        ids[sid] = d
        out[d] = {"points": [], "config": json.loads(config) if config else None, "game": game, "games": json.loads(gj) if gj else {}, "mby": {}}
        if sid in new:
            out[d]["games"] = {}
    inids = "(%s)" % ",".join(map(str, ids)) if ids else "(-1)"
    for sid, g in stage_games_of(db, sorted(new & set(ids))).items():
        out[ids[sid]]["games"] = g
    pr = {}
    for sid, c0, g0, c1, g1, n, w0, w1, dr in db.execute(f"SELECT stage_id, c0, g0, c1, g1, n, wins0, wins1, draws FROM stage_pairs WHERE stage_id IN {inids}"):
        pr.setdefault(sid, {})[f"{c0}|{g0}|{c1}|{g1}"] = [n, w0, w1, dr]
    for sid, pairs in pr.items():   # the gem tallies the charts read, from the self-play pairing
        import runlog
        g = out[ids[sid]]["games"]; g["pairs"] = pairs; runlog.derive_gems(g); g.pop("pairs")
    lg = {(sid, t): json.loads(j) for sid, t, j in db.execute(f"SELECT stage_id, t, league FROM iter_league WHERE stage_id IN {inids}")}
    ex = {}   # the table format: (stage, step, t) -> the row's extra keys, and its league dict {opp: [games, wins, rate]}
    nin = "(%s)" % ",".join(map(str, sorted(new & set(ids)))) if new & set(ids) else "(-1)"
    for sid, step, t, *vals in db.execute(f"SELECT stage_id, step, t, {', '.join(RUN_KEYS)} FROM iter_run WHERE stage_id IN {nin}"):
        ex[(sid, step, t)] = {k: v for k, v in zip(RUN_KEYS, vals) if v is not None}
    for sid, step, t, k, v in db.execute(f"SELECT stage_id, step, t, key, value FROM iter_extra WHERE stage_id IN {nin}"):
        ex.setdefault((sid, step, t), {})[k] = v
    for sid, step, t, opp, g, w, rate in db.execute(f"SELECT stage_id, step, t, opp, games, wins, rate FROM league_opp WHERE stage_id IN {nin}"):
        lg.setdefault((sid, t), {})[opp] = [g, w, rate]
    cols = ("t", "seconds", "games", "decisions", "kl", "entropy", "p0_win", "belief_gain", "vs_hard", "vs_target", "field_mean", "field_min", "field_worst", "eval_games")
    for row in db.execute("SELECT stage_id, step, t, seconds, games, decisions, kl, entropy, p0_win, belief_gain, vs_hard, vs_target, field_mean, field_min, "
                          "field_worst, eval_games, extra FROM iters WHERE stage_id IN " + inids + " ORDER BY stage_id, COALESCE(t, 0), step"):
        sid, step, extra = row[0], row[1], row[-1]
        pt = {"step": step}
        for c, v in zip(cols, row[2:-1]):
            if v is not None and not (isinstance(v, str) and len(v) >= 80):
                pt[c] = v
        for k, v in (json.loads(extra) if extra else ex.get((sid, step, row[2]), {})).items():
            if not (isinstance(v, str) and len(v) >= 80):
                pt[k] = v
        if (sid, row[2]) in lg:
            pt["league"] = lg[(sid, row[2])]
        out[ids[sid]]["points"].append(pt)
    for sid, lb, a, b, n, wa, wb, dr in db.execute("SELECT stage_id, label, a, b, n, wins_a, wins_b, draws FROM stage_matchups WHERE label<>'all' AND stage_id IN " + inids):
        out[ids[sid]]["mby"].setdefault(lb, {})[f"{a}|{b}"] = [wa, wb]
        if lb == "net vs net":   # the learner against its own current net: the self-play-only matchups (games, wins of A, wins of B, draws)
            out[ids[sid]].setdefault("sp", {})[f"{a}|{b}"] = [n, wa, wb, dr]
    for sid in pr:   # stages whose gem tallies come from the self-play pairing (stage_pairs); the older ones hold tallies pooled over every game kind
        out[ids[sid]]["gem_sp"] = True
    return out


def next_round(island_dir, first, pop, db=None):
    """The first round of an island without a finished main of population `pop` (the supervisor's round counter)."""
    rel = os.path.relpath(os.path.abspath(os.path.join(ROOT, island_dir)), F).replace("\\", "/")
    db = db or connect()
    n = first
    while db.execute("SELECT 1 FROM stages WHERE dir=? AND status='done'", (f"{rel}/r{n:02d}-{pop}-main",)).fetchone():
        n += 1
    return n


def stage_cells(db, rel, label="all"):
    """{"A|B": [games, wins A, wins B, draws]} of one stage folder (path relative to data/full, or absolute), summed over its steps."""
    rel = os.path.relpath(os.path.abspath(rel), F).replace("\\", "/") if os.path.isabs(rel) or rel.startswith(("data", ".")) else rel
    return {f"{a}|{b}": [n, wa, wb, dr] for a, b, n, wa, wb, dr in db.execute(
        "SELECT m.a, m.b, m.n, m.wins_a, m.wins_b, m.draws FROM stage_matchups m JOIN stages s ON s.id=m.stage_id WHERE s.dir=? AND m.label=?", (rel, label))}


def main_stages(db, island_dir):
    """[(round, dir)] of an island folder's main stages (any population), as the glob r*-*-main found them."""
    rel = os.path.relpath(os.path.abspath(island_dir), F).replace("\\", "/")
    return [(r, d) for r, d in db.execute("SELECT round, dir FROM stages WHERE dir LIKE ? AND role='main' AND status!='broken' ORDER BY round, dir", (rel + "/r%",))]


def status(db):
    for t in ("stages", "iters", "stage_matchups", "stage_pairs", "iter_run", "iter_extra", "hub_calls", "league_opp", "stage_totals", "stage_tally", "league_play", "exploit_results", "round_stats", "panel", "panel_opp", "nets", "jobs"):
        print(f"{t:12s} {db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>10d}")
    print(f"database {os.path.getsize(DB) / 1e6:.0f} MB")
    for r in db.execute("""SELECT island, COUNT(DISTINCT round), MIN(round), MAX(round), SUM(role='main'), SUM(role LIKE '%exploiter%')
                           FROM stages WHERE round IS NOT NULL GROUP BY island ORDER BY island"""):
        print("  island %s: %d rounds (%s..%s), %d main stages, %d exploiter stages" % r)


def parity(db):
    bad = 0
    # 1. rows per stage: the file's logged steps against the database
    for sid, rel, rows in db.execute("SELECT id, dir, rows FROM stages"):
        path = os.path.join(F, rel, "metrics.jsonl")
        n = 0
        with open(path, "rb") as f:
            for line in f:
                if line.startswith(b'{"step"') or (b'"step"' in line[:20]):
                    n += 1
        if n != rows:
            # lines whose "step" is not first; count properly
            n = sum(1 for line in open(path, "rb") if line.strip() and b'"step"' in line[:40])
        if n != rows:
            bad += 1; print(f"  rows differ: {rel}: file {n}, db {rows}")
    # 2. nets on disk against the table
    disk = {os.path.relpath(f, ROOT).replace("\\", "/") for rel in stage_dirs() for f in glob.glob(os.path.join(F, rel, "*.pt"))}
    indb = {r[0] for r in db.execute("SELECT path FROM nets")}
    print(f"stage nets: disk {len(disk)}, in db {len(disk & indb)}, missing from db {len(disk - indb)}"); bad += len(disk - indb)
    # 3. panel
    pl = sum(1 for _ in open(os.path.join(F, "panel.jsonl"), "rb"))
    pdb = db.execute("SELECT COUNT(*) FROM panel").fetchone()[0]
    print(f"panel rows: file {pl}, db {pdb}"); bad += pl != pdb
    print("parity OK" if not bad else f"parity: {bad} differences")
    return bad


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)   # argv[0] is the program (or "db"), argv[1] the command
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd in ("import", "migrate"):   # one-off: bring a pre-database metrics.jsonl / panel.jsonl history in. Nothing calls this any more; the trainers write the database.
        do_import("--rebuild" in argv)
    elif cmd == "catalog":   # the nets in the stage folders, the queue's jobs, stages that finished (the supervisor does this between rounds)
        catalog()
    elif cmd == "panel-has":   # panel-has <tag>: exit code 0 if the held-out panel already holds that tag (scripts/arm.sh asks before scoring an arm)
        sys.exit(0 if panel_has(argv[2]) else 1)
    elif cmd == "next-round":   # next-round <island dir> <first round> <pop>: the first round without a finished main (the supervisor's round counter)
        print(next_round(argv[2], int(argv[3]), argv[4]))
    elif cmd == "forget":   # forget <stage dir under data/full>: delete a stage from the database (and so run it again)
        db = connect(); sid = db.execute("SELECT id FROM stages WHERE dir=?", (argv[2].replace("\\", "/"),)).fetchone()
        if sid:
            for t in ("iters", "stage_matchups", "stage_pairs", "league_play", "iter_league", "stage_curve", "iter_run", "iter_extra", "hub_calls", "league_opp", "stage_totals", "stage_tally"):
                db.execute(f"DELETE FROM {t} WHERE stage_id=?", (sid[0],))
            db.execute("DELETE FROM stages WHERE id=?", (sid[0],)); db.execute("DELETE FROM import_state WHERE path=?", (os.path.join(F, argv[2], "metrics.jsonl"),)); db.commit()
        print("forgotten" if sid else "not in the database")
    elif cmd == "mark-archived":   # mark-archived <file with one net path per line> <archive name>: those nets moved to the archive host
        db = connect(); n = 0
        for line in open(argv[2]):
            p = line.strip()
            if p:
                n += db.execute("UPDATE nets SET state='archived', archive=? WHERE path=?", (argv[3], p)).rowcount
        db.commit(); print(f"{n} nets marked archived")
    elif cmd == "to-tables":   # move every finished stage still in the old JSON columns into the tables (safe to repeat, also while training)
        db = connect(); n = 0
        for (sid,) in db.execute("SELECT id FROM stages WHERE status IN ('done', 'broken')").fetchall():
            n += to_tables(db, sid)
            if n % 20 == 0:
                db.commit()
        db.commit(); print(f"{n} stages moved to the tables")
    elif cmd == "status":
        status(connect())
    elif cmd == "parity":
        sys.exit(1 if parity(connect()) else 0)
    else:
        print(__doc__)
