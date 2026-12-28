"""The run database (data/full/yomi.db, SQLite): every training stage's logged rows, the nets, the held-out panel, the exploiters' states and the
experiment queue. It is the authority (Cale 2026-12-13): the trainers write it directly, and facts such as "this stage finished" or "this net was
archived" are only here.

    connect()                      a connection; missing tables and columns are made
    StageWriter                    how a trainer's rows get in (python/runlog.py)
    stage_points, stage_curves     a stage's rows, as they were logged
    load_exploit, save_exploit     an exploiter's state between rounds
    add_panel_row, sealed_rows     panel results and the sealed score
    put_blob, get_blob             small results under a name

The tables are described in yomi/db_schema.py. Reading the old files in, and the command line (python -m yomi db ...), are in yomi/db_import.py.
"""
import contextlib, json, os, re, sqlite3, sys, threading, time

from yomi.db_schema import ADDED_COLUMNS, SCHEMA, STAGE_TABLES

# python/yomi/db.py -> the repo; a pinned copy of the code (data/code/<hash>/python/yomi/db.py) finds the repo by YOMI_ROOT
ROOT = os.path.abspath(os.environ["YOMI_ROOT"]) if os.environ.get("YOMI_ROOT") else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "full")
DB = os.path.join(F, "yomi.db")


# --- connections and paths ------------------------------------------------------------------------------------
def _open(path, **options):
    db = sqlite3.connect(path, timeout=30, **options)
    for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=30000", "journal_size_limit=268435456"):   # the log file goes back to 256 MB after a long reader
        db.execute(f"PRAGMA {pragma}")
    return db


def connect(path=DB):
    db = _open(path)
    db.executescript(SCHEMA)
    for table, column, kind in ADDED_COLUMNS:
        if column not in [r[1] for r in db.execute(f"PRAGMA table_info({table})")]:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            if (table, column) == ("panel", "raw"):   # the panel file has the text: read it again
                db.execute("DELETE FROM import_state WHERE path LIKE '%panel.jsonl'")
    return db


@contextlib.contextmanager
def saving():
    """A connection that is committed and closed at the end of the block."""
    db = connect()
    try:
        yield db
        db.commit()
    finally:
        db.close()


def insert(db, table, *values, verb="INSERT OR REPLACE"):
    return db.execute(f"{verb} INTO {table} VALUES({','.join('?' * len(values))})", values)


def id_list(ids):
    """Stage ids as the right side of an SQL IN."""
    return "(%s)" % ",".join(map(str, ids or [-1]))


def rel_to(path, start):
    """A path relative to a folder, with forward slashes: how the tables store paths (stages relative to F, nets and jobs to ROOT)."""
    return os.path.relpath(path, start).replace("\\", "/")


# --- islands and stage folders --------------------------------------------------------------------------------
def island_dirs():
    """letter -> directory (from registry.ISLANDS), plus the old league folders."""
    sys.path.insert(0, os.path.join(ROOT, "python"))   # registry.py is still a plain module there
    import registry
    return {letter: os.path.join(ROOT, island["dir"]) for letter, island in registry.ISLANDS.items()}


def _letters():
    """Folder name under data/full -> island letter."""
    return {os.path.basename(d): letter for letter, d in island_dirs().items()}


def island_rels():
    """The island folders relative to data/full. Their metrics.jsonl is the island's own round summary, not a stage's."""
    return {rel_to(d, F) for d in island_dirs().values()}


def is_scratch(rel):
    """Folders whose rows are never stored: the queue, the pinned code's smoke tests, the hub's and the EMA evals' work folders."""
    return rel.startswith(("queue", "smoke")) or not {"_hub", "_ema_eval"}.isdisjoint(rel.split("/"))


def classify(rel):
    """data/full-relative stage folder -> (island, round, pop, role, name), by the folder's name."""
    parts = rel.replace("\\", "/").split("/")
    if len(parts) == 1:
        return "misc", None, None, None, rel
    top, leaf, below = parts[0], parts[-1], "/".join(parts[1:])
    if top == "exp":
        return "exp", None, None, "arm", below
    m = re.match(r"^r(\d+)-(.+)$", leaf)
    if not m:
        return top, None, None, None, below
    kind, broken, _ = m.group(2).partition(".broken")
    if kind.startswith("league-exploiter"):
        pop, role = "le" + (kind[len("league-exploiter"):] or "1"), "league-exploiter"
    elif kind.endswith(("-exploiter", "-main")):
        pop, role = kind.rsplit("-", 1)
    else:
        pop, role = kind, kind
    return top, int(m.group(1)), pop, role, leaf + (" (broken)" if broken else "")


# --- logged rows into the tables ------------------------------------------------------------------------------
COLS = ("seconds", "games", "decisions", "kl", "entropy", "p0_win", "belief_gain", "vs_hard", "vs_target", "field_mean", "field_min",
        "field_worst", "eval_games")   # of iters
RUN_KEYS = ("play_seconds", "decisions_per_s", "draws", "wait_seconds", "update_seconds", "league_hard_share", "league_wr_hard")   # of iter_run
HUB_KEYS = ("total", "nets", "setup", "loop", "write", "wait", "gpu", "cpu", "build", "fill", "up", "netq", "post", "batches", "decisions",
            "worker_cpu", "hub_cpu", "local", "remote", "remote_games", "backups", "backup_wins", "aborted", "remote_dropped", "remote_pool",
            "gpu_timed", "gpu_in_ms", "gpu_run_ms", "gpu_wall_ms")   # of hub_calls
NOT_EXTRA = {"step", "t", "matchups_by", "hub", "config", "league", "games", *COLS}   # keys of a row that have a place of their own
NOT_STATS = ("step", "t", "config", "game", "start")   # keys of an island's summary row that are not statistics
SCALARS = ("games", "turns", "decisions", "errors", "unfinished")   # of stage_totals


def add_counts(dst, src):
    """dst += src for numbers, and for the numbers inside one level of dicts (lists add element by element)."""
    for k, v in src.items():
        if isinstance(v, dict):
            d = dst.setdefault(k, {})
            for kk, vv in v.items():
                if isinstance(vv, list):
                    d[kk] = [a + b for a, b in zip(d[kk], vv)] if kk in d else list(vv)
                else:
                    d[kk] = d.get(kk, 0) + vv
        elif isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


def put_extra(db, sid, step, t, extra, hub=None):
    """The keys of one iteration row that have no column of iters: the common ones in iter_run, the hub profile in hub_calls, the rest one row each in iter_extra."""
    run = [extra.get(k) for k in RUN_KEYS]
    if any(v is not None for v in run):
        insert(db, "iter_run", sid, step, t, *run)
    for k, v in extra.items():
        if k not in RUN_KEYS:
            insert(db, "iter_extra", sid, step, t, k, v)
    if hub:
        insert(db, "hub_calls", sid, step, t, *(hub.get(k) for k in HUB_KEYS))
        for k, v in hub.items():
            if k not in HUB_KEYS and isinstance(v, (int, float)):
                insert(db, "iter_extra", sid, step, t, "hub_" + k, v)


def ingest_row(db, sid, o, games, agg):
    """One logged iteration row (a dict with "step") into iters / iter_run / iter_extra / hub_calls / league_play / league_opp; its game mix is added to `games` and its matchups
    to `agg` (store_rows writes both with flush_games / flush_agg, once per batch of rows)."""
    step, t = o["step"], o.get("t")
    insert(db, "iters", sid, step, t, *(None if isinstance(o.get(c), (dict, list)) else o.get(c) for c in COLS), None)
    extra = {k: v for k, v in o.items() if k not in NOT_EXTRA and isinstance(v, (int, float, str)) and not isinstance(v, bool)}
    put_extra(db, sid, step, t, extra, o["hub"] if isinstance(o.get("hub"), dict) else None)
    for opp, v in (o.get("league") or {}).items():
        insert(db, "league_play", sid, step, opp, *v[:2])
        if len(v) > 2:
            insert(db, "league_opp", sid, step, t, opp, *v[:3])

    def tally(key, counts):   # games, wins, wins and (not in the oldest rows) draws
        total = agg.setdefault(key, [0, 0, 0, 0])
        total[0] += counts[0]
        total[1] += counts[1]
        total[2] += counts[2]
        total[3] += counts[3] if len(counts) > 3 else 0

    def tally_matchups(label, cells):
        for pair, counts in cells.items():
            if "|" in pair:
                tally((label, *pair.split("|", 1)), counts)
    mix = o.get("games")
    if isinstance(mix, dict):   # the per-iteration game mix, summed over the stage (what the dashboard shows as the stage's games)
        add_counts(games, {k: x for k, x in mix.items() if k not in ("pairs", "matchups") and isinstance(x, (int, float, dict))})
        for pair, counts in (mix.get("pairs") or {}).items():   # the self-play four-way table goes to stage_pairs
            tally(("pairs", pair, ""), counts)
        if isinstance(mix.get("matchups"), dict):
            tally_matchups("all", mix["matchups"])
    if isinstance(o.get("matchups_by"), dict):
        for label, cells in o["matchups_by"].items():
            tally_matchups(label, cells)


def flush_games(db, sid, games, counted_to=None):
    """Adds a batch's summed game mix (the `games` dict ingest_row filled) to the stage's stage_totals / stage_tally rows."""
    db.execute("""INSERT INTO stage_totals VALUES(?,?,?,?,?,?,?) ON CONFLICT(stage_id) DO UPDATE SET games=games+excluded.games, turns=turns+excluded.turns,
                  decisions=decisions+excluded.decisions, errors=errors+excluded.errors, unfinished=unfinished+excluded.unfinished,
                  counted_to=COALESCE(excluded.counted_to, counted_to)""", (sid, *[int(games.get(k, 0)) for k in SCALARS], counted_to))
    rows = []
    for kind, counts in games.items():
        if kind not in SCALARS and isinstance(counts, dict):
            for key, v in counts.items():
                v = list(v) if isinstance(v, list) else [v]
                rows.append((sid, kind, key, *(v + [0] * 4)[:4]))
    db.executemany("""INSERT INTO stage_tally VALUES(?,?,?,?,?,?,?) ON CONFLICT(stage_id,kind,key) DO UPDATE SET a=a+excluded.a, b=b+excluded.b,
                      c=c+excluded.c, d=d+excluded.d""", rows)


def flush_agg(db, sid, agg):
    """Adds a batch's matchups (the `agg` dict ingest_row filled) to the stage's stage_pairs / stage_matchups rows."""
    db.executemany("""INSERT INTO stage_pairs VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(stage_id,c0,g0,c1,g1) DO UPDATE SET n=n+excluded.n,
                      wins0=wins0+excluded.wins0, wins1=wins1+excluded.wins1, draws=draws+excluded.draws""",
                   [(sid, *pair.split("|"), *v) for (label, pair, _), v in agg.items() if label == "pairs"])
    db.executemany("""INSERT INTO stage_matchups VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(stage_id,label,a,b) DO UPDATE SET n=n+excluded.n,
                      wins_a=wins_a+excluded.wins_a, wins_b=wins_b+excluded.wins_b, draws=draws+excluded.draws""",
                   [(sid, label, a, b, *v) for (label, a, b), v in agg.items() if label != "pairs"])


def store_rows(db, sid, rows, counted_to=None):
    """Logged rows into a stage: its first line {"config", "game", "start"} and the iteration rows. Returns the number of iteration rows."""
    n, games, agg = 0, {}, {}
    for o in rows:
        if "step" in o:
            ingest_row(db, sid, o, games, agg)
            n += 1
        else:
            db.execute("UPDATE stages SET config=?, game=?, t_start=? WHERE id=?", (json.dumps(o.get("config")), o.get("game"), o.get("start"), sid))
    flush_games(db, sid, games, counted_to)
    flush_agg(db, sid, agg)
    db.execute("UPDATE stages SET (rows, last_step, t_first, t_last) = (SELECT COUNT(*), MAX(step), MIN(t), MAX(t) FROM iters WHERE stage_id=?) WHERE id=?", (sid, sid))
    return n


def ingest_round_row(db, letter, o):
    """An island's own summary row (<island dir>/metrics.jsonl): one round_stats row per key."""
    for k, v in o.items():
        if k not in NOT_STATS and isinstance(v, (int, float, str)):
            value, text = (None, v) if isinstance(v, str) else (float(v) if isinstance(v, bool) else v, None)
            insert(db, "round_stats", letter, o["step"], o.get("t"), k, value, text, verb="INSERT")


def stage_id(db, rel, letters):
    """The id of a stage folder; a new folder gets a row."""
    r = db.execute("SELECT id FROM stages WHERE dir=?", (rel,)).fetchone()
    if r:
        return r[0]
    island, rnd, pop, role, name = classify(rel)
    return db.execute("INSERT INTO stages(dir,island,round,pop,role,name,status) VALUES(?,?,?,?,?,?,'running')",
                      (rel, letters.get(rel.split("/")[0], island), rnd, pop, role, name)).lastrowid


def clear_stage(db, sid):
    """Takes out a stage's rows; the stage itself stays."""
    for table in STAGE_TABLES:
        db.execute(f"DELETE FROM {table} WHERE stage_id=?", (sid,))


def to_tables(db, sid):
    """Moves a stage that is stored in the old JSON columns (iters.extra, iter_hub, iter_league, stage_curve) into the tables. Safe to repeat; the old rows stay until
    they are dropped. Only for a stage nothing is writing in the old format."""
    if db.execute("SELECT 1 FROM stage_totals WHERE stage_id=?", (sid,)).fetchone():
        return False
    step_at, time_of = {}, {}   # t -> step, and each step's first t
    for step, t, extra in db.execute("SELECT step, t, extra FROM iters WHERE stage_id=?", (sid,)).fetchall():
        step_at[t] = step
        if extra:
            put_extra(db, sid, step, t, json.loads(extra))
    for t, step in step_at.items():
        time_of.setdefault(step, t)
    for step, profile in db.execute("SELECT step, prof FROM iter_hub WHERE stage_id=?", (sid,)).fetchall():
        if time_of.get(step) is not None:
            put_extra(db, sid, step, time_of[step], {}, json.loads(profile))
    for t, league in db.execute("SELECT t, league FROM iter_league WHERE stage_id=?", (sid,)).fetchall():
        if t in step_at:
            for opp, v in json.loads(league).items():
                insert(db, "league_opp", sid, step_at[t], t, opp, *v[:3])
    games, counted_to = db.execute("SELECT games_json, counted_to FROM stage_curve WHERE stage_id=?", (sid,)).fetchone() or (None, None)
    games = json.loads(games) if games else {}
    games.pop("matchups", None)   # stage_matchups 'all' holds them
    flush_games(db, sid, games, counted_to)
    return True


class StageWriter:
    """How a trainer logs: RunLog hands every row it is given to append(), and the row goes into the database (2026-12-13). The database is the only
    store; there is no metrics.jsonl any more unless YOMI_JSONL=1 asks for a copy. If a write fails (database locked or full) the row is kept in
    <out>/metrics.jsonl and goes in with the next row that succeeds, so no row is lost. A stage folder starts a fresh run: its old rows are cleared
    (a stage that was cut off restarts from scratch); an island folder keeps its rows across runs (round_stats)."""

    def __init__(self, out_dir):
        self.out = os.path.abspath(out_dir)
        self.rel = rel_to(self.out, F)
        inside = not self.rel.startswith("..") and self.rel != "." and os.path.exists(DB)
        self.island = inside and self.rel in island_rels()
        self.stage = inside and not self.island and not is_scratch(self.rel)
        self.on = os.environ.get("YOMI_DB_WRITE", "1") != "0" and (self.island or self.stage)
        self.mirror = os.environ.get("YOMI_JSONL") == "1" or not self.on   # also keep a metrics.jsonl: asked for, or nowhere else to put the rows
        self.spool = os.path.join(self.out, "metrics.jsonl")
        self.db, self.letters, self.fails, self.lock = None, None, 0, threading.Lock()
        if self.on and self.stage:
            self._try(self._start_run)

    def append(self, obj):
        """Store one row: a dict with "step" (an iteration) or the first {"config", "game", "start"} line."""
        with self.lock:
            stored = False
            if self.on:
                pending = []
                if os.path.exists(self.spool) and not self.mirror:   # rows an earlier failure left in the file go first
                    pending = [json.loads(line) for line in open(self.spool, encoding="utf-8") if line.strip()]
                stored = self._try(self._ingest, pending + [obj])
                if stored and pending:
                    os.remove(self.spool)
            if not stored or self.mirror:
                with open(self.spool, "a", encoding="utf-8") as f:
                    f.write(json.dumps(obj) + "\n")

    def finish(self):
        """The stage ran to its end (its last.pt is saved): status 'done' in the database. A stage re-run clears it again at its start."""
        if self.on and self.stage:
            with self.lock:
                self._try(self._mark_done)

    def _begin(self):
        """The connection, opened at the first use, with the write lock taken."""
        if self.db is None:
            self.db = _open(DB, check_same_thread=False)
            self.letters = _letters()
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def _start_run(self):
        db = self._begin()
        sid = stage_id(db, self.rel, self.letters)
        clear_stage(db, sid)
        db.execute("UPDATE stages SET rows=0, last_step=NULL, t_first=NULL, t_last=NULL, config=NULL, status=? WHERE id=?",
                   ("broken" if ".broken" in self.rel else "running", sid))
        db.commit()
        if os.path.exists(self.spool) and not self.mirror:   # a leftover from an earlier run of this folder
            os.remove(self.spool)

    def _ingest(self, rows):
        db = self._begin()
        if self.island:
            letter = self.letters.get(self.rel)
            for o in rows:
                if "step" in o and letter:
                    ingest_round_row(db, letter, o)
        else:
            sid = stage_id(db, self.rel, self.letters)
            to_tables(db, sid)   # a stage an older program began in the JSON format moves over first
            store_rows(db, sid, rows)
        db.commit()

    def _mark_done(self):
        db = self._begin()
        db.execute("UPDATE stages SET status='done' WHERE id=?", (stage_id(db, self.rel, self.letters),))
        db.commit()

    def _try(self, fn, *args):
        """Runs a write; False if it failed. Training goes on without the database, with a message at the first and the 20th failure in a row."""
        try:
            fn(*args)
            self.fails = 0
            return True
        except Exception as e:
            with contextlib.suppress(Exception):
                self.db.rollback()
            self.fails += 1
            if self.fails in (1, 20):
                print(f"yomi db write failed ({self.rel}): {e!r}" + ("; rows go to metrics.jsonl for now" if self.fails == 20 else ""), flush=True)
            return False


# --- a stage's rows, read back --------------------------------------------------------------------------------
def stage_points(out_dir, db=None):
    """The logged iteration rows of a stage folder, oldest first: from the database, else from its metrics.jsonl. Rows that a failed write left in the file count too."""
    rel, path, points = rel_to(os.path.abspath(out_dir), F), os.path.join(out_dir, "metrics.jsonl"), []
    with contextlib.suppress(Exception):
        points = stage_curves(db, only=[rel])[rel]["points"]
    if os.path.exists(path):
        points += [json.loads(line) for line in open(path, encoding="utf-8") if '"step"' in line]
    return points


def stage_curves(db=None, only=None):
    """dir -> what dashboard.parse_jsonl returns for that stage's metrics.jsonl ({points, config, game, games, mby}), read from the database."""
    db = db or connect()
    where, args = "", list(only or ())
    if only is not None:
        where = f" WHERE s.dir IN ({','.join('?' * len(args))})"
    tabled = {r[0] for r in db.execute("SELECT t.stage_id FROM stage_totals t JOIN stages s ON s.id=t.stage_id" + where, args)}   # the others are in the old JSON format
    out, by_id = {}, {}
    for sid, d, config, game, games in db.execute("SELECT s.id, s.dir, s.config, s.game, g.games_json FROM stages s LEFT JOIN stage_curve g ON g.stage_id=s.id" + where, args):
        by_id[sid] = out[d] = {"points": [], "config": json.loads(config) if config else None, "game": game,
                               "games": json.loads(games) if games and sid not in tabled else {}, "mby": {}}
    for sid, games in stage_games_of(db, sorted(tabled & set(by_id))).items():
        by_id[sid]["games"] = games
    _add_gem_tallies(db, by_id)
    _add_points(db, by_id, tabled)
    for sid, label, a, b, n, wins_a, wins_b, draws in db.execute(
            f"SELECT stage_id, label, a, b, n, wins_a, wins_b, draws FROM stage_matchups WHERE label<>'all' AND stage_id IN {id_list(by_id)}"):
        by_id[sid]["mby"].setdefault(label, {})[f"{a}|{b}"] = [wins_a, wins_b]
        if label == "net vs net":   # the learner against its own current net: the self-play-only matchups (games, wins of A, wins of B, draws)
            by_id[sid].setdefault("sp", {})[f"{a}|{b}"] = [n, wins_a, wins_b, draws]
    return out


def stage_games_of(db, sids):
    """{stage id: games dict} (the summed game mix in the shape ingest_row's `games` has) for stages stored in the table format."""
    out, ids = {}, id_list(sids)
    for sid, *totals in db.execute(f"SELECT stage_id, {', '.join(SCALARS)} FROM stage_totals WHERE stage_id IN {ids}"):
        out[sid] = dict(zip(SCALARS, totals)) if any(totals) else {}   # a stage that logged no games has an empty mix
    for sid, kind, key, *counts in db.execute(f"SELECT stage_id, kind, key, a, b, c, d FROM stage_tally WHERE stage_id IN {ids}"):
        if sid in out:
            games = out[sid]
            if not games:
                games.update(dict.fromkeys(SCALARS, 0))
            n = {"gempairs": 4, "chargems": 3, "chargemopp": 3}.get(kind)
            games.setdefault(kind, {})[key] = [int(x) for x in counts[:n]] if n else int(counts[0])
    for sid, a, b, *counts in db.execute(f"SELECT stage_id, a, b, n, wins_a, wins_b, draws FROM stage_matchups WHERE label='all' AND stage_id IN {ids}"):
        if sid in out:
            out[sid].setdefault("matchups", {})[f"{a}|{b}"] = counts
    return out


def _add_gem_tallies(db, by_id):
    """The gem tallies the charts read, from the self-play pairing (stage_pairs; "gem_sp" marks these stages). Older stages hold tallies pooled over every game kind."""
    pairs = {}
    for sid, c0, g0, c1, g1, *counts in db.execute(f"SELECT stage_id, c0, g0, c1, g1, n, wins0, wins1, draws FROM stage_pairs WHERE stage_id IN {id_list(by_id)}"):
        pairs.setdefault(sid, {})[f"{c0}|{g0}|{c1}|{g1}"] = counts
    if pairs:
        import runlog
    for sid, table in pairs.items():
        games = by_id[sid]["games"]
        games["pairs"] = table
        runlog.derive_gems(games)
        del games["pairs"]
        by_id[sid]["gem_sp"] = True


def _add_points(db, by_id, tabled):
    """The iteration rows, each as the dict that was logged (long texts left out)."""
    ids, new = id_list(by_id), id_list(tabled & set(by_id))
    league = {(sid, t): json.loads(j) for sid, t, j in db.execute(f"SELECT stage_id, t, league FROM iter_league WHERE stage_id IN {ids}")}
    for sid, t, opp, *play in db.execute(f"SELECT stage_id, t, opp, games, wins, rate FROM league_opp WHERE stage_id IN {new}"):
        league.setdefault((sid, t), {})[opp] = play
    extras = {}   # (stage, step, t) -> the row's keys that have no column in iters
    for sid, step, t, *run in db.execute(f"SELECT stage_id, step, t, {', '.join(RUN_KEYS)} FROM iter_run WHERE stage_id IN {new}"):
        extras[sid, step, t] = {k: v for k, v in zip(RUN_KEYS, run) if v is not None}
    for sid, step, t, k, v in db.execute(f"SELECT stage_id, step, t, key, value FROM iter_extra WHERE stage_id IN {new}"):
        extras.setdefault((sid, step, t), {})[k] = v
    for sid, step, t, *values, extra in db.execute(
            f"SELECT stage_id, step, t, {', '.join(COLS)}, extra FROM iters WHERE stage_id IN {ids} ORDER BY stage_id, COALESCE(t, 0), step"):
        logged = {k: v for k, v in zip(("t", *COLS), (t, *values)) if v is not None} | (json.loads(extra) if extra else extras.get((sid, step, t), {}))
        point = {"step": step, **{k: v for k, v in logged.items() if not (isinstance(v, str) and len(v) >= 80)}}
        if (sid, t) in league:
            point["league"] = league[sid, t]
        by_id[sid]["points"].append(point)


def stage_cells(db, rel, label="all"):
    """{"A|B": [games, wins A, wins B, draws]} of one stage folder (path relative to data/full, or absolute), summed over its steps."""
    if os.path.isabs(rel) or rel.startswith(("data", ".")):
        rel = rel_to(os.path.abspath(rel), F)
    return {f"{a}|{b}": counts for a, b, *counts in db.execute(
        "SELECT m.a, m.b, m.n, m.wins_a, m.wins_b, m.draws FROM stage_matchups m JOIN stages s ON s.id=m.stage_id WHERE s.dir=? AND m.label=?", (rel, label))}


def main_stages(db, island_dir):
    """[(round, dir)] of an island folder's main stages (any population)."""
    return db.execute("SELECT round, dir FROM stages WHERE dir LIKE ? AND role='main' AND status!='broken' ORDER BY round, dir",
                      (rel_to(os.path.abspath(island_dir), F) + "/r%",)).fetchall()


def next_round(island_dir, first, pop, db=None):
    """The first round of an island without a finished main of population `pop` (the supervisor's round counter)."""
    db, rel, n = db or connect(), rel_to(os.path.join(ROOT, island_dir), F), first
    while db.execute("SELECT 1 FROM stages WHERE dir=? AND status='done'", (f"{rel}/r{n:02d}-{pop}-main",)).fetchone():
        n += 1
    return n


def catalog(db=None):
    """Facts about files that no trainer writes: the nets in each stage folder, the queue's jobs, stages that finished (yomi/db_import.py)."""
    from yomi import db_import
    return db_import.catalog(db)


# --- exploiters -----------------------------------------------------------------------------------------------
STATE_COLS = ("cont", "chunks", "iters", "gen", "since", "snap", "win_rate", "round", "t")   # of exploit_state


def exploit_key(out, name):
    """The key of an exploiter's state: its league folder (relative to data/full) and its name (reader-exploiter, league-exploiter1, e1 in xexp)."""
    return rel_to(os.path.abspath(out), F) + "/" + name


def load_exploit(key, db=None):
    """An exploiter's state as a dict (cont, chunks, iters, gen, since, snap, win_rate, round, t, hist, hists, snaps, targets), or {} when it has none yet.
    Missing numbers are left out of the dict, as the old .state files left them out."""
    db = db or connect()

    def read():
        r = db.execute(f"SELECT {', '.join(STATE_COLS)} FROM exploit_state WHERE key=?", (key,)).fetchone()
        return dict(zip(STATE_COLS, r)) if r else {}
    row, f = read(), os.path.join(F, key + ".state")
    if os.path.exists(f) and (not row or os.path.getmtime(f) > (row["t"] or 0) + 1):   # a stage still running the code from before the table existed keeps writing the file: a file newer than the row wins
        with contextlib.suppress(OSError, ValueError):
            save_exploit(key, json.load(open(f)), db, t=os.path.getmtime(f))
            row = read()
    if not row:
        return {}
    state = {k: v for k, v in row.items() if v is not None}
    state.setdefault("cont", "")
    state["snap"] = row["snap"]
    hists = {"": []}
    for scope, win_rate in db.execute("SELECT scope, win_rate FROM exploit_hist WHERE key=? ORDER BY scope, ix", (key,)):
        hists.setdefault(scope, []).append(win_rate)
    state["hist"], state["hists"] = hists.pop(""), hists
    state["snaps"] = dict(db.execute("SELECT scope, win_rate FROM exploit_snap WHERE key=? AND scope!=''", (key,)).fetchall())
    state["targets"] = [island for (island,) in db.execute("SELECT island FROM exploit_target WHERE key=? ORDER BY ix", (key,))] or None
    return state


def save_exploit(key, st, db=None, t=None):
    """Replace an exploiter's state (the dict load_exploit returns; the same keys the old .state files had)."""
    db = db or connect()
    with db:
        insert(db, "exploit_state", key, st.get("cont") or "", *(st.get(k) for k in STATE_COLS[1:-1]), t or time.time())
        for table in ("exploit_hist", "exploit_snap", "exploit_target"):
            db.execute(f"DELETE FROM {table} WHERE key=?", (key,))
        hists = {"": st.get("hist") or [], **(st.get("hists") or {})}
        db.executemany("INSERT INTO exploit_hist VALUES(?,?,?,?)", [(key, scope, i, w) for scope, ws in hists.items() for i, w in enumerate(ws)])
        db.executemany("INSERT INTO exploit_snap VALUES(?,?,?)", [(key, scope, w) for scope, w in (st.get("snaps") or {}).items()])
        db.executemany("INSERT INTO exploit_target VALUES(?,?,?)", [(key, i, island) for i, island in enumerate(st.get("targets") or [])])


def record_exploit(out_dir, rnd, pop, best):
    """An island round's exploiter result (what the log line 'round N: exploiter vs <pop> best X' says)."""
    letter = _letters().get(os.path.basename(os.path.abspath(out_dir)))
    if letter:
        with saving() as db:
            insert(db, "exploit_results", letter, int(rnd), pop, float(best))


def record_snapshot(stage, islands):
    """A shared exploiter's snapshot (stage xexp/e<K>-g<gen>-c<chunk>) and the islands whose pools take it."""
    with saving() as db:
        db.executemany("INSERT OR IGNORE INTO snapshot_targets VALUES(?,?)", [(stage, i) for i in islands])


def record_shared(k, gen, chunk, stage, targets, iters, status, win_rate=None, per_target=None):
    """A shared exploiter's chunk (python/shared_exploiter.py): written when it starts (status running) and again when it ends (training: keeps going, snapshot, dropped)."""
    with saving() as db:
        insert(db, "shared_exploit", int(k), int(gen), int(chunk), time.time(), stage, json.dumps(list(targets)), int(iters), status,
               None if win_rate is None else float(win_rate), json.dumps(per_target) if per_target else None)


# --- the held-out panel ---------------------------------------------------------------------------------------
def last_panel_line(db):
    return db.execute("SELECT COALESCE(MAX(line),0) FROM panel").fetchone()[0]


def insert_panel_row(db, line, rec, raw):
    """A panel result into panel and panel_opp. The tag of an experiment arm, 'exp-<arm>[-best|-ema]', also gives arm and variant; island rows ('F-r07') and baselines have none."""
    m = re.match(r"^exp-(.+?)(?:-(best|ema))?$", rec.get("tag") or "")
    arm, variant = (m.group(1), m.group(2) or "last") if m else (None, None)
    row = db.execute("INSERT INTO panel(line,t,tag,name,path,engine,arm,variant,raw,panel_mean,held_out_mean,worst,hard) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (line, rec.get("t"), rec.get("tag"), rec.get("name"), rec.get("path"), str(rec.get("engine")), arm, variant, raw,
                      rec.get("panel_mean"), rec.get("held_out_mean"), rec.get("worst"), rec.get("hard"))).lastrowid
    not_opponents = {"t", "tag", "name", "path", "engine", "panel_mean", "held_out_mean", "worst", "hard", "xholdout_n"}
    db.executemany("INSERT OR REPLACE INTO panel_opp VALUES(?,?,?)", [(row, k, v) for k, v in rec.items() if k not in not_opponents and isinstance(v, (int, float))])


def add_panel_row(rec):
    """A held-out panel result (python/panel.py)."""
    with saving() as db:
        db.execute("BEGIN IMMEDIATE")
        insert_panel_row(db, last_panel_line(db) + 1, rec, json.dumps(rec))


def panel_rows(db=None):
    """Every panel result, oldest first, exactly as it was written."""
    return [json.loads(raw) for (raw,) in (db or connect()).execute("SELECT raw FROM panel WHERE raw IS NOT NULL ORDER BY line")]


def panel_has(tag):
    return connect().execute("SELECT 1 FROM panel WHERE tag=? LIMIT 1", (tag,)).fetchone() is not None


def sealed_rows(db, where="1", args=()):
    """[(id, tag, name, path, sealed score, panel generation)] of the panel rows that have a sealed score (from 2026-12-16), oldest first. The sealed score, the mean win rate
    against the sealed panel mains, is THE quality of a net (Cale 2026-12-21); the old panel_mean (Hard, bots, early nets) is history. Scores compare within a generation."""
    rows = db.execute("SELECT id, tag, name, path, json_extract(raw,'$.sealed'), json_extract(raw,'$.panel_gen') FROM panel "
                      f"WHERE raw LIKE '%\"sealed\"%' AND {where} ORDER BY id", args)
    return [(i, tag, name, (path or "").replace("\\", "/"), float(score), str(gen or "1")) for i, tag, name, path, score, gen in rows if isinstance(score, (int, float))]


def sealed_members(db=None):
    """The active sealed panel members: [{name, path, since, note}], oldest first."""
    rows = (db or connect()).execute("SELECT name, path, since, note FROM panel_sealed WHERE retired IS NULL ORDER BY since, name")
    return [dict(name=name, path=path, since=since, note=note or "") for name, path, since, note in rows]


def seal_member(name, path, note=""):
    with saving() as db:
        db.execute("INSERT OR REPLACE INTO panel_sealed(name, path, since, retired, note) VALUES(?,?,?,NULL,?)", (name, path, time.time(), note))


def retire_member(name):
    with saving() as db:
        db.execute("UPDATE panel_sealed SET retired=? WHERE name=? AND retired IS NULL", (time.time(), name))


def _add_gen(db, gen, members, note, verb="INSERT"):
    insert(db, "panel_gen", gen, time.time(), json.dumps([m["name"] for m in members]), note, last_panel_line(db), verb=verb)


def current_gen():
    """The current panel generation (1 = the first sealed set, 2026-12-16). Created from the sealed set when none is recorded yet."""
    with saving() as db:
        gen = db.execute("SELECT MAX(gen) FROM panel_gen").fetchone()[0]
        if gen is None and (members := sealed_members(db)):
            gen = 1
            _add_gen(db, gen, members, "first sealed set", verb="INSERT OR IGNORE")
        return gen or 0


def new_gen(note=""):
    """Record that the sealed set changed: the next panel rows belong to a new generation."""
    with saving() as db:
        gen = db.execute("SELECT COALESCE(MAX(gen),0) FROM panel_gen").fetchone()[0] + 1
        _add_gen(db, gen, sealed_members(db), note)
        return gen


# --- jobs and small results -----------------------------------------------------------------------------------
def set_progress(job_id, body):
    with saving() as db:
        insert(db, "job_progress", job_id, time.time(), json.dumps(body))


def set_job_log(job_id, lines):
    with saving() as db:
        insert(db, "job_log", job_id, time.time(), json.dumps(lines[-200:]))


def get_job_log(job_id):
    with saving() as db:
        r = db.execute("SELECT body FROM job_log WHERE job_id=?", (job_id,)).fetchone()
    return json.loads(r[0]) if r else []


def set_job_result(job_id, text):
    with saving() as db:
        if db.execute("UPDATE jobs SET result=? WHERE id=?", (text[:4000], job_id)).rowcount == 0:
            db.execute("INSERT INTO jobs(id, state, result, mtime) VALUES(?,?,?,?)", (job_id, "done", text[:4000], time.time()))


def _blob_name(name):
    name = str(name).replace("\\", "/")
    if os.path.isabs(name) or name[1:3] == ":/":
        name = rel_to(name, os.path.join(ROOT, "data"))
    return name.removeprefix("data/")


def put_blob(name, obj):
    """Store a small result under a name (a path such as data/full/exp/mix/ladder.json is the name, no file is written)."""
    with saving() as db:
        insert(db, "blobs", _blob_name(name), time.time(), json.dumps(obj))


def get_blob(name):
    with saving() as db:
        r = db.execute("SELECT body FROM blobs WHERE name=?", (_blob_name(name),)).fetchone()
    return json.loads(r[0]) if r else None


def blob_names(like):
    with saving() as db:
        return [name for (name,) in db.execute("SELECT name FROM blobs WHERE name LIKE ?", (like,))]
