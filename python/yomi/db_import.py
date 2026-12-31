"""What enters the run database from files, and the database's command line.

    python -m yomi db catalog                 the nets in the stage folders, the queue's jobs, the research log, stages that finished (the supervisor does this
                                              between rounds)
    python -m yomi db import [--rebuild]      the metrics.jsonl / panel.jsonl history from before the trainers wrote the database themselves. Safe to run any time: a
                                              file is read from where the last import stopped. --rebuild starts over from the files (it keeps a copy of the old database)
    python -m yomi db status                  row counts, and for each island its rounds
    python -m yomi db parity                  compare the database with the files (rows per stage, nets, panel rows)
    python -m yomi db panel-has <tag>         exit code 0 if the held-out panel already holds that tag (scripts/arm.sh asks before scoring an arm)
    python -m yomi db next-round <island dir> <first round> <pop>   the first round without a finished main
    python -m yomi db forget <stage dir>      take a stage (its folder under data/full) out of the database, so that it can be run again
    python -m yomi db mark-archived <file> <host>   the nets listed in the file, one path per line, moved to the archive host
    python -m yomi db to-tables               move every finished stage still in the old JSON columns into the tables (safe to repeat, also while training)
"""
import contextlib, glob, hashlib, json, os, re, shutil, sys, time

from yomi import db as store
from yomi.db import connect, insert, rel_to


def read_text(path):
    return open(path, encoding="utf-8", errors="ignore").read()


# --- the files' present state, brought up to date between rounds ----------------------------------------------
def catalog(db=None):
    """The nets in each stage folder, the queue's jobs, the research log, which stages have finished (a last.pt appeared). Cheap; nothing here reads a metrics file."""
    db = db or connect()
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")   # waits for another writer here; a write after the first reads would fail at once ("database is locked") if someone had written in between
    rels = [r[0] for r in db.execute("SELECT dir FROM stages")]
    for sid, rel in db.execute("SELECT id, dir FROM stages WHERE status='running'").fetchall():
        if os.path.exists(os.path.join(store.F, rel, "last.pt")):
            db.execute("UPDATE stages SET status='done' WHERE id=?", (sid,))
    import_nets(db, rels, store._letters())
    import_snapshot_targets(db)
    import_exploit_states(db)
    import_jobs(db)
    import_experiments(db)
    db.commit()
    return db


NET_COLS = ("island", "round", "pop", "role", "kind", "bytes", "mtime", "has_belief", "state")


def import_nets(db, rels, letters):
    """Every .pt in the stage folders `rels`, and the nets outside them (base nets, seeds, samples). Only rows that changed are written, and sizes and times come with a folder's
    listing (2026-12-31, speed: a stat of each of the 4,200 nets and a write of its row took 1.2 s, several times a turn)."""
    known = {r[0]: r[1:] for r in db.execute(f"SELECT path,{','.join(NET_COLS)} FROM nets")}; seen = set()
    sql = (f"INSERT INTO nets(path,{','.join(NET_COLS)}) VALUES(?{',?' * len(NET_COLS)}) ON CONFLICT(path) DO UPDATE SET " + ", ".join(f"{c}=excluded.{c}" for c in NET_COLS))

    def listing(d):
        """{name: entry} of a folder, {} if there is none."""
        try:
            with os.scandir(d) as it:
                return {e.name: e for e in it}
        except OSError:
            return {}

    def put(path, entry, names, *what):
        row = lambda st: (*what, st.st_size, st.st_mtime, int(entry.name[:-3] + ".belief.bin" in names), "present")
        try:
            new = row(entry.stat())
            if new != known.get(path):
                new = row(os.stat(entry.path))   # new or changed: the file itself, as a listing can lag behind
        except OSError:
            return   # removed since the listing
        seen.add(path)
        if new != known.get(path):
            db.execute(sql, (path, *new)); known[path] = new

    def nets(d):
        names = listing(d); at = rel_to(d, store.ROOT)
        return names, [(f"{at}/{n}", e) for n, e in names.items() if n.endswith(".pt") and not n.startswith(".")]
    for rel in rels:
        island, rnd, pop, role, _ = store.classify(rel); names, found = nets(os.path.join(store.F, rel))
        for path, e in found:
            name = e.name[:-3]
            kind = "iter" if name.startswith("net-") else "ema-iter" if name.startswith("ema-0") else name
            put(path, e, names, letters.get(rel.split("/")[0], island), rnd, pop, role, kind)
    for d in [e.path for e in listing(store.F).values() if e.is_dir() and not e.name.startswith(".")] + [store.F]:
        names, found = nets(d)
        for path, e in found:
            if path not in known:
                put(path, e, names, "misc", None, None, "sample", e.name[:-3])
    db.executemany("UPDATE nets SET state='missing' WHERE path=?", [(p,) for p, r in known.items() if r[-1] == "present" and p not in seen])   # archived ones keep their state


def import_snapshot_targets(db):
    """Snapshots made before the table existed: their targets.json (inputs: files in, rows out; never removed)."""
    for f in glob.glob(os.path.join(store.F, "xexp", "e*-g*-c*", "targets.json")):
        stage = rel_to(os.path.dirname(f), store.F)
        if not db.execute("SELECT 1 FROM snapshot_targets WHERE stage=?", (stage,)).fetchone():
            with contextlib.suppress(OSError, ValueError, KeyError):
                for island in json.load(open(f))["targets"]:
                    insert(db, "snapshot_targets", stage, island, verb="INSERT OR IGNORE")


def import_exploit_states(db):
    """The .state files the exploiters wrote before they used the database (files in, rows out; a row newer than its file is not overwritten)."""
    for f in glob.glob(os.path.join(store.F, "*", "*exploiter*.state")) + glob.glob(os.path.join(store.F, "xexp", "e*.state")):
        key = rel_to(f, store.F).removesuffix(".state")
        r = db.execute("SELECT t FROM exploit_state WHERE key=?", (key,)).fetchone()
        if not r or os.path.getmtime(f) > (r[0] or 0) + 1:
            with contextlib.suppress(OSError, ValueError):
                store.save_exploit(key, json.load(open(f)), db, t=os.path.getmtime(f))


def import_jobs(db):
    """The test queue's scripts (inputs: they stay files) into the jobs table: state, description, and the script's facts (meta). A job's result lives in the
    table only (jobs.result, written by scripts/job_done.sh); an older .result file is read once if the row has none."""
    sys.path.insert(0, os.path.join(store.ROOT, "python"))
    import dashboard
    for state, pattern in (("pending", "queue/*.sh"), ("done", "queue/done/*.sh"), ("held", "queue/hold/*.sh")):
        for f in glob.glob(os.path.join(store.F, pattern)):
            job, lines = os.path.basename(f)[:-3], read_text(f).splitlines()
            description = "\n".join(l[2:] for l in lines[:6] if l.startswith("# ") and not l.startswith(("# owner", "# expect")))[:1500]
            expect, owner = (next((l.split(":", 1)[1].strip() for l in lines if l.startswith(f"# {key}")), None) for key in ("expect", "owner-session"))
            old = db.execute("SELECT result FROM jobs WHERE id=?", (job,)).fetchone()
            result, result_file = old[0] if old and old[0] else None, f[:-3] + ".result"
            if result is None and os.path.exists(result_file):
                result = read_text(result_file)[:4000]
            meta = json.dumps(dashboard.read_job(f, store.ROOT), default=str)
            db.execute("INSERT OR REPLACE INTO jobs(id, state, file, description, expect, owner, result, mtime, meta) VALUES(?,?,?,?,?,?,?,?,?)",
                       (job, state, rel_to(f, store.ROOT), description, expect, owner, result, os.path.getmtime(f), meta))
    # 2026-12-20: a job whose script was renamed or removed (and that never produced a result) left its row behind, with its old description, pending forever
    for job, f, result in db.execute("SELECT id, file, result FROM jobs").fetchall():
        if result is None and not os.path.exists(os.path.join(store.ROOT, f)):
            db.execute("DELETE FROM jobs WHERE id=?", (job,))


# --- the research log and the results notes: the dashboard's experiment history -------------------------------
def parse_research_log(text):
    """The research log's entries: [(day, title, tags, body)]. An entry starts at a '##'/'###' heading 'YYYY-MM-DD[ to MM-DD]: title'; its body runs to the next heading."""
    entries, body = [], None
    for line in text.splitlines():
        m = re.match(r"#{2,3} (\d{4}-\d{2}-\d{2})[^:]*:\s*(.+)$", line)
        if m:
            body = []
            entries.append((m.group(1), m.group(2).strip(), body))
        elif line.startswith("#"):
            body = None
        elif body is not None:
            body.append(line)
    return [(day, title, next((l[5:].strip() for l in lines if l.startswith("Tags:")), ""), "\n".join(lines).strip()) for day, title, lines in entries]


def parse_result_note(text):
    """A docs/results/*.md write-up: (day, title, body, jobs line), or None without a '# title' and a 'Date: YYYY-MM-DD' line."""
    lines = text.splitlines()

    def field(name, default=None):
        return next((l.split(":", 1)[1].strip() for l in lines if l.startswith(name + ":")), default)
    title, day = next((l[2:].strip() for l in lines if l.startswith("# ")), None), field("Date")
    if not title or not day or not re.match(r"\d{4}-\d{2}-\d{2}$", day):
        return None
    return day, title, "\n".join(l for l in lines if not l.startswith(("# ", "Date:"))).strip(), field("Jobs", "")


def jobs_named(text, jobs):
    """The queue jobs that a text names. An older job (0350-name, 0418q-name) is named by its number, alone or inside a range of fewer than 30 (0354-0358). A number that
    does not start with 0 may be a count, so a newer job is named by its whole id (1224-attr-transfer) or by its number with the letter (1227f)."""
    words = set(re.findall(r"\b\d{4}[a-z0-9]*\b", text))
    numbers = {w[:4] for w in words}
    for first, last in re.findall(r"\b(\d{4})-(\d{4})\b", text):
        if 0 < int(last) - int(first) < 30:
            numbers |= {f"{n:04d}" for n in range(int(first), int(last) + 1)}

    def named(job):
        code = job.split("-")[0]
        if code.startswith("0"):
            return code[:4] in numbers
        return job in text or (code in words and not code.isdigit())
    return {job for job in jobs if named(job)}


def import_experiments(db):
    """docs/research-log.md and docs/results/*.md (they stay files) into the experiments table, each entry with the ids of the queue jobs it names."""
    path = os.path.join(store.ROOT, "docs", "research-log.md")
    if not os.path.exists(path):
        return
    jobs = [r[0] for r in db.execute("SELECT id FROM jobs")]; notes = sorted(glob.glob(os.path.join(store.ROOT, "docs", "results", "*.md")))
    stamp = hashlib.md5(repr((sorted(jobs), [(f, os.path.getsize(f), os.path.getmtime(f)) for f in (path, *notes, __file__)])).encode()).hexdigest()
    was = db.execute("SELECT body FROM blobs WHERE name='experiments-from'").fetchone()
    if was and json.loads(was[0]) == stamp and db.execute("SELECT 1 FROM experiments LIMIT 1").fetchone():
        return   # nothing they come from has changed (2026-12-31, speed: 0.2 s of every catalog)
    db.execute("DELETE FROM experiments")
    for day, title, tags, body in parse_research_log(read_text(path)):
        insert(db, "experiments", day, title, tags, body, json.dumps(sorted(jobs_named(body, jobs))))
    for f in notes:   # one write-up per finished experiment
        if note := parse_result_note(read_text(f)):
            day, title, body, jobs_line = note
            insert(db, "experiments", day, title, "results: " + os.path.basename(f), body, json.dumps(sorted(jobs_named(jobs_line, jobs) | jobs_named(body, jobs))))
    insert(db, "blobs", "experiments-from", time.time(), json.dumps(stamp))


# --- the jsonl history ----------------------------------------------------------------------------------------
def new_lines(db, path):
    """What was appended to a jsonl file since the last import: (its lines, the offset to store with mark_read, whether the file is read from its start)."""
    row = db.execute("SELECT offset FROM import_state WHERE path=?", (path,)).fetchone()
    start = row[0] if row and row[0] <= os.path.getsize(path) else 0   # a file that got shorter is a new one
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read()
    end = data.rfind(b"\n") + 1   # only whole lines (a writer may be mid-line)
    return [line for line in data[:end].split(b"\n") if line.strip()], start + end, start == 0


def parsed(line):
    """A line's JSON, or None."""
    try:
        return json.loads(line)
    except ValueError:
        return None


def mark_read(db, path, end):
    insert(db, "import_state", path, end, os.path.getsize(path))


def stage_dirs():
    """The folders under data/full with a stage's metrics.jsonl."""
    out, islands = [], store.island_rels()
    for root, dirs, files in os.walk(store.F):
        rel = rel_to(root, store.F)
        if store.is_scratch(rel):
            dirs.clear()
        elif "metrics.jsonl" in files and rel != "." and rel not in islands:
            out.append(rel)
    return sorted(out)


def import_stage(db, rel, letters):
    """A stage's metrics.jsonl. Returns the number of new iteration rows."""
    path = os.path.join(store.F, rel, "metrics.jsonl")
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")   # the write lock before the offset is read: a trainer's own write-through and an importer never both take the same new bytes
    # a stage whose game mix does not cover exactly the bytes already imported (an older program imported some of its rows) is read again from the start
    seen = db.execute("SELECT o.offset, COALESCE(g.counted_to, c.counted_to) FROM import_state o LEFT JOIN stages s ON s.dir=? "
                      "LEFT JOIN stage_totals g ON g.stage_id=s.id LEFT JOIN stage_curve c ON c.stage_id=s.id WHERE o.path=?", (rel, path)).fetchone()
    if seen and seen[0] != seen[1]:
        db.execute("DELETE FROM import_state WHERE path=?", (path,))
    lines, end, from_start = new_lines(db, path)
    sid = store.stage_id(db, rel, letters)
    if from_start:
        store.clear_stage(db, sid)
    store.to_tables(db, sid)
    n = store.store_rows(db, sid, [o for o in map(parsed, lines) if o is not None], counted_to=end)
    # A stage that was ever seen finished stays done, whatever happens to its files later (archiving, cleaning): the supervisor's round
    # counter does not depend on last.pt still being there (2026-12-12: deleting old last.pt files restarted F at round 1).
    if ".broken" in rel:   # a folder renamed *.broken-<date> was set aside by hand
        db.execute("UPDATE stages SET status='broken' WHERE id=?", (sid,))
    elif os.path.exists(os.path.join(store.F, rel, "last.pt")):
        db.execute("UPDATE stages SET status='done' WHERE id=?", (sid,))
    else:
        db.execute("UPDATE stages SET status='running' WHERE id=? AND status IS NOT 'done'", (sid,))
    mark_read(db, path, end)
    return n


def import_island_summaries(db):
    """<island dir>/metrics.jsonl: the island's own per-round rows."""
    for letter, d in store.island_dirs().items():
        path = os.path.join(d, "metrics.jsonl")
        if os.path.exists(path):
            lines, end, from_start = new_lines(db, path)
            if from_start:
                db.execute("DELETE FROM round_stats WHERE island=?", (letter,))
            for o in map(parsed, lines):
                if o is not None and "step" in o:
                    store.ingest_round_row(db, letter, o)
            mark_read(db, path, end)


def import_exploit_results(db):
    """The exploiter results in the islands' logs."""
    for letter, d in store.island_dirs().items():
        if os.path.exists(d + ".log"):
            for rnd, pop, best in re.findall(r"round (\d+): exploiter vs (\w+) best ([\d.]+)", read_text(d + ".log")):
                insert(db, "exploit_results", letter, int(rnd), pop, float(best))


def import_panel(db):
    path = os.path.join(store.F, "panel.jsonl")
    if not os.path.exists(path):
        return
    lines, end, from_start = new_lines(db, path)
    if from_start:
        db.execute("DELETE FROM panel")
        db.execute("DELETE FROM panel_opp")
    for line_no, line in enumerate(lines, store.last_panel_line(db) + 1):
        rec = parsed(line)
        if rec is not None:
            store.insert_panel_row(db, line_no, rec, line.decode("utf-8", errors="replace"))
    mark_read(db, path, end)


def do_import(rebuild=False):
    """Bring the database up to date with the files."""
    if rebuild and os.path.exists(store.DB):
        # The database is authoritative (Cale 2026-12-13): it holds what the files cannot (finished stages, archived nets, forgotten stages).
        # A rebuild from the files loses that, so it keeps a copy of the old database first.
        shutil.copy(store.DB, store.DB + ".before-rebuild-" + time.strftime("%Y%m%d-%H%M%S"))
        for f in (store.DB, store.DB + "-wal", store.DB + "-shm"):
            if os.path.exists(f):
                os.remove(f)
    db, letters, rels = connect(), store._letters(), stage_dirs()
    t0, total = time.time(), 0
    for i, rel in enumerate(rels):
        total += import_stage(db, rel, letters)
        if i % 25 == 0:
            db.commit()
            print(f"  {i + 1}/{len(rels)} stages, {total} rows, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    import_island_summaries(db)
    import_exploit_results(db)
    import_panel(db)
    import_nets(db, rels, letters)
    import_jobs(db)
    import_experiments(db)
    insert(db, "import_state", "last_import", int(time.time()), 0)
    db.commit()
    print(f"imported {len(rels)} stage folders, {total} new rows in {time.time() - t0:.0f}s", file=sys.stderr)


# --- the command line -----------------------------------------------------------------------------------------
def status():
    db = connect()
    for t in ("stages", "iters", "stage_matchups", "stage_pairs", "iter_run", "iter_extra", "hub_calls", "league_opp", "stage_totals", "stage_tally",
              "league_play", "exploit_results", "round_stats", "panel", "panel_opp", "nets", "jobs"):
        print(f"{t:12s} {db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>10d}")
    print(f"database {os.path.getsize(store.DB) / 1e6:.0f} MB")
    for r in db.execute("""SELECT island, COUNT(DISTINCT round), MIN(round), MAX(round), SUM(role='main'), SUM(role LIKE '%exploiter%')
                           FROM stages WHERE round IS NOT NULL GROUP BY island ORDER BY island"""):
        print("  island %s: %d rounds (%s..%s), %d main stages, %d exploiter stages" % r)


def parity():
    """Prints where the files and the database differ. Returns the number of differences."""
    db, bad = connect(), 0
    for rel, rows in db.execute("SELECT dir, rows FROM stages"):
        with open(os.path.join(store.F, rel, "metrics.jsonl"), "rb") as f:
            n = sum(1 for line in f if b'"step"' in line[:40])
        if n != rows:
            bad += 1
            print(f"  rows differ: {rel}: file {n}, db {rows}")
    disk = {rel_to(f, store.ROOT) for rel in stage_dirs() for f in glob.glob(os.path.join(store.F, rel, "*.pt"))}
    known = {r[0] for r in db.execute("SELECT path FROM nets")}
    print(f"stage nets: disk {len(disk)}, in db {len(disk & known)}, missing from db {len(disk - known)}")
    in_file = sum(1 for _ in open(os.path.join(store.F, "panel.jsonl"), "rb"))
    in_db = db.execute("SELECT COUNT(*) FROM panel").fetchone()[0]
    print(f"panel rows: file {in_file}, db {in_db}")
    bad += len(disk - known) + (in_file != in_db)
    print("parity OK" if not bad else f"parity: {bad} differences")
    return bad


def forget(stage):
    db, rel = connect(), stage.replace("\\", "/")
    found = db.execute("SELECT id FROM stages WHERE dir=?", (rel,)).fetchone()
    if found:
        store.clear_stage(db, found[0])
        db.execute("DELETE FROM stages WHERE id=?", found)
        db.execute("DELETE FROM import_state WHERE path=?", (os.path.join(store.F, rel, "metrics.jsonl"),))
        db.commit()
    print("forgotten" if found else "not in the database")


def mark_archived(list_file, host):
    db, paths = connect(), [line.strip() for line in open(list_file)]
    n = sum(db.execute("UPDATE nets SET state='archived', archive=? WHERE path=?", (host, p)).rowcount for p in paths if p)
    db.commit()
    print(f"{n} nets marked archived")


def move_to_tables():
    db, n = connect(), 0
    for (sid,) in db.execute("SELECT id FROM stages WHERE status IN ('done', 'broken')").fetchall():
        n += store.to_tables(db, sid)
        if n % 20 == 0:
            db.commit()
    db.commit()
    print(f"{n} stages moved to the tables")


def main(argv=None):
    """argv[0] is the program (or "db"), argv[1] the command."""
    command, *args = list(sys.argv if argv is None else argv)[1:] or ["status"]
    if command in ("import", "migrate"):
        do_import("--rebuild" in args)
    elif command == "catalog":
        catalog()
    elif command == "panel-has":
        sys.exit(0 if store.panel_has(args[0]) else 1)
    elif command == "next-round":
        print(store.next_round(args[0], int(args[1]), args[2]))
    elif command == "forget":
        forget(args[0])
    elif command == "mark-archived":
        mark_archived(args[0], args[1])
    elif command == "to-tables":
        move_to_tables()
    elif command == "status":
        status()
    elif command == "parity":
        sys.exit(1 if parity() else 0)
    else:
        print(__doc__)
