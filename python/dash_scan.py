"""The dashboard's scan: every run, game batch, queue job and ladder as one structure (scan), cut down to what a page shows (slim). It all comes from the run database: the
trainers' rows, and what used to be files (python/yomi/legacy.py)."""
import json, os, time

from dash_files import add_counts, variant_of
from dash_islands import LIVE_SECONDS, archived_islands, is_island_run, islands_view, settledness
from yomi import db as yomidb, legacy

# ---- the runs ----

_curves = {}   # stage folder -> ((rows, last step, time of the last row, status), its curves): read again only when the stage changed


def _stage_curves():
    """{stage folder: its curves} from the database (what dash_files.parse_jsonl returns for a metrics.jsonl); {} if reading it fails."""
    try:
        db = yomidb.connect()
        state = {d: tuple(rest) for d, *rest in db.execute("SELECT dir, rows, last_step, t_last, status FROM stages")}
        changed = [d for d, s in state.items() if d not in _curves or _curves[d][0] != s]
        for k in range(0, len(changed), 40):
            fresh = yomidb.stage_curves(db, only=changed[k:k + 40])
            _curves.update({d: (state[d], fresh[d]) for d in changed[k:k + 40]})
        return {d: _curves[d][1] for d in state}
    except Exception as e:
        print("curves from the database failed:", e, flush=True)
        return {}


def _is_live(rid, mtime, now):
    """A row arrived lately, and the database says that the stage is running (or does not hold it)."""
    stage = _curves.get(rid) or _curves.get(rid.removeprefix("full/"))
    return now - mtime < LIVE_SECONDS and (stage is None or stage[0][3] == "running")


def _sources():
    """(path under data/, kind, time, value) of everything with curves or results. The former files come in the order a walk of data/ listed them, a folder's files before its
    subfolders: when a .log and a curve.json of one run have as many points, the later one wins."""
    for d, curves in _stage_curves().items():
        yield f"full/{d}/metrics.jsonl", "metrics", _curves[d][0][2] or 0, curves
    files = legacy.rows(["log", "metrics", "curve", "summary"])
    for rel, kind, mtime, _, value in sorted(files, key=lambda f: (f[0].split("/")[:-1], f[0].split("/")[-1])):
        yield rel, kind, mtime, value


def _run_of(rel, kind):
    """(run id, the name of its source) of a former file."""
    folder = os.path.dirname(rel)
    return {"log": (rel[:-4], "log"), "metrics": (folder, "metrics.jsonl"), "curve": (folder, "curve.json"), "summary": (folder + " exact CFR+", "summary.json")}[kind]


def _matchup_table(rid, value):
    """An island stage's character matchups by game type, with "all" for every game: {game type: {"A|B": [wins of A, wins of B]}}."""
    if not is_island_run(rid):
        return None
    every = (value.get("games") or {}).get("matchups", {})
    return {**value.get("mby", {}), "all": {pair: v[1:3] for pair, v in every.items()}}


def _add_run(runs, rel, kind, mtime, value):
    """Adds a source's curve to the runs. The same run can appear as a live .log and as an end-of-run curve.json: the fuller one is kept."""
    rid, source = _run_of(rel, kind)
    points, old = value.get("points", []), runs.get(rid) or {}
    if not points:
        return
    if old and (len(old["points"]) > len(points) or len(old["points"]) == len(points) and old["source"] == "metrics.jsonl"):
        old["mtime"] = max(old["mtime"], mtime)
        return
    exact = source == "summary.json" or "value_p0" in points[0] and "avg_exploitability" not in points[0]
    runs[rid] = {"id": rid, "variant": variant_of(rel), "source": source, "file": rel, "mtime": mtime, "points": points,
                 "config": value.get("config") or old.get("config"), "game": value.get("game") or old.get("game"), "mby": _matchup_table(rid, value),
                 "kind": "cfr" if exact else "train"}


def _add_island_summaries(runs):
    """Each league island's own summary run (one point per round: exploit_best, field_mean, league exploiter results, ...) from round_stats."""
    try:
        db = yomidb.connect()
        for letter, path in yomidb.island_dirs().items():
            folder = os.path.relpath(path, yomidb.F).replace("\\", "/")
            rid, file = "full/" + folder, folder + "/metrics.jsonl"
            if rid in runs:
                continue
            rounds = {}
            for rnd, t, key, value in db.execute("SELECT round, t, key, value FROM round_stats WHERE island=? AND value IS NOT NULL ORDER BY rowid", (letter,)):
                rounds.setdefault(rnd, {"step": rnd, "t": t})[key] = value
            if rounds:
                points = [rounds[r] for r in sorted(rounds)]
                runs[rid] = {"id": rid, "variant": variant_of(file), "source": "metrics.jsonl", "file": file, "mtime": max(p["t"] or 0 for p in points),
                             "points": points, "config": None, "game": None, "mby": None, "kind": "train"}
    except Exception as e:
        print("island summaries from the database failed:", e, flush=True)


_summaries = {}   # id(points) -> (points, their summary): made again only when the database hands over a new list


def _summary(points):
    """The best and last exploitability of a curve, its metrics, and each metric's last and highest value."""
    kept = _summaries.get(id(points))
    if kept is not None and kept[0] is points:
        return kept[1]
    number = lambda v: isinstance(v, (int, float))
    exact, average = ([p[k] for p in points if number(p.get(k))] for k in ("exploitability", "avg_exploitability"))
    metrics, last, highest = set(), {}, {}
    for p in points:
        for k, v in p.items():
            if number(v):
                metrics.add(k)
                if v == v:
                    last[k] = v
                    if k not in highest or v > highest[k]:
                        highest[k] = v
            elif isinstance(v, str):
                last[k] = v
    out = {"best": min(exact + average, default=None), "last": exact[-1] if exact else None, "last_avg": average[-1] if average else None,
           "metrics": sorted(metrics - {"step", "t"}), "lastv": last, "maxv": highest}
    if len(_summaries) > 3000:
        _summaries.clear()
    _summaries[id(points)] = (points, out)
    return out


# ---- game batches ----

_imported = [None, {}]   # fingerprint of the rows, their sums by folder
_game_history = {}   # batch id -> [(time, games)] of the last two minutes, for the live games/s


def _imported_batches():
    """Game counts of the imported batch shards and imitation .res files, summed by folder. Those rows never change once imported, so the sum is made
    again only when their number or newest row changes (one SQL query tells)."""
    fingerprint = yomidb.connect().execute("SELECT COUNT(*), MAX(mtime), SUM(size) FROM file_parsed WHERE kind IN ('shard','res')").fetchone()
    if _imported[0] == fingerprint:
        return _imported[1]
    batches = {}
    for rel, kind, mtime, size, value in legacy.rows(["shard", "res"]):
        folder = os.path.dirname(rel)
        key, name = (folder, "validation") if kind == "shard" else ("imitation:" + folder, "imitation")
        b = batches.setdefault(key, {"id": folder, "kind": name, "shards": 0, "mtime": 0, "first": mtime, "bytes": 0})
        b["shards"] += 1; b["bytes"] += size
        b["mtime"], b["first"] = max(b["mtime"], mtime), min(b["first"], mtime)
        add_counts(b, {k: v for k, v in value.items() if k != "error"})
    _imported[:] = [fingerprint, batches]
    return batches


def _logged_batch(rid, mtime, value):
    """The games that a trainer logged itself: self-play ("net vs ..."), or the mix of an imitation trainer's dataset."""
    games = value["games"]
    selfplay = any("net" in a for a in games.get("agents", {}))
    return dict(games, id=rid, kind="training" if selfplay else "imitation", shards=0, bytes=0, mtime=mtime, first=mtime, sp=value.get("sp"), gem_sp=bool(value.get("gem_sp")),
                data=str((value.get("config") or {}).get("data") or "").replace("\\", "/"))


def _drop_repeated_mixes(batches, root):
    """An imitation trainer's logged mix repeats its dataset's own .res files: it goes when those are here too."""
    imitation = {key: b for key, b in batches.items() if b["kind"] == "imitation"}
    folders = {b["id"] for b in imitation.values() if b["shards"]}
    for key, b in imitation.items():
        data = os.path.relpath(os.path.join(os.path.dirname(root), b.get("data") or "-"), root).replace("\\", "/")
        if not b["shards"] and data in folders:
            del batches[key]


def _games_per_second(b, now):
    history = _game_history.setdefault(b["id"], [])
    games = b.get("games", 0)
    if not history or history[-1][1] != games:
        history.append((now, games))
    history[:] = [h for h in history if now - h[0] < 120] or history[-1:]
    (t0, n0), (t1, n1) = history[0], history[-1]
    return (n1 - n0) / (t1 - t0) if b["live"] and t1 > t0 else None


# ---- the test queue and the research log ----

def _log_tail(lines):
    lines = [line.strip() for line in lines if line.strip()]
    return {"tail": [line[:400] for line in lines[-3:]], "done": any(" done:" in line or line.endswith(" done") for line in lines), "failed": any("failed" in line for line in lines)}


def _jobs(db):
    progress = {job: json.loads(body) for job, body in db.execute("SELECT job_id, body FROM job_progress")}
    logs = {job: dict(_log_tail(json.loads(body)), mtime=t) for job, body, t in db.execute("SELECT job_id, body, t FROM job_log")}
    for jid, state, mtime, meta in db.execute("SELECT id, state, mtime, meta FROM jobs"):
        job = dict(json.loads(meta) if meta else {}, id=jid, state="queued" if state == "pending" else state, mtime=mtime or 0)
        if jid in progress:
            job["prog"] = progress[jid]
        if jid in logs:
            job["log"] = logs[jid]
            if job.get("progress_log"):
                job["progress"] = {"tail": logs[jid]["tail"], "mtime": logs[jid]["mtime"]}
        yield job


def _panel_row(row):
    """A held-out panel run's numbers and names; each sealed main is a series of its own ("vs E-r14")."""
    return {**{k: v for k, v in row.items() if isinstance(v, (int, float, str)) and k != "path"}, **{"vs " + n: v for n, v in (row.get("sealed_by") or {}).items()}}


def _ladders(db):
    """The head-to-head ladders of experiment arms: the older ones were files, python/ladder.py stores its own in blobs."""
    stored = [(rel, mtime, value.get("ladder")) for rel, _, mtime, _, value in legacy.rows(["ladder"], db) if rel.startswith("full/exp/")]
    stored += [(name, t, json.loads(body)) for name, t, body in db.execute("SELECT name, t, body FROM blobs WHERE name LIKE 'full/exp/ladder%.json'")]
    return {os.path.basename(name)[:-5]: dict(ladder, mtime=t) for name, t, ladder in stored if ladder and "h2h" in ladder}


def experiments(root=None):
    """The test queue (jobs and their progress), the held-out panel's results and head-to-head ladders of experiment arms."""
    db = yomidb.connect()
    return {"jobs": list(_jobs(db)), "panel": [_panel_row(row) for row in yomidb.panel_rows()], "ladders": _ladders(db)}


def history_rows():
    """The research log's entries and docs/results write-ups (table experiments), newest first, each with the stored results of the queue jobs it names."""
    db = yomidb.connect()
    results = {job: {"id": job, "state": state, "result": result} for job, state, result in db.execute("SELECT id, state, result FROM jobs WHERE result IS NOT NULL AND result != ''")}
    return [{"day": day, "title": title, "tags": tags, "body": body, "jobs": [results[job] for job in json.loads(jobs or "[]") if job in results]}
            for day, title, tags, body, jobs in db.execute("SELECT day, title, tags, body, jobs FROM experiments ORDER BY day DESC, rowid DESC")]


# ---- all of it ----

def _unique(results):
    """The solver results without repeats (a log and its copy)."""
    first = {}
    for r in results:
        first.setdefault(tuple(r.get(f) for f in ("file", "policy", "depth", "method", "iterations", "exploitability")), r)
    return list(first.values())


def scan(root):
    """Everything the page can show; root is the data folder."""
    now = time.time()
    runs, results, refs, blueprints = {}, [], {}, {}
    batches = {key: dict(b) for key, b in _imported_batches().items()}
    for rel, kind, mtime, value in _sources():
        if kind == "metrics" and value.get("games", {}).get("games"):
            rid = os.path.dirname(rel)
            batches["log:" + rid] = _logged_batch(rid, mtime, value)
        if kind == "summary" and value.get("final") is not None:
            refs[variant_of(rel)] = {"exploitability": value["final"], "game": value.get("game")}
        results += [dict(r, file=rel, variant=variant_of(rel), mtime=mtime, live=now - mtime < LIVE_SECONDS) for r in value.get("results", [])]
        blueprints.update(value.get("blueprint", {}))
        _add_run(runs, rel, kind, mtime, value)
    _add_island_summaries(runs)
    for r in runs.values():
        r["live"] = _is_live(r["id"], r["mtime"], now)
        r.update(_summary(r["points"]))
    results = _unique(results)
    for r in results:
        r["blueprint_exploitability"] = blueprints.get(r["policy"])
    _drop_repeated_mixes(batches, root)
    for b in batches.values():
        b["live"] = _is_live(b["id"], b["mtime"], now)
        b["games_per_s"] = _games_per_second(b, now)
    # the league's head-to-head ladder (python/ladder.py): {"hard": {net: win rate}, "h2h": {"a vs b": a's win rate}}
    ladder = next((dict(value["ladder"], mtime=mtime) for rel, _, mtime, _, value in legacy.rows(["ladder"]) if rel == "full/ladder.json" and value.get("ladder")), None)
    islands, matchups = islands_view(runs)
    newest_first = lambda table: sorted(table.values(), key=lambda x: -x["mtime"])
    return {"now": now, "root": root, "batches": newest_first(batches), "runs": newest_first(runs), "results": results, "refs": refs, "ladder": ladder,
            "experiments": experiments(), "islands": islands, "islmx": matchups, "settled": settledness()}


# ---- what a page gets ----

COUNT_TABLES = ("matchups", "sp", "chargems", "chargemopp", "gempairs", "gems", "agents")


def _without_archived(d):
    """The scan without the runs and island views of archived islands."""
    letters = archived_islands()
    if not letters:
        return d
    from yomi import planner
    folders = {planner.ISL[i] for i in letters if i in planner.ISL}
    hidden = lambda rid: rid.startswith("full/") and rid.split("/")[1] in folders
    return dict(d, runs=[r for r in d["runs"] if not hidden(r["id"])], settled=[x for x in d["settled"] if x["island"] not in letters],
                **{view: {k: v for k, v in d[view].items() if k not in folders} for view in ("islands", "islmx")})


def _last_point_only(run):
    """A run that is not charted: its last point and the summary (lastv, maxv). The page reads neither its config nor its matchup table (mby)."""
    last = {k: v for k, v in run["points"][-1].items() if k != "league"}
    return {**{k: v for k, v in run.items() if k not in ("mby", "config")}, "points": [last], "partial": True, "n": len(run["points"])}


def slim(d, full, games, mx=5):
    """The page charts a few runs and shows game counts on one tab, so send only those in full: the runs named in full ("*": all, for scripts), live runs and the league
    summaries (one small row per round; the Trends tab charts all of them). games: with the batches' count tables. mx: how many of the last rounds' matchups (99: all)."""
    d = _without_archived(d)
    in_full = lambda r: "*" in full or r["live"] or r["id"] in full or any(k.endswith("exploit_best") for k in r["metrics"])
    runs = [r if in_full(r) else _last_point_only(r) for r in d["runs"]]
    batches = d["batches"] if games else [{k: v for k, v in b.items() if k not in COUNT_TABLES} for b in d["batches"]]
    matchups = d["islmx"] if mx >= 99 else {k: dict(sorted(rounds.items())[-mx:]) for k, rounds in d["islmx"].items()}
    return dict(d, runs=runs, batches=batches, islmx=matchups, now=None)
