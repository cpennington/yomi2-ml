"""Live training dashboard: a stdlib-only local web server that charts runs under data/.

    python python/dashboard.py            # then open http://localhost:8765
    python python/dashboard.py --port 8800 --root D:/Projects/yomi2/data --host 0.0.0.0

Nothing to install. Every request rescans data/ (cheaply: files are re-parsed only when their size or
mtime changes) and the page polls every few seconds, so a run shows up and updates while it is going.

What it reads (see docs/dashboard.md):
  <run>/metrics.jsonl    python/runlog.py format: {"step": N, "t": ..., <metric>: number, ...} per line
  *.log                  stdout of mini_selfplay.py ("iter N  Ts  exploitability last X, average Y"),
                         Yomi.Mini solve ("iter N  Ts  value(P0) V  exploitability E") and
                         Yomi.Mini search ("== <policy> depth N", "blueprint: ...", "per-turn subgame solve (...): ...")
  <run>/curve.json       mini_selfplay.py's end-of-run curve
  <variant>/summary.json Yomi.Mini solve result: the exact CFR+ reference for that variant
  <run>/part-*.jsonl.gz  Yomi.Headless batch games: matchup mix, wins by character, agents, game length
"""
from urllib.parse import parse_qs, urlparse
import argparse, array, codecs, gzip, hashlib, pickle, threading, json, zlib, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # trainctl, for the league controls
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from runlog import tally_gems   # shared with the trainers' logged games
import ddspan   # Datadog APM spans, off unless data/full/DDTRACE exists
import dashdelta
from dashdelta import finite

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {"dataset", "replays", "__pycache__", ".git"}
LIVE_SECONDS = 180

RE_SP = re.compile(r"^iter\s+(\d+)\s+([\d.]+)s\s+exploitability last ([\d.eE+-]+)(?:, average ([\d.eE+-]+))?")
RE_CFR = re.compile(r"^iter\s+(\d+)\s+([\d.]+)s\s+value\(P0\)\s+([\d.eE+-]+)\s+exploitability\s+([\d.eE+-]+)")
RE_KL = re.compile(r"P0 mean payoff ([+\-\d.eE]+), last kl ([\d.eE+-]+)")
RE_HDR = re.compile(r"^== (\S+) depth (\d+)\s*(.*)$")
RE_BP = re.compile(r"^blueprint: exploitability ([\d.eE+-]+), value\(P0\) ([\d.eE+-]+)")
RE_SS = re.compile(r"^per-turn subgame solve \(([^)]*)\): exploitability ([\d.eE+-]+).*?value\(P0\) ([\d.eE+-]+)"
                   r"(?: br0 ([\d.eE+-]+) br1 ([\d.eE+-]+))?(?:.*\[([\d.]+)s\])?")
RE_ETA = re.compile(r"^eta\s+([\d.eE+-]+): exploitability ([\d.eE+-]+)")
RE_VAR = re.compile(r"(?:^|[\\/_-])(v\d+)(?=$|[\\/_.-])")

_cache = {}  # path -> (mtime, size, parsed)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def variant_of(rel):
    """Mini-game variant of a file: its first directory named like v1 or v1-grave-h4, else a vN in the file name."""
    parts = rel.replace("\\", "/").split("/")
    for seg in parts[:-1]:
        if re.match(r"v\d+", seg):
            return seg
        if seg == "full":
            return "full"
    m = RE_VAR.search(parts[-1])
    return m.group(1) if m else "other"


def read_text(path):
    """Windows PowerShell 5.1's Tee-Object and > write UTF-16; everything else here writes UTF-8."""
    b = open(path, "rb").read()
    if b[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return b.decode("utf-16", errors="replace")
    return b.decode("utf-8-sig", errors="replace")


def parse_log(path):
    pts, results, game, cur = [], [], None, None
    blueprint = {}
    for i, line in enumerate(read_text(path).splitlines()):
        line = line.rstrip()
        if i == 0 and line.startswith("life "):
            game = line
        if m := RE_SP.match(line):
            p = {"step": int(m[1]), "seconds": float(m[2]), "exploitability": float(m[3])}
            if m[4]: p["avg_exploitability"] = float(m[4])
            pts.append(p)
        elif m := RE_CFR.match(line):
            pts.append({"step": int(m[1]), "seconds": float(m[2]), "value_p0": float(m[3]), "exploitability": float(m[4])})
        elif (m := RE_KL.search(line)) and pts:
            pts[-1]["p0_payoff"] = float(m[1]); pts[-1]["kl"] = float(m[2])
        elif m := RE_HDR.match(line):
            cur = {"policy": m[1].replace("\\", "/"), "depth": int(m[2]), "flags": m[3].strip()}
        elif (m := RE_BP.match(line)) and cur:
            blueprint[cur["policy"]] = float(m[1])
        elif (m := RE_SS.match(line)) and cur:
            desc = [d.strip() for d in m[1].split(",")]
            results.append({"policy": cur["policy"], "depth": cur["depth"],
                            "method": ", ".join(d for d in desc if not d.startswith("depth") and "iterations" not in d),
                            "iterations": next((int(d.split()[0]) for d in desc if "iterations" in d), None),
                            "exploitability": float(m[2]), "value_p0": float(m[3]),
                            "br0": fnum(m[4]), "br1": fnum(m[5]), "seconds": fnum(m[6]),
                            "pre_fix": m[4] is None})
        elif m := RE_ETA.match(line):
            results.append({"policy": cur["policy"] if cur else "", "depth": cur["depth"] if cur else None,
                            "method": f"eta {m[1]}", "exploitability": float(m[2]), "pre_fix": False})
    return {"points": pts, "results": results, "blueprint": blueprint, "game": game}


_jsonl = {}  # path -> parse state, so a growing metrics.jsonl is read from where the last poll stopped


def parse_jsonl(path):
    size = os.path.getsize(path)
    st = _jsonl.get(path)
    if st is None or size < st["off"]:  # new, or rewritten shorter: start over
        st = _jsonl[path] = {"off": 0, "pts": [], "meta": {}, "games": {}, "by": {}}
    with open(path, "rb") as f:
        f.seek(st["off"])
        chunk = f.read(max(0, size - st["off"]))
    end = chunk.rfind(b"\n") + 1  # a half-written last line waits for the next poll
    st["off"] += end
    pts, meta, games, by = st["pts"], st["meta"], st["games"], st["by"]
    for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue  # a half-written last line
        if "step" in o:
            # numbers are charted; short strings (e.g. field_worst, the weakest matchup's name) ride along for tooltips
            pts.append({k: v for k, v in o.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                        or isinstance(v, str) and len(v) < 80})
            if isinstance(o.get("league"), dict):  # opponent -> [games this iteration, learner wins, running win rate]
                pts[-1]["league"] = {k: v[:3] for k, v in o["league"].items() if isinstance(v, list)}
            if isinstance(o.get("matchups_by"), dict):   # matchups by game type: label -> "A|B": [games, wins of A, wins of B, draws] (kept as [wins A, wins B])
                for lb, mm in o["matchups_by"].items():
                    d = by.setdefault(lb, {})
                    for pair, v in mm.items():
                        c = d.setdefault(pair, [0, 0]); c[0] += v[1]; c[1] += v[2]
            if isinstance(o.get("games"), dict):  # per-iteration game mix (docs/dashboard.md)
                add_counts(games, {k: v for k, v in o["games"].items() if isinstance(v, (int, float, dict))})
        else:
            meta.update(o)
    return {"points": pts, "config": meta.get("config"), "game": meta.get("game"), "games": games, "mby": by}


def parse_curve(path):
    return parse_curve_obj(json.load(open(path, encoding="utf-8")))


def parse_curve_obj(o):
    pts = []
    for r in o.get("curve", []):
        p = {("step" if k.lower() == "iter" else k.lower()): v for k, v in r.items() if isinstance(v, (int, float))}
        if "value" in p: p["value_p0"] = p.pop("value")
        pts.append(p)
    return {"points": pts, "config": o.get("args"), "game": o.get("game"), "final": o.get("exploitability")}


def parse_shard(path):
    """Game counts from one batch shard (part-*.jsonl.gz, docs/batch.md). Skips the per-decision payload for
    speed and stops quietly at a truncated end, since the runner may still be writing the file."""
    m = {}  # "c0|c1" -> [games, p0 wins, p1 wins, draws]
    extra = {}
    agents, gems = {}, {}
    n = turns = decisions = errors = unfinished = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                i = line.find(',"decisions":[')
                j = line.rfind('],"winner"')
                if i < 0 or j < i:
                    try:
                        g = json.loads(line)
                    except json.JSONDecodeError:
                        break  # half-written last line
                    nd = len(g.get("decisions", []))
                else:
                    g = json.loads(line[:i] + "," + line[j + 2:])
                    nd = line.count('"move":', i, j)
                pl = g["players"]
                n += 1; turns += g.get("turns", 0); decisions += nd
                k = pl[0]["character"] + "|" + pl[1]["character"]
                c = m.setdefault(k, [0, 0, 0, 0]); c[0] += 1
                w = g.get("winner")
                if "error" in g: errors += 1
                elif w in (0, 1): c[1 + w] += 1
                elif w == 2: c[3] += 1
                else: unfinished += 1
                a = pl[0].get("agent", "?") + " vs " + pl[1].get("agent", "?")
                agents[a] = agents.get(a, 0) + 1
                for p in pl:
                    gems[p.get("gem", "?")] = gems.get(p.get("gem", "?"), 0) + 1
                if "error" not in g:
                    tally_gems(extra, pl[0]["character"], pl[1]["character"], pl[0].get("gem", "?"), pl[1].get("gem", "?"), w)
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error):
        pass
    return {**extra, "games": n, "matchups": m, "agents": agents, "gems": gems, "turns": turns,
            "decisions": decisions, "errors": errors, "unfinished": unfinished}


_vocab = {}


def vocab_names(root):
    """Character and gem names for the full game's enum ints (data/full/vocab.json)."""
    path = os.path.join(root, "full", "vocab.json")
    try:
        mt = os.path.getmtime(path)
        if _vocab.get("mt") != mt:
            v = json.load(open(path, encoding="utf-8"))
            _vocab.update(mt=mt, characters=v.get("characters", []), gems=(v.get("gems", []) + ["Orange", "Diamond"]) if len(v.get("gems", [])) == 6 else v.get("gems", []))
    except (OSError, ValueError):
        pass
    return _vocab.get("characters", []), _vocab.get("gems", [])


def parse_res(path, root):
    """An imitation-data results file: int32[games, 8] = game, seed, winner, turns, c0, c1, g0, g1."""
    chars, gems_ = vocab_names(root)
    name = lambda xs, i: xs[i] if 0 <= i < len(xs) else f"#{i}"
    a = array.array("i")
    with open(path, "rb") as f:
        b = f.read()
    a.frombytes(b[: len(b) // 32 * 32])
    if sys.byteorder != "little":
        a.byteswap()
    m, gems, n, turns, unfinished, extra = {}, {}, 0, 0, 0, {}
    for r in range(0, len(a), 8):
        _, _, w, t, c0, c1, g0, g1 = a[r:r + 8]
        if t <= 0:
            continue  # a row not written yet
        n += 1; turns += t
        c = m.setdefault(name(chars, c0) + "|" + name(chars, c1), [0, 0, 0, 0]); c[0] += 1
        if w in (0, 1): c[1 + w] += 1
        elif w == 2: c[3] += 1
        else: unfinished += 1
        for g in (g0, g1):
            gems[name(gems_, g)] = gems.get(name(gems_, g), 0) + 1
        tally_gems(extra, name(chars, c0), name(chars, c1), name(gems_, g0), name(gems_, g1), w)
    return {**extra, "games": n, "matchups": m, "gems": gems, "agents": {"hard vs hard": n} if n else {},
            "turns": turns, "decisions": 0, "errors": 0, "unfinished": unfinished}


def add_counts(dst, src):
    for k, v in src.items():
        if isinstance(v, dict):
            d = dst.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = [a + b for a, b in zip(d[kk], vv)] if isinstance(vv, list) and kk in d else (d.get(kk, 0) + vv if not isinstance(vv, list) else list(vv))
        elif isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


_rate = {}  # batch dir -> [(time, games)] for the live games/s figure


def cached(path, fn):
    st = os.stat(path)
    c = _cache.get(path)
    if c and c[0] == st.st_mtime and c[1] == st.st_size:
        return c[2], st.st_mtime
    try:
        v = fn(path)
    except Exception as e:  # a file mid-write or locked by its writer: not cached, so the next poll retries
        return {"points": [], "results": [], "error": str(e)}, st.st_mtime
    _cache[path] = (st.st_mtime, st.st_size, v)
    return v, st.st_mtime


ARM_RE = re.compile(r"arm\.sh\s+([\w.-]+)\s+(\d+)")


def read_job(path, project=None):
    text = read_text(path)
    # the job's explanation: its comment lines at the top of the script, without the bookkeeping lines (owner-session, expect, progress-log; 2026-12-20: the list showed the owner session)
    head = []
    for l in text.splitlines():
        if not l.startswith("#") or l.startswith("#!"):
            if head or l.strip():
                break
            continue
        t = l.lstrip("# ").strip()
        if t and not t.lower().startswith(("owner-session", "expect:", "progress-log")):
            head.append(t)
    comment = " ".join(head)
    arms = []
    for line in text.splitlines():
        g = re.search(r"\bGAMES=(\d+)", line)
        for n, i in ARM_RE.findall(line):
            arms.append({"name": n, "iters": int(i), "games": int(g.group(1)) if g else 4096})  # arm.sh's default is 4096
    job = {"comment": comment[:600], "arms": arms, "ladder": "ladder.py" in text}
    # a job that is not an arm.sh sweep (mini-game runs and the like) shows as running while the log it redirects to
    # (`> path.log`, or `# progress-log: path`) is being written
    pl = re.search(r"^#\s*progress-log:\s*(\S+)", text, re.M) or re.search(r">\s*(\S+\.log)\s*2>&1", text)
    if pl and project:
        job["progress_log"] = pl.group(1)
    m = re.search(r"spec_test\.sh\s+(\w+)", text)
    if m and project:  # a character specialist test: two arms with the budget written in scripts/spec_test.sh
        st = read_text(os.path.join(project, "scripts", "spec_test.sh"))
        b = re.search(r"--iters (\d+) --games (\d+)", st)
        if b:
            job["spec"] = {"char": m.group(1), "iters": int(b.group(1)), "games": int(b.group(2)), "arms": len(re.findall(r"^arm \S+", st, re.M))}
    return job


def read_log_tail(path):
    lines = [l.strip() for l in read_text(path).splitlines() if l.strip()]
    return {"tail": [l[:400] for l in lines[-3:]], "done": any(" done:" in l or " done" == l[-5:] for l in lines),
            "failed": any("failed" in l for l in lines)}


def parse_panel(path):
    rows = []
    for line in read_text(path).splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows.append({k: v for k, v in o.items() if isinstance(v, (int, float, str)) and k != "path"})
    return {"rows": rows}


def experiments(root):
    """The test queue (jobs and their progress), the held-out panel's results and head-to-head ladders of experiment arms, all from the database
    (python/yomi/legacy.py stores the queue's files and the ladders, the trainers write the panel)."""
    from yomi import db as yomidb, legacy
    db = yomidb.connect()
    jobs = []
    state_of = {"pending": "queued", "done": "done", "held": "held"}
    prog = {r[0]: json.loads(r[1]) for r in db.execute("SELECT job_id, body FROM job_progress")}
    logs = {r[0]: (r[2], json.loads(r[1])) for r in db.execute("SELECT job_id, body, t FROM job_log")}
    for jid, state, mt, meta in db.execute("SELECT id, state, mtime, meta FROM jobs"):
        job = dict(json.loads(meta) if meta else {}, id=jid, state=state_of.get(state, state), mtime=mt or 0)
        if jid in prog:
            job["prog"] = prog[jid]
        if jid in logs:
            t, lines = logs[jid]
            lines = [l.strip() for l in lines if l.strip()]
            lg = {"tail": [l[:400] for l in lines[-3:]], "done": any(" done:" in l or " done" == l[-5:] for l in lines), "failed": any("failed" in l for l in lines)}
            job["log"] = dict(lg, mtime=t)
            if job.get("progress_log"):
                job["progress"] = dict(tail=lg["tail"], mtime=t)
        jobs.append(job)
    rows = [{**{k: v for k, v in o.items() if isinstance(v, (int, float, str)) and k != "path"}, **{"vs " + n: v for n, v in (o.get("sealed_by") or {}).items()}} for o in yomidb.panel_rows()]   # "vs E-r14": each sealed main is a series
    ladders = {}
    for rel, kind, mt, size, v in legacy.rows(["ladder"], db):   # the older ladders, imported from their files
        if rel.startswith("full/exp/") and v.get("ladder") and "h2h" in v["ladder"]:
            ladders[os.path.basename(rel)[:-5]] = dict(v["ladder"], mtime=mt)
    for name, t, body in db.execute("SELECT name, t, body FROM blobs WHERE name LIKE 'full/exp/ladder%.json'"):   # ladders from python/ladder.py: rows of the database
        v = json.loads(body)
        if "h2h" in v:
            ladders[os.path.basename(name)[:-5]] = dict(v, mtime=t)
    return {"jobs": jobs, "panel": rows, "ladders": ladders}


def history_rows():
    """The research log's entries and docs/results write-ups (table experiments), newest first, each with the stored results of the queue jobs it names."""
    from yomi import db as yomidb
    db = yomidb.connect()
    res = {jid: (st, rs) for jid, st, rs in db.execute("SELECT id, state, result FROM jobs WHERE result IS NOT NULL AND result != ''")}
    return [{"day": d, "title": t, "tags": g, "body": b, "jobs": [{"id": j, "state": res[j][0], "result": res[j][1]} for j in json.loads(js or "[]") if j in res]}
            for d, t, g, b, js in db.execute("SELECT day, title, tags, body, jobs FROM experiments ORDER BY day DESC, rowid DESC")]


def isl_match(rid):
    """(island dir, round, population or None, role) of an island stage folder ("full/<dir>/rNN-..."), or None. A league exploiter (L) is population
    "le1"/"le2" with role "exploiter"; what it tries to beat is the three mains, so its win rate is its eval field_min. The folder name is read by
    yomi.db.classify, the same parser the stages table is built with (2026-12-18: the dashboard's own two regexes are gone)."""
    from yomi import db as yomidb
    if not rid.startswith("full/") or rid.count("/") != 2:
        return None
    top, rnd, pop, role, _ = yomidb.classify(rid[5:])
    if not rnd or ".broken" in rid:
        return None
    if role == "league-exploiter":
        return (top, rnd, pop, "exploiter") if pop in ("le1", "le2") else None
    if role not in ("main", "exploiter"):
        return None
    pop = None if pop == role else pop
    return (top, rnd, pop, role) if pop in (None, "steady", "reader", "m1", "m2", "m3") else None


def _isl_plain(rid):
    """An island main or exploiter stage folder (not one of L's league exploiters): what the old ISL_RE matched."""
    m = isl_match(rid)
    return bool(m) and not str(m[2] or "").startswith("le")


def island_matchups(runs):
    """Character matchups of each island's main stages, round by round: {island: {round: {game type: {"A|B": [wins of A, wins of B]}}}}.
    Game types: "all" (every game of the round), plus "net vs net", "net vs past net", "net vs hard" for rounds trained after
    full_stream.py started logging them (2026-12-11). Populations of a round are pooled."""
    out = {}
    for r in runs.values():
        m = isl_match(r["id"])
        if not m or m[3] != "main" or not r.get("mby"):
            continue
        dst = out.setdefault(m[0], {}).setdefault(m[1], {})
        for lb, mm in r["mby"].items():
            d = dst.setdefault(lb, {})
            for pair, v in mm.items():
                c = d.setdefault(pair, [0, 0]); c[0] += v[0]; c[1] += v[1]
    return out


def islands_of(runs):
    """Each league island's main stages, round by round: {island: {population: {round: {n, t, pts}}}} where pts are
    the evals (step, field mean, field worst case, win rate vs Hard, name of the weakest field opponent) a main logged
    during its round. The page chains the rounds into one history per island."""
    out = {}
    for r in runs.values():
        m = isl_match(r["id"])
        if not m or not r["points"]:
            continue
        if m[3] == "exploiter":  # its win rate against the frozen main it trains against, per step (a league exploiter: its worst against the three mains)
            tk = "field_min" if (m[2] or "").startswith("le") else "vs_target"
            xs = [[p["step"], p[tk]] for p in r["points"] if isinstance(p.get(tk), (int, float))]
            if xs:
                out.setdefault(m[0], {}).setdefault("x_" + (m[2] or "main"), {})[m[1]] = {
                    "n": r["points"][-1].get("step", 0), "t": r["points"][-1].get("t"), "pts": xs, "live": r["live"]}
            continue
        pts = [[p["step"], p.get("field_mean"), p.get("field_min"), p.get("vs_hard"), p.get("field_worst")] for p in r["points"]
               if any(isinstance(p.get(k), (int, float)) for k in ("field_mean", "field_min", "vs_hard"))]
        last = r["points"][-1]
        out.setdefault(m[0], {}).setdefault(m[2] or "main", {})[m[1]] = {
            "n": last.get("step", 0), "t": last.get("t"), "pts": pts, "live": r["live"]}
    return out


def _isl_stages(db):
    """Island stage folders in the database that isl_match accepts: (top dir, round, pop or None, role, stage row)."""
    for sid, d, rnd, t_last in db.execute("SELECT id, dir, round, t_last FROM stages WHERE round IS NOT NULL AND status != 'broken' AND rows > 0"):
        m = isl_match("full/" + d)
        if m:
            yield m[0], m[1], m[2], m[3], sid, t_last


def islands_of_db():
    """islands_of() from the SQLite mirror (python/yomidb.py)."""
    from yomi import db as yomidb
    yomidb.connect(); db = yomidb.connect(); out = {}; now = time.time()
    for top, rnd, pop, role, sid, t_last in _isl_stages(db):
        last = db.execute("SELECT step, t FROM iters WHERE stage_id=? ORDER BY t DESC, step DESC LIMIT 1", (sid,)).fetchone()
        live = now - (t_last or 0) < LIVE_SECONDS and db.execute("SELECT status FROM stages WHERE id=?", (sid,)).fetchone()[0] == "running"
        if role == "exploiter":
            col = "field_min" if (pop or "").startswith("le") else "vs_target"
            xs = [[s, v] for s, v in db.execute(f"SELECT step, {col} FROM iters WHERE stage_id=? AND {col} IS NOT NULL ORDER BY t, step", (sid,))]
            if xs:
                out.setdefault(top, {}).setdefault("x_" + (pop or "main"), {})[rnd] = {"n": last[0], "t": last[1], "pts": xs, "live": live}
            continue
        pts = [[s, fm, fmin, vh, fw] for s, fm, fmin, vh, fw in db.execute(
            "SELECT step, field_mean, field_min, vs_hard, field_worst FROM iters WHERE stage_id=? AND (field_mean IS NOT NULL OR field_min IS NOT NULL OR vs_hard IS NOT NULL) ORDER BY t, step", (sid,))]
        out.setdefault(top, {}).setdefault(pop or "main", {})[rnd] = {"n": last[0], "t": last[1], "pts": pts, "live": live}
    return out


_mx_cache = {}   # island -> round -> matchup sums; a round older than its island's last two is final and is not summed again


def island_matchups_db():
    """island_matchups() from the database: the sums over a round's main stages are made by SQL (a temp table maps stages to island and round), so
    Python receives one row per island, round, game type and pair instead of every stage's rows. 2026-12-17: only the rounds that are not cached yet and each island's
    last two are summed (the full sum was 950,000 rows and 2.6 s of Python every 15 s, which made the page slow); older rounds do not change."""
    from yomi import db as yomidb
    db = yomidb.connect()
    db.execute("CREATE TEMP TABLE IF NOT EXISTS mx_stage(stage_id INTEGER PRIMARY KEY, island TEXT, rnd INTEGER)")
    db.execute("DELETE FROM mx_stage")
    stages = [(sid, top, rnd) for top, rnd, pop, role, sid, t_last in _isl_stages(db) if role == "main"]
    rounds = {}
    for sid, top, rnd in stages:
        rounds.setdefault(top, set()).add(rnd)
    live = {(top, r) for top, rs in rounds.items() for r in sorted(rs)[-2:]}
    want = {(top, r) for top, rs in rounds.items() for r in rs if r not in _mx_cache.get(top, {}) or (top, r) in live}
    db.executemany("INSERT OR REPLACE INTO mx_stage VALUES(?,?,?)", [(sid, top, rnd) for sid, top, rnd in stages if (top, rnd) in want])
    fresh = {}
    for top, rnd, lb, a, b, wa, wb in db.execute(
            "SELECT x.island, x.rnd, m.label, m.a, m.b, SUM(m.wins_a), SUM(m.wins_b) FROM stage_matchups m JOIN mx_stage x ON x.stage_id = m.stage_id "
            "GROUP BY x.island, x.rnd, m.label, m.a, m.b"):
        fresh.setdefault(top, {}).setdefault(rnd, {}).setdefault(lb, {})[f"{a}|{b}"] = [wa, wb]
    for top, rs in fresh.items():
        _mx_cache.setdefault(top, {}).update(rs)
    for top, rs in rounds.items():   # a round without matchup rows keeps no entry (as before)
        for r in list(_mx_cache.get(top, {})):
            if r not in rs:
                del _mx_cache[top][r]
    return {top: dict(rs) for top, rs in _mx_cache.items() if rs}


def islands_view(runs):
    """(islands, islmx) from the database; if it fails, from the file scan as before."""
    try:
        return islands_of_db(), island_matchups_db()
    except Exception as e:
        print("dashboard: database read failed, using the files:", e, flush=True)
        return islands_of(runs), island_matchups(runs)


_curve_st = {}   # stage dir -> status in the database (running / done / broken)
def _dbk(rel, known):
    """The database's name for a stage folder: stages.dir is relative to data/full ("league/r09-m1-main"), while the scan's paths are relative to
    the data folder ("full/league/r09-m1-main"). None if the database does not hold it."""
    rel = rel.replace("\\", "/")
    if rel in known:
        return rel
    return rel[5:] if rel.startswith("full/") and rel[5:] in known else None


_curve_t = {}   # stage dir -> time of its newest row (a stage kept only in the database has no metrics.jsonl to take a modification time from)
_settled = [0.0, []]   # [time, rows]: the settledness table is recomputed at most once a minute


def settledness():
    """Each island's settledness (python/yomi/planner.py, from the run database): rounds, score (<= 1 = flat), and the latest round's four signals."""
    if time.time() - _settled[0] < 60 and _settled[1]:
        return _settled[1]
    try:
        from yomi import planner
        planner.SOURCE = "db"
        import registry
        from yomi import thin
        out = []
        for i in planner.ISL:
            s = planner.status(i)
            try:   # the pool and what thinning (python/yomi/thin.py) would take out of it, and whether it does
                me = registry.ISLANDS[i]; nxt = 1 + max([thin._rnd(p) for p in registry.finished_rounds(me["dir"], 999)] or [0])
                dbc = thin._db()
                tn = {"pool": len(registry.pool_for(i, nxt, thin=False)), "thinned": dbc.execute("SELECT COUNT(*) FROM thinned WHERE island=?", (i,)).fetchone()[0],
                      "on": thin.switched_on(i, dbc)}
            except Exception:
                tn = None
            h = s["history"].get(str(s["last_round"])) or s["history"].get(s["last_round"]) or {}
            out.append({"island": i, "rounds": s["rounds"], "settled": s["settled"], "score": s["score"], "round": s["last_round"],
                        "signals": h.get("signals", {}), "ratios": h.get("ratios", {}), "thin": tn, "slots": planner.slots(h.get("signals", {}), h.get("ratios", {}))})
        _settled[:] = [time.time(), out]
    except Exception as e:
        print("settledness failed:", e, flush=True)
    return _settled[1]


_isd = {}   # island letter -> (fingerprint of what it depends on, JSON bytes): the island tab's data, rebuilt only when the database rows behind it changed


def shared_exploiters():
    """The shared (cross-island) exploiters, from the database: per exploiter its chunks (targets, status, worst win rate and the rate against each target) and the
    learning curve of the chunk in progress (vs_<island> per logged step)."""
    from yomi import db as yomidb
    db = yomidb.connect()
    out = {}
    for k, gen, chunk, t, stage, targets, iters, status, wr, per in db.execute("SELECT k, gen, chunk, t, stage, targets, iters, status, win_rate, per_target FROM shared_exploit ORDER BY k, gen, chunk"):
        out.setdefault(str(k), []).append({"gen": gen, "chunk": chunk, "t": t, "stage": stage, "targets": json.loads(targets or "[]"), "iters": iters, "status": status,
                                           "win_rate": wr, "per_target": json.loads(per) if per else None})
    res = {"exploiters": [], "snapshots": 0}
    for k, rows in out.items():
        cur = rows[-1]
        curve = []
        try:
            sid = db.execute("SELECT id FROM stages WHERE dir=?", (cur["stage"],)).fetchone()
            if sid:
                by = {}   # the table format (iter_extra), else the older JSON column
                for step, kk, v in db.execute("SELECT step, key, value FROM iter_extra WHERE stage_id=? AND key LIKE 'vs\\_%' ESCAPE '\\' ORDER BY step", (sid[0],)):
                    if not kk.startswith("vs_hard"):
                        by.setdefault(step, {})[kk] = v
                for step, ex in db.execute("SELECT step, extra FROM iters WHERE stage_id=? AND extra LIKE '%vs_%' ORDER BY step", (sid[0],)):
                    by.setdefault(step, {}).update({kk: v for kk, v in json.loads(ex or "{}").items() if kk.startswith("vs_") and not kk.startswith("vs_hard")})
                curve = [{"step": step, **e} for step, e in sorted(by.items())]
        except Exception:
            pass
        res["exploiters"].append({"k": k, "gen": cur["gen"], "chunk": cur["chunk"], "targets": cur["targets"], "status": cur["status"], "iters": cur["iters"],
                                  "snapshots": sum("snapshot" in r["status"] for r in rows), "resets": sum("reset" in r["status"] for r in rows), "retargets": sum("retarget" in r["status"] for r in rows),
                                  "curve": curve, "chunks": rows[-40:]})
        res["snapshots"] += sum("snapshot" in r["status"] for r in rows)
    return json.dumps(res).encode()


def panel_generations():
    """Panel scores by generation (a generation = one sealed set, python/panel_members.py): per generation, per island, per round the newest row's Hard / sealed / exploiters / field and
    the fixed score (mean of Hard and sealed: the two parts that are the same opponents for every net of the generation, so islands and rounds compare directly)."""
    from yomi import db as yomidb
    db = yomidb.connect()
    gens = [{"gen": g, "t": t, "members": json.loads(m or "[]"), "note": n or ""} for g, t, m, n in db.execute("SELECT gen, t, members, note FROM panel_gen ORDER BY gen")]
    by_set = {frozenset(g["members"]): g["gen"] for g in gens}
    out = {g["gen"]: {} for g in gens}
    for tag, name, raw in db.execute("SELECT tag, name, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY line"):
        m = re.match(r"^([A-Z])-r(\d+)$", tag or "")
        if not m or not re.match(r"^[A-Z]-r\d+r$", name or ""):
            continue
        try:
            o = json.loads(raw)
        except ValueError:
            continue
        g = o.get("panel_gen")
        g = int(g) if g else by_set.get(frozenset((o.get("sealed_by") or {}).keys()))
        if g not in out:
            continue
        row = {k: o.get(k) for k in ("hard", "sealed", "field")}
        row["fixed"] = (o["hard"] + o["sealed"]) / 2 if o.get("hard") is not None and o.get("sealed") is not None else None
        out[g].setdefault(m.group(1), {})[int(m.group(2))] = row   # a later row of the same net (a rescore) replaces the earlier one
    return json.dumps(finite({"gens": gens, "data": {str(k): v for k, v in out.items()}})).encode()


def island_detail(letter):
    """Everything the Island tab shows about one island, from the run database only, aggregated in SQL (2026-12-16, Cale): its header (rounds, settledness, pool,
    thinning, character opponents), the round-by-round summary (round_stats), every held-out panel run of its nets (panel rows whose net lives in the island's folder,
    with the per-opponent and per-character win rates of the row), and the opponent mix of each round's main (league_play summed per round and opponent) with who owns
    each opponent. Returns JSON bytes; cached by a fingerprint (stage, panel and archive counts), so a poll costs one small query."""
    import registry
    from yomi import db as yomidb
    me = registry.ISLANDS.get(letter)
    if not me:
        return json.dumps({"error": "unknown island"}).encode()
    db = yomidb.connect(); dirn = os.path.basename(me["dir"])
    fp = (db.execute("SELECT COUNT(*), COALESCE(MAX(t_last),0), COALESCE(SUM(rows),0) FROM stages WHERE island=?", (letter,)).fetchone(),
          db.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM panel WHERE path LIKE ?", (f"%/{dirn}/r%",)).fetchone(), tuple(archived_islands()))
    hit = _isd.get(letter)
    if hit and hit[0] == fp:
        return hit[1]
    out = {"letter": letter, "dir": dirn, "lineage": registry.LINEAGE.get(letter, letter), "archived": letter in archived_islands()}
    st = next((x for x in (settledness() or []) if x["island"] == letter), None)
    if st:
        out["header"] = {k: st.get(k) for k in ("rounds", "round", "settled", "score", "thin", "slots")}
    try:
        import charskill
        out["char_opps"] = charskill.beta(letter, db)
    except Exception:
        out["char_opps"] = None
    rs = {}   # round -> {key: value} of the island's round summary (one reader population: reader_*; seconds)
    for rnd, key, val in db.execute("SELECT round, key, value FROM round_stats WHERE island=? AND value IS NOT NULL AND (key LIKE 'reader\\_%' ESCAPE '\\' OR key IN ('seconds','round_seconds'))", (letter,)):
        rs.setdefault(rnd, {})[key.replace("reader_", "")] = val
    out["rounds"] = {str(r): v for r, v in sorted(rs.items())}
    meta = {"t", "tag", "name", "path", "panel_mean", "held_out_mean", "worst", "hard", "engine", "arm", "variant", "by_char", "by_char_of", "line", "n", "games", "seed", "xholdout", "xholdout_n", "sealed", "sealed_raw", "field", "headline"}
    try:   # the panel's per-character rows are keyed by the character and gem numbers of the engine's vocabulary
        voc = json.load(open(os.path.join(os.path.dirname(HERE), "data", "full", "vocab.json")))
    except (OSError, ValueError):
        voc = {}
    def named(bc):
        if not bc:
            return bc
        nm = lambda kind, key: (voc.get(kind) or [])[int(key)] if str(key).isdigit() and int(key) < len(voc.get(kind) or []) else str(key)
        return {"c": {nm("characters", k): v for k, v in (bc.get("c") or {}).items()}, "g": {nm("gems", k): v for k, v in (bc.get("g") or {}).items()}}
    panel = []
    for pid, t, tag, name, path, pm, hm, hard, worst, raw in db.execute(
            "SELECT id, t, tag, name, path, panel_mean, held_out_mean, hard, worst, raw FROM panel WHERE path LIKE ? ORDER BY t", (f"%/{dirn}/r%",)):
        m = re.search(r"/r(\d+)-[a-z0-9]+-(main|exploiter)(?:/([^/]+))?\.pt$", (path or "").replace("\\", "/"))
        try:
            o = json.loads(raw)
        except (TypeError, ValueError):
            o = {}
        panel.append({"id": pid, "t": t, "tag": tag, "name": name, "round": int(m.group(1)) if m else None, "role": m.group(2) if m else None, "net": m.group(3) if m else None,
                      "series": bool(re.match(rf"^{letter}-r\d+$", tag or "")), "panel": pm, "held": hm, "hard": hard, "worst": min({"hard": hard, **o["sealed_by"]}.items(), key=lambda kv: kv[1])[0] if o.get("sealed_by") and hard is not None else worst, "headline": o.get("headline"), "sealed": o.get("sealed"), "xh": o.get("xholdout"), "field": o.get("field"),
                      "opp": {**{k: v for k, v in o.items() if k not in meta and isinstance(v, (int, float))}, **{"vs " + n: v for n, v in (o.get("sealed_by") or {}).items()}}, "by_char": named(o.get("by_char")) if o.get("by_char_of") == "sealed" else None})
    out["panel"] = panel
    owner = {os.path.basename(v["dir"]): k for k, v in registry.ISLANDS.items()}
    mix, kinds = {}, {}
    for rnd, opp, g, w in db.execute(
            "SELECT s.round, p.opp, SUM(p.games), SUM(p.wins) FROM league_play p JOIN stages s ON s.id = p.stage_id "
            "WHERE s.island = ? AND s.role = 'main' AND s.round IS NOT NULL GROUP BY s.round, p.opp", (letter,)):
        mix.setdefault(str(rnd), []).append([opp, g, w])
        if opp not in kinds:
            m = re.match(r"^([^/]+)/r(\d+)-([a-z0-9]+(?:-exploiter\d)?)-?(main|exploiter)?", opp)
            if opp == "hard":
                kinds[opp] = ["", "hard", 0]
            elif m:
                kinds[opp] = [owner.get(m.group(1), m.group(1)), "exploiter" if "exploiter" in opp else "main", int(m.group(2))]
            else:
                kinds[opp] = [owner.get(opp.split("/")[0], ""), "base", 0]
    for v in mix.values():
        v.sort(key=lambda x: -x[1])
    out["mix"] = {"rounds": mix, "who": kinds}
    body = json.dumps(finite(out), allow_nan=False).encode()
    _isd[letter] = (fp, body)
    return body


_curves = {}   # stage dir -> (rows, last step, t_last, status, parse_jsonl-shaped dict): re-read from the database only when the stage changed


def db_curves():
    """Every stage's curves from the SQLite database (the same dict parse_jsonl builds from metrics.jsonl); {} if the database fails."""
    try:
        from yomi import db as yomidb
        db = yomidb.connect()
        state = {d: (n, ls, tl, st) for d, n, ls, tl, st in db.execute("SELECT dir, rows, last_step, t_last, status FROM stages")}
        stale = [d for d, s in state.items() if d not in _curves or _curves[d][0] != s]
        for k in range(0, len(stale), 40):
            fresh = yomidb.stage_curves(db, only=stale[k:k + 40])
            for d in stale[k:k + 40]:
                _curves[d] = (state[d], fresh[d])
        _curve_t.update({d: tl for d, (n, ls, tl, st) in state.items()})
        _curve_st.update({d: st for d, (n, ls, tl, st) in state.items()})
        return {d: _curves[d][1] for d in state}
    except Exception as e:
        print("curves from the database failed, reading the files:", e, flush=True)
        return {}


def island_summaries(runs):
    """Each league island's own summary run (one point per round: exploit_best, field_mean, league exploiter results, ...) from the
    database's round_stats, for an island whose <island dir>/metrics.jsonl no longer exists (2026-12-13: the database is the store)."""
    try:
        from yomi import db as yomidb
        db = yomidb.connect()
        for letter, path in yomidb.island_dirs().items():
            key = "full/" + os.path.relpath(path, yomidb.F).replace("\\", "/")
            if key in runs:
                continue
            by = {}
            for rnd, t, k, v in db.execute("SELECT round, t, key, value FROM round_stats WHERE island=? AND value IS NOT NULL ORDER BY rowid", (letter,)):
                q = by.setdefault(rnd, {"step": rnd, "t": t}); q[k] = v
            if by:
                pts = [by[r] for r in sorted(by)]
                runs[key] = {"id": key, "variant": variant_of(key[5:] + "/metrics.jsonl"), "source": "metrics.jsonl", "file": key[5:] + "/metrics.jsonl", "mtime": max(q["t"] or 0 for q in pts),
                             "points": pts, "config": None, "game": None, "mby": None, "kind": "train"}
    except Exception as e:
        print("island summaries from the database failed:", e, flush=True)


def scan(root):
    runs, results, refs, blueprints, batches = {}, [], {}, {}, {}
    now = time.time()
    from yomi import legacy
    dbc = db_curves()   # every stage's curves: the iters table
    items = [("full/" + d + "/metrics.jsonl", "metrics", _curve_t.get(d) or 0, 0, v) for d, v in dbc.items()]
    # what used to be files (python/yomi/legacy.py), in the order a walk of data/ listed them: a folder's files before its subfolders (when a .log and a curve.json
    # of one run have as many points the later one wins)
    for k, b in _shard_batches().items():
        batches[k] = dict(b)
    items += sorted(legacy.rows(["log", "metrics", "curve", "summary"]), key=lambda it: (it[0].split("/")[:-1], it[0].split("/")[-1]))
    for rel, kind, mt, size, v in items:
        fn = os.path.basename(rel)
        if kind in ("shard", "res"):
            continue   # summed once per change in _shard_batches()
        if kind == "log":
            key, src = rel[:-4], "log"
        elif kind == "metrics":
            key, src = os.path.dirname(rel), "metrics.jsonl"
            if v.get("games", {}).get("games"):
                # self-play logs its own games ("net vs ..."); an imitation trainer logs its dataset's mix
                selfplay = any("net" in a for a in v["games"].get("agents", {}))
                b = dict(v["games"], id=key, kind="training" if selfplay else "imitation", shards=0, bytes=0, mtime=mt, first=mt, sp=v.get("sp"), gem_sp=bool(v.get("gem_sp")),
                         data=str((v.get("config") or {}).get("data") or "").replace("\\", "/"))
                batches["log:" + key] = b
        elif kind == "curve":
            key, src = os.path.dirname(rel), "curve.json"
        else:   # summary
            key, src = os.path.dirname(rel) + " exact CFR+", "summary.json"
            if v.get("final") is not None:
                refs[variant_of(rel)] = {"exploitability": v["final"], "game": v.get("game")}
        for r in v.get("results", []):
            results.append(dict(r, file=rel, variant=variant_of(rel), mtime=mt, live=now - mt < LIVE_SECONDS))
        blueprints.update(v.get("blueprint", {}))
        pts = v.get("points", [])
        if not pts:
            continue
        old = runs.get(key)
        # The same run can appear as a live .log and as an end-of-run curve.json: keep the fuller one.
        if old and (len(old["points"]) > len(pts) or (len(old["points"]) == len(pts) and old["source"] == "metrics.jsonl")):
            old["mtime"] = max(old["mtime"], mt)
            continue
        runs[key] = {"id": key, "variant": variant_of(rel), "source": src, "file": rel, "mtime": mt,
                     "points": pts, "config": v.get("config") or (old or {}).get("config"),
                     "game": v.get("game") or (old or {}).get("game"),
                     "mby": {**v.get("mby", {}), **({"all": {k: [x[1], x[2]] for k, x in (v.get("games") or {}).get("matchups", {}).items()}} if _isl_plain(key) else {})} if _isl_plain(key) else None,
                     "kind": "cfr" if src == "summary.json" or "value_p0" in pts[0] and "avg_exploitability" not in pts[0] else "train"}
    island_summaries(runs)
    for r in runs.values():
        r["live"] = now - r["mtime"] < LIVE_SECONDS and _curve_st.get(_dbk(r["id"], _curve_st) or r["id"], "running") == "running"   # live = the database says running and a row arrived lately
        r.update(_run_stats(r["points"]))
    seen = set()
    results = [r for r in results if not ((k := (r["file"], r["policy"], r["depth"], r["method"], r.get("iterations"), r["exploitability"])) in seen or seen.add(k))]
    for r in results:
        r["blueprint_exploitability"] = blueprints.get(r["policy"])
    # an imitation trainer's logged mix duplicates the dataset's own .res files when those are here too
    res_dirs = {b["id"] for b in batches.values() if b["kind"] == "imitation" and b["shards"]}
    for k in [k for k, b in batches.items() if b["kind"] == "imitation" and not b["shards"]
              and os.path.relpath(os.path.join(os.path.dirname(root), b.get("data") or "-"), root).replace("\\", "/") in res_dirs]:
        del batches[k]
    for b in batches.values():
        b["live"] = now - b["mtime"] < LIVE_SECONDS and _curve_st.get(_dbk(b["id"], _curve_st) or b["id"], "running") == "running"
        h = _rate.setdefault(b["id"], [])
        if not h or h[-1][1] != b.get("games", 0):
            h.append((now, b.get("games", 0)))
        h[:] = [x for x in h if now - x[0] < 120] or h[-1:]
        b["games_per_s"] = (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]) if b["live"] and len(h) > 1 and h[-1][0] > h[0][0] else None
    # the league's head-to-head ladder (python/ladder.py): {"hard": {net: win rate}, "h2h": {"a vs b": a's win rate}}
    ladder = None
    for rel, kind, mt, size, v in legacy.rows(["ladder"]):
        if rel == "full/ladder.json":
            ladder = v.get("ladder") and dict(v["ladder"], mtime=mt)
    isl = islands_view(runs)
    return {"now": now, "root": root, "batches": sorted(batches.values(), key=lambda b: -b["mtime"]), "runs": sorted(runs.values(), key=lambda r: -r["mtime"]),
            "results": results, "refs": refs, "ladder": ladder, "experiments": experiments(root), "islands": isl[0], "islmx": isl[1], "settled": settledness()}


_stats = {}   # id(points list) -> (the list, its summary): a curve is re-summarised only when the database hands over a new list


def _run_stats(pts):
    c = _stats.get(id(pts))
    if c is not None and c[0] is pts:
        return c[1]
    ex = [p["exploitability"] for p in pts if isinstance(p.get("exploitability"), (int, float))]
    ax = [p["avg_exploitability"] for p in pts if isinstance(p.get("avg_exploitability"), (int, float))]
    lastv, maxv = {}, {}
    for p in pts:
        for k, x in p.items():
            if isinstance(x, (int, float)) and x == x:
                lastv[k] = x
                if k not in maxv or x > maxv[k]: maxv[k] = x
            elif isinstance(x, str):
                lastv[k] = x
    st = {"best": min(ex + ax) if ex or ax else None, "last": ex[-1] if ex else None, "last_avg": ax[-1] if ax else None,
          "metrics": sorted({k for p in pts for k, x in p.items() if k not in ("step", "t") and isinstance(x, (int, float))}), "lastv": lastv, "maxv": maxv}
    if len(_stats) > 3000:
        _stats.clear()
    _stats[id(pts)] = (pts, st)
    return st


_shard_cache = [None, {}]


def _shard_batches():
    """Game counts of the imported batch shards and imitation .res files, summed by folder. Those rows never change once imported, so the sum is made
    again only when their number or newest row changes (one SQL query tells)."""
    from yomi import db as yomidb, legacy
    db = yomidb.connect()
    fp = db.execute("SELECT COUNT(*), MAX(mtime), SUM(size) FROM file_parsed WHERE kind IN ('shard','res')").fetchone()
    if _shard_cache[0] == fp:
        return _shard_cache[1]
    batches = {}
    for rel, kind, mt, size, v in legacy.rows(["shard", "res"]):
        if kind == "shard":
            b = batches.setdefault(os.path.dirname(rel), {"id": os.path.dirname(rel), "kind": "validation", "shards": 0, "mtime": 0, "first": mt, "bytes": 0})
        else:
            d0 = os.path.dirname(rel)
            b = batches.setdefault("imitation:" + d0, {"id": d0, "kind": "imitation", "shards": 0, "mtime": 0, "first": mt, "bytes": 0})
        b["shards"] += 1; b["mtime"] = max(b["mtime"], mt); b["first"] = min(b["first"], mt)
        b["bytes"] += size
        add_counts(b, {k: x for k, x in v.items() if k != "error"})
    _shard_cache[:] = [fp, batches]
    return batches


_scan_lock, _scan_last = threading.Lock(), [0.0, None]
_first_lock = threading.Lock()
_scan_busy = [False]
_cuts, _cut_lock = {}, threading.Lock()   # (scan, query) -> (tag, parts, scan): /api/delta
_bodies = {}   # (scan, query) -> (json, etag, gzipped json) of the latest scan


def _scan_bg(root):
    try:
        v = scan(root)
        with _scan_lock:
            _scan_last[:] = [time.time(), v]
    finally:
        _scan_busy[0] = False


def scan_shared(root):
    """The scan is shared by every open page and is at most 15 s old (2026-12-14: a scan takes 2-4 s and the pages poll every 5 s, so scanning inside each
    request kept a core busy and made the page slow enough to look crashed). A stale scan is answered at once while a background thread builds the next."""
    with _scan_lock:
        have = _scan_last[1]
        if have is not None and time.time() - _scan_last[0] <= 15:
            return have
        if have is not None:
            if not _scan_busy[0]:
                _scan_busy[0] = True
                threading.Thread(target=_scan_bg, args=(root,), daemon=True).start()
            return have
    with _first_lock:   # the first scan takes minutes: requests that come meanwhile wait for it instead of each starting their own
        if _scan_last[1] is None:
            v = scan(root)
            with _scan_lock:
                _scan_last[:] = [time.time(), v]
        return _scan_last[1]


_gg = {}   # blob name -> (stored at, chart JSON)


SELFPLAY = "__selfplay"


def selfplay_blob(db, isl, upto=None):
    from yomi import db as yomidb
    """The gem-grid blob built live from the training record: every self-play game (net vs net) of the stages in stage_pairs (one island's, or all), summed over both
    characters and both gems. Same shape as the grid python/gem_grid.py stores. (version key, blob), or (None, None) when no stage has logged the pairing yet."""
    where, args = ("WHERE s.island=?", (isl,)) if isl else ("", ())
    if upto is not None:   # as of an island's round (python/dd_rows.py)
        where += " AND s.round<=?"; args += (upto,)
    key = db.execute(f"SELECT COUNT(*), COALESCE(SUM(p.n), 0) FROM stage_pairs p JOIN stages s ON s.id=p.stage_id {where}", args).fetchone()
    if not key[0]:
        return None, None
    cells, chars = {}, set()
    for c0, g0, c1, g1, n, w0, w1, dr in db.execute(f"SELECT p.c0, p.g0, p.c1, p.g1, SUM(p.n), SUM(p.wins0), SUM(p.wins1), SUM(p.draws) FROM stage_pairs p "
                                                    f"JOIN stages s ON s.id=p.stage_id {where} GROUP BY p.c0, p.g0, p.c1, p.g1", args):
        cells[f"{c0}|{g0}|{c1}|{g1}"] = [n, w0, w1, dr]; chars.update((c0, c1))
    vocab = json.load(open(os.path.join(yomidb.F, "vocab.json")))
    gems = [g for g in vocab["gems"] + ["Orange", "Diamond"] if any(f"|{g}|" in k or k.endswith("|" + g) for k in cells)]
    return key, dict(net="self-play record" + (f" (island {isl})" if isl else " (all islands)"), games=int(key[1]), chars=sorted(chars), gems=gems, cells=cells,
                     done=sorted(chars))


def gemgrid_json(net, isl=""):
    """The best-gem chart: built live from the self-play record (net "__selfplay", optionally one island), or from a gem grid stored by python/gem_grid.py (blob gemgrid/<net>).
    With no net the self-play record is shown when it has data. Solved once per stored version."""
    import gem_chart
    from yomi import db as yomidb
    db = yomidb.connect()
    try:
        rows = db.execute("SELECT name, t FROM blobs WHERE name LIKE '%gemgrid/%' ORDER BY t DESC").fetchall()
        names = [r[0].split("gemgrid/", 1)[1] for r in rows]
        key, blob = selfplay_blob(db, isl)
        names = [SELFPLAY] + names   # always offered: with no data for the island the card says why instead of hiding the option
        pick = net if net in names else SELFPLAY   # the live record is the default, even for an island that has none (the card says so)
        if pick == SELFPLAY and blob is None:
            note = (f"Island {isl} has no per-pairing self-play record: its stages ran before the pairing logging (2026-12-17), or have not finished a stage on it yet. "
                    "Pick another island or all islands, or the stored grid.") if isl else "No self-play record yet."
            return json.dumps({"nets": names, "net": SELFPLAY, "isl": isl, "chart": None, "note": note}).encode()
        if pick == SELFPLAY:
            hit = _gg.get((SELFPLAY, isl))
            if hit is None or (hit[0] != key and time.time() - hit[2] > 600):   # the live record grows every minute: re-solve (with the uncertainty draws) at most every 10 minutes
                hit = _gg[(SELFPLAY, isl)] = (key, gem_chart.chart(blob), time.time())
            return json.dumps({"nets": names, "net": pick, "isl": isl, "chart": hit[1]}).encode()
        name, t = next(r for r in rows if r[0].endswith("gemgrid/" + pick))
        hit = _gg.get(name)
        if hit is None or hit[0] != t:
            blob = json.loads(db.execute("SELECT body FROM blobs WHERE name=?", (name,)).fetchone()[0])
            hit = _gg[name] = (t, gem_chart.chart(blob))
        return json.dumps({"nets": names, "net": pick, "chart": hit[1]}).encode()
    finally:
        db.close()


HEAVY = ("matchups", "sp", "chargems", "chargemopp", "gempairs", "gems", "agents")


def archived_islands():
    """Island letters hidden from the dashboard (table archived; python -m yomi archive <letters>): their data stays in the database and their nets on disk."""
    try:
        from yomi import db as yomidb
        return sorted(r[0] for r in yomidb.connect().execute("SELECT island FROM archived"))
    except Exception:
        return []


def slim(d, full, games, mx=5):
    """The page charts a few runs and shows game counts on one tab, so send only those in full: other runs carry
    their last point plus lastv/maxv, and batches drop their count tables unless games is set. full may hold
    "*" for everything (--dump and scripts)."""
    hide = archived_islands()   # archived islands (2026-12-15: G and H, dead ends): their runs and island views are left out; the data stays
    gone = set()
    if hide:
        from yomi import planner
        gone = {planner.ISL[i] for i in hide if i in planner.ISL}
        d = dict(d, runs=[r for r in d["runs"] if not any(r["id"] == f"full/{g}" or r["id"].startswith(f"full/{g}/") for g in gone)])
    runs = []
    for r in d["runs"]:
        # league summaries (one small row per round) always go in full: the Trends tab charts all of them
        if "*" in full or r["live"] or r["id"] in full or any(k.endswith("exploit_best") for k in r["metrics"]):
            runs.append(r)
        else:
            lp = {k: v for k, v in r["points"][-1].items() if k != "league"}
            runs.append(dict(r, points=[lp], partial=True, n=len(r["points"])))
    # the page never reads a run's config or per-matchup table (mby; the character matchups come from islmx), and a run's points are charted only for the
    # runs sent in full: drop them from the rest (2026-12-14: they were 57 KB of every league run, 10 MB of an 18 MB response)
    runs = [r if "*" in full or not r.get("partial") else {k: v for k, v in r.items() if k not in ("mby", "config")} for r in runs]
    batches = d["batches"] if games else [{k: v for k, v in b.items() if k not in HEAVY} for b in d["batches"]]
    # island matchups: the page pools the last 1, 3 or 5 rounds (or all, which asks with mx=99)
    islmx = {k: {r: v for r, v in sorted(rs.items())[-mx:]} for k, rs in d["islmx"].items()} if mx < 99 else d["islmx"]
    if hide:
        islmx = {k: v for k, v in islmx.items() if k not in gone}
        d = dict(d, islands={k: v for k, v in d["islands"].items() if k not in gone}, settled=[x for x in d["settled"] if x["island"] not in hide])
    return dict(d, runs=runs, batches=batches, islmx=islmx, now=None)


class Handler(BaseHTTPRequestHandler):
    root = None

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # Datadog APM (python/ddspan.py): one span per request, resource "GET /api/data", tagged with the status code
    def send_response(self, code, message=None):
        self._dd_code = code
        super().send_response(code, message)

    def _traced(self, method, fn):
        with ddspan.span("http.request", resource=f"{method} {urlparse(self.path).path}", root=True, **{"http.method": method}) as s:
            fn()
            ddspan.tags(s, **{"http.status_code": str(getattr(self, "_dd_code", ""))})

    def do_POST(self):
        self._traced("POST", self._post)

    def do_GET(self):
        self._traced("GET", self._get)

    def _post(self):
        # league controls (python/trainctl.py): /api/control/<pause|resume|stop|stop-now|start>
        import trainctl
        act = self.path.rsplit("/", 1)[-1]
        fn = {"pause": trainctl.pause, "resume": trainctl.resume, "stop": trainctl.stop, "start": trainctl.start,
              "stop-now": lambda: trainctl.stop(now=True)}.get(act)
        if not self.path.startswith("/api/control/") or fn is None:
            self.send_error(404); return
        if self.headers.get("X-Yomi-Control") != "1":   # only the page's own buttons (a plain cross-site form cannot set it)
            self.send_error(403); return
        try:
            self._json({"message": fn(), "status": trainctl.status()})
        except Exception as e:
            self._json({"message": f"error: {e}"}, 500)

    def _get(self):
        if self.path.startswith("/api/control"):
            import trainctl
            self._json(trainctl.status()); return
        if self.path.startswith("/api/delta"):   # what the page polls: only what changed since the version it has (python/dashdelta.py)
            q = parse_qs(urlparse(self.path).query, keep_blank_values=True)
            sc = scan_shared(self.root)
            key = (id(sc), (q.get("full") or [""])[0], (q.get("games") or ["0"])[0], int((q.get("mx") or ["5"])[0]), tuple(archived_islands()))
            with _cut_lock:   # one page at a time cuts; the others then find it done
                hit = _cuts.get(key)
                if hit is None:
                    for k in [k for k in _cuts if k[0] != key[0]] + list(_cuts)[:-2]:   # older scans, and at most three views of this one
                        _cuts.pop(k, None)
                    hit = _cuts[key] = (*dashdelta.cut(slim(sc, set(key[1].split(",")) - {""}, key[2] == "1", key[3])), sc)   # holding sc keeps its id from being reused
                body = dashdelta.since(hit[0], hit[1], (q.get("since") or [""])[0])
            ctype = "application/json"
        elif self.path.startswith("/api/data"):
            q = parse_qs(urlparse(self.path).query)
            sc = scan_shared(self.root)
            mx = int((q.get("mx") or ["5"])[0])
            key = (id(sc), (q.get("full") or [""])[0], (q.get("games") or ["0"])[0], mx, tuple(archived_islands()))
            hit = _bodies.get(key)
            if hit is None:   # the same scan answers every page: serialize it (18 MB) and gzip it once, not per request
                d = slim(sc, set((q.get("full") or [""])[0].split(",")) - {""}, (q.get("games") or ["0"])[0] == "1", mx)
                try:
                    raw = json.dumps(d, allow_nan=False).encode()   # the common case: nothing to clean, no walk of the 5 MB structure
                except ValueError:
                    raw = json.dumps(finite(d)).encode()   # a trainer logged a NaN or Infinity: send null instead
                _bodies.clear(); hit = _bodies[key] = (raw, hashlib.sha1(raw).hexdigest()[:16], gzip.compress(raw, 5))
            body = hit[0]
            ctype = "application/json"
        elif self.path.startswith("/api/gemgrid"):
            try:
                q = parse_qs(urlparse(self.path).query)
                body = gemgrid_json(q.get("net", [""])[0], q.get("isl", [""])[0])
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/aboutislands"):
            try:
                import island_docs
                body = json.dumps(island_docs.island_docs()).encode()
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/investigations"):   # the open and closed investigations (python/yomi/investigations.py)
            try:
                from yomi import investigations
                c = investigations.connect()
                try:
                    body = json.dumps(investigations.overview(c, closed=True)).encode()
                finally:
                    c.close()
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/panelgen"):
            try:
                body = panel_generations()
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/xexp"):
            try:
                body = shared_exploiters()
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/island"):
            letter = (parse_qs(urlparse(self.path).query).get("letter") or [""])[0]
            try:
                body = island_detail(letter)
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.startswith("/api/history"):
            try:
                body = json.dumps({"history": history_rows()}).encode()
            except Exception as e:
                body = json.dumps({"error": repr(e)}).encode()
            ctype = "application/json"
        elif self.path.split("?")[0] in ("/web/app.js", "/web/app.css") and os.path.exists(os.path.join(os.path.dirname(HERE), "web", "dist", self.path.split("?")[0][5:])):
            body = open(os.path.join(os.path.dirname(HERE), "web", "dist", self.path.split("?")[0][5:]), "rb").read()
            ctype = "text/javascript; charset=utf-8" if self.path.split("?")[0].endswith(".js") else "text/css"
        elif self.path in ("/", "/index.html"):
            body = open(os.path.join(HERE, "dashboard.html"), "rb").read()
            if os.path.exists(os.path.join(os.path.dirname(HERE), "web", "dist", "app.css")):
                body = body.replace(b"</head>", b'<link rel="stylesheet" href="/web/app.css">\n</head>', 1)
            ctype = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        # The data is a few MB and mostly unchanged between polls: answer "not modified" when the browser
        # already has it, and gzip it otherwise (about 10x smaller, which matters on a phone).
        tag = '"%s"' % (hit[1] if self.path.startswith("/api/data") else hashlib.sha1(body).hexdigest()[:16])
        if self.headers.get("If-None-Match") == tag:
            self.send_response(304)
            self.send_header("ETag", tag)
            self.end_headers()
            return
        gz = "gzip" in (self.headers.get("Accept-Encoding") or "") and len(body) > 4096
        if gz:
            body = hit[2] if self.path.startswith("/api/data") else gzip.compress(body, 5)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("ETag", tag)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


# ---- parse cache on disk ----
# Reading the logs cold takes over a minute (several GB of metrics.jsonl). Everything parsed so far, including how far
# each growing metrics.jsonl has been read, is saved next to the data and loaded at start, so a restart only reads what
# changed. The file is tied to this script (its size and mtime): editing the parsers starts from scratch.
CACHE_FILE = os.path.join(os.path.dirname(HERE), "data", "dashboard-cache.pkl")
_saved_marker = [None]


PARSE_VERSION = 1   # bump when a change to the parsing is not visible in the parse functions' own source (a regex above them, say)


def _code_stamp():
    """The parsed-file cache is valid as long as the parsing code is unchanged (2026-12-13: it used to be the whole file's mtime, so every chart edit cost
    a 4-6 minute cold parse of 5 GB of metrics.jsonl). Edits to the charts, the page or the routes keep the cache."""
    import hashlib, inspect
    src = "".join(inspect.getsource(f) for f in (parse_jsonl, parse_log, parse_shard, add_counts, read_text))
    return (PARSE_VERSION, hashlib.md5(src.encode()).hexdigest())


def load_cache():
    try:
        with open(CACHE_FILE, "rb") as f:
            stamp, cache, jsonl = pickle.load(f)
        if stamp == _code_stamp():
            _cache.update(cache); _jsonl.update(jsonl)
            _saved_marker[0] = (len(_cache), sum(c[1] for c in _cache.values()))
            print(f"loaded {len(_cache)} parsed files from {CACHE_FILE}", flush=True)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, AttributeError, ImportError):
        pass  # no cache, an old one, or a damaged one: parse from scratch


def save_cache_loop(every=60):
    while True:
        time.sleep(every)
        try:
            with _scan_lock:  # not while a scan is changing the tables
                marker = (len(_cache), sum(c[1] for c in _cache.values()))
                if marker == _saved_marker[0]:
                    continue
                tmp = CACHE_FILE + ".tmp"
                with open(tmp, "wb") as f:
                    pickle.dump((_code_stamp(), _cache, _jsonl), f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, CACHE_FILE)
                _saved_marker[0] = marker
        except Exception as e:  # a full disk or a locked file must not stop the dashboard
            print("cache not saved:", e, flush=True)


WATCHED = ("dashboard.py", "island_docs.py", "gem_chart.py", "panel_members.py", "registry.py", "trainctl.py", "yomi/db.py", "yomi/db_schema.py", "yomi/db_import.py", "yomi/planner.py")


def reloader():
    """Run the server as a child process and start it again when one of its Python files changes (or when it dies): no more dashboard restarts by hand.
    The page itself (dashboard.html, web/) is read per request and needs none; `npm run dev` in web/ adds hot reload to it."""
    import subprocess
    def stamp():
        return tuple(os.path.getmtime(os.path.join(HERE, f)) if os.path.exists(os.path.join(HERE, f)) else 0 for f in WATCHED)
    while True:
        seen = stamp()
        child = subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env=dict(os.environ, YOMI_DASH_CHILD="1"))
        try:
            while child.poll() is None and stamp() == seen:
                time.sleep(2)
        except KeyboardInterrupt:
            child.terminate()
            return
        if child.poll() is None:
            print("dashboard: a Python file changed, restarting the server", flush=True)
            child.terminate()
            try:
                child.wait(15)
            except subprocess.TimeoutExpired:
                child.kill()
        else:
            print(f"dashboard: the server exited ({child.returncode}), restarting in 3 s", flush=True)
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(HERE), "data"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from other devices on your network")
    ap.add_argument("--dump", action="store_true", help="print the scanned data as JSON and exit")
    ap.add_argument("--no-reload", action="store_true", help="do not restart the server when its Python files change")
    a = ap.parse_args()
    if not a.dump and not a.no_reload and not os.environ.get("YOMI_DASH_CHILD"):
        return reloader()
    root = os.path.abspath(a.root)
    if a.dump:
        json.dump(scan(root), sys.stdout, indent=1)
        return
    Handler.root = root
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"dashboard for {root} at http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
