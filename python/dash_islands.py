"""What the dashboard shows about the league's islands, all from the run database: training curves, character matchups, settledness, the Island tab, panel scores and the
shared exploiters. An island is named by its letter ("U") or by its folder under data/full ("exabU"); a stage folder is "<folder>/rNN-<population>-<role>"."""
import contextlib, json, os, re, time

from dash_files import add_wins
from dashdelta import finite
from yomi import db as yomidb

LIVE_SECONDS = 180   # a run is live when a row arrived this lately
SETTLED_SECONDS = 60   # the settledness table is computed at most this often
POPULATIONS = (None, "steady", "reader", "m1", "m2", "m3")
LEAGUE_EXPLOITERS = ("le1", "le2")


def isl_match(rid):
    """(island folder, round, population or None, role) of an island stage folder ("full/<folder>/rNN-..."), or None. A league exploiter (L) is population
    "le1"/"le2" with role "exploiter"; what it tries to beat is the three mains, so its win rate is its eval field_min. The folder name is read by
    yomi.db.classify, the same parser the stages table is built with."""
    if not rid.startswith("full/") or rid.count("/") != 2:
        return None
    top, rnd, pop, role, _ = yomidb.classify(rid[5:])
    if not rnd or ".broken" in rid:
        return None
    if role == "league-exploiter":
        return (top, rnd, pop, "exploiter") if pop in LEAGUE_EXPLOITERS else None
    if role not in ("main", "exploiter"):
        return None
    pop = None if pop == role else pop
    return (top, rnd, pop, role) if pop in POPULATIONS else None


def is_island_run(rid):
    """An island main or exploiter stage folder (not one of L's league exploiters)."""
    m = isl_match(rid)
    return bool(m) and m[2] not in LEAGUE_EXPLOITERS


def archived_islands():
    """Island letters hidden from the dashboard (table archived; python -m yomi archive <letters>): their data stays in the database and their nets on disk."""
    try:
        return sorted(r[0] for r in yomidb.connect().execute("SELECT island FROM archived"))
    except Exception:
        return []


# ---- the curves of each round, and its character matchups ----

def _stages(db):
    """Island stage folders in the database that isl_match accepts: (island folder, round, population or None, role, stage id, time of the last row)."""
    for sid, d, t_last in db.execute("SELECT id, dir, t_last FROM stages WHERE round IS NOT NULL AND status != 'broken' AND rows > 0"):
        m = isl_match("full/" + d)
        if m:
            yield (*m, sid, t_last)


def _target_rate(pop):
    """The column with an exploiter's win rate against what it trains against: the frozen main, or for a league exploiter its worst against the three mains."""
    return "field_min" if pop in LEAGUE_EXPLOITERS else "vs_target"


def islands_of_db():
    """Each league island's stages, round by round: {island: {population: {round: {n, t, pts, live}}}}. A main's pts are the evals of its round (step, field mean, field worst
    case, win rate vs Hard, name of the weakest field opponent); an exploiter is population "x_<population>" with pts (step, win rate against its target). The page
    chains the rounds into one history per island."""
    db = yomidb.connect()
    out, now = {}, time.time()
    for top, rnd, pop, role, sid, t_last in _stages(db):
        if role == "exploiter":
            name, column = "x_" + (pop or "main"), _target_rate(pop)
            columns, logged = column, f"{column} IS NOT NULL"
        else:
            name, columns = pop or "main", "field_mean, field_min, vs_hard, field_worst"
            logged = "(field_mean IS NOT NULL OR field_min IS NOT NULL OR vs_hard IS NOT NULL)"
        points = [list(r) for r in db.execute(f"SELECT step, {columns} FROM iters WHERE stage_id=? AND {logged} ORDER BY t, step", (sid,))]
        if role == "exploiter" and not points:
            continue
        step, t = db.execute("SELECT step, t FROM iters WHERE stage_id=? ORDER BY t DESC, step DESC LIMIT 1", (sid,)).fetchone()
        live = now - (t_last or 0) < LIVE_SECONDS and db.execute("SELECT status FROM stages WHERE id=?", (sid,)).fetchone()[0] == "running"
        out.setdefault(top, {}).setdefault(name, {})[rnd] = {"n": step, "t": t, "pts": points, "live": live}
    return out


def islands_of(runs):
    """islands_of_db() from the runs of a scan."""
    out = {}
    for r in runs.values():
        m = isl_match(r["id"])
        if not m or not r["points"]:
            continue
        top, rnd, pop, role = m
        if role == "exploiter":
            name, column = "x_" + (pop or "main"), _target_rate(pop)
            points = [[p["step"], p[column]] for p in r["points"] if isinstance(p.get(column), (int, float))]
            if not points:
                continue
        else:
            name = pop or "main"
            points = [[p["step"], p.get("field_mean"), p.get("field_min"), p.get("vs_hard"), p.get("field_worst")] for p in r["points"]
                      if any(isinstance(p.get(k), (int, float)) for k in ("field_mean", "field_min", "vs_hard"))]
        last = r["points"][-1]
        out.setdefault(top, {}).setdefault(name, {})[rnd] = {"n": last.get("step", 0), "t": last.get("t"), "pts": points, "live": r["live"]}
    return out


_matchup_sums = {}   # island -> round -> matchup sums; a round older than its island's last two is final and is not summed again


def island_matchups_db():
    """Character matchups of each island's main stages, round by round: {island: {round: {game type: {"A|B": [wins of A, wins of B]}}}}. Game types: "all" (every game of
    the round), plus "net vs net", "net vs past net" and "net vs hard" for rounds trained since full_stream.py logs them (2026-12-11). The populations of a round are pooled.
    SQL makes the sums (a temp table maps stages to island and round), and only for the rounds that are not kept yet and each island's last two: all of them were
    950,000 rows and 2.6 s of Python every 15 s."""
    with contextlib.closing(yomidb.connect()) as db:   # the temp table's rows open a transaction: left open it holds the database's log back (2026-12-27: 10 GB)
        return _matchup_sums_of(db)


def _matchup_sums_of(db):
    mains = [(sid, top, rnd) for top, rnd, _, role, sid, _ in _stages(db) if role == "main"]
    rounds = {}
    for _, top, rnd in mains:
        rounds.setdefault(top, set()).add(rnd)
    for top in _matchup_sums:   # rounds that are gone
        for rnd in set(_matchup_sums[top]) - rounds.get(top, set(_matchup_sums[top])):
            del _matchup_sums[top][rnd]
    wanted = {(top, rnd) for top, rnds in rounds.items() for rnd in rnds if rnd not in _matchup_sums.get(top, {}) or rnd in sorted(rnds)[-2:]}
    db.execute("CREATE TEMP TABLE IF NOT EXISTS mx_stage(stage_id INTEGER PRIMARY KEY, island TEXT, rnd INTEGER)")
    db.execute("DELETE FROM mx_stage")
    db.executemany("INSERT OR REPLACE INTO mx_stage VALUES(?,?,?)", [m for m in mains if m[1:] in wanted])
    fresh = {}
    for top, rnd, label, a, b, wins_a, wins_b in db.execute(
            "SELECT x.island, x.rnd, m.label, m.a, m.b, SUM(m.wins_a), SUM(m.wins_b) FROM stage_matchups m JOIN mx_stage x ON x.stage_id = m.stage_id "
            "GROUP BY x.island, x.rnd, m.label, m.a, m.b"):
        fresh.setdefault(top, {}).setdefault(rnd, {}).setdefault(label, {})[f"{a}|{b}"] = [wins_a, wins_b]
    for top, sums in fresh.items():
        _matchup_sums.setdefault(top, {}).update(sums)
    return {top: dict(sums) for top, sums in _matchup_sums.items() if sums}


def island_matchups(runs):
    """island_matchups_db() from the runs of a scan."""
    out = {}
    for r in runs.values():
        m = isl_match(r["id"])
        if not m or m[3] != "main" or not r.get("mby"):
            continue
        by_type = out.setdefault(m[0], {}).setdefault(m[1], {})
        for label, matchups in r["mby"].items():
            add_wins(by_type.setdefault(label, {}), matchups)
    return out


def islands_view(runs):
    """(curves, matchups) of the islands from the database; if reading it fails (locked, say), from the runs that the scan has."""
    try:
        return islands_of_db(), island_matchups_db()
    except Exception as e:
        print("dashboard: database read failed, using the scan's runs:", e, flush=True)
        return islands_of(runs), island_matchups(runs)


# ---- settledness ----

_settled = [0.0, []]   # when the table was computed, its rows


def _pool_and_thinning(island):
    """The size of the island's opponent pool, how many nets thinning (python/yomi/thin.py) would take out of it, and whether it does; None if that cannot be told."""
    try:
        import registry
        from yomi import thin
        finished = registry.finished_rounds(registry.ISLANDS[island]["dir"], 999)
        next_round = 1 + max([thin._rnd(p) for p in finished] or [0])
        db = thin._db()
        return {"pool": len(registry.pool_for(island, next_round, thin=False)),
                "thinned": db.execute("SELECT COUNT(*) FROM thinned WHERE island=?", (island,)).fetchone()[0], "on": thin.switched_on(island, db)}
    except Exception:
        return None


def settledness():
    """Each island's settledness (python/yomi/planner.py, from the run database): rounds, score (<= 1 = flat), and the latest round's four signals."""
    if time.time() - _settled[0] < SETTLED_SECONDS and _settled[1]:
        return _settled[1]
    try:
        from yomi import planner
        planner.SOURCE = "db"
        rows = []
        for island in planner.ISL:
            s = planner.status(island)
            last = s["history"].get(str(s["last_round"])) or s["history"].get(s["last_round"]) or {}
            signals, ratios = last.get("signals", {}), last.get("ratios", {})
            rows.append({"island": island, "rounds": s["rounds"], "settled": s["settled"], "score": s["score"], "round": s["last_round"], "signals": signals, "ratios": ratios,
                         "thin": _pool_and_thinning(island), "slots": planner.slots(signals, ratios)})
        _settled[:] = [time.time(), rows]
    except Exception as e:
        print("settledness failed:", e, flush=True)
    return _settled[1]


# ---- the Island tab ----

# the columns of a panel row that are not an opponent's win rate
PANEL_META = {"t", "tag", "name", "path", "panel_mean", "held_out_mean", "worst", "hard", "engine", "arm", "variant", "by_char", "by_char_of", "line", "n", "games", "seed",
              "xholdout", "xholdout_n", "sealed", "sealed_raw", "field", "headline"}
_details = {}   # island letter -> (fingerprint of what it depends on, JSON bytes)


def _round_summaries(db, letter):
    """{round: {key: value}} of the island's round_stats (one reader population: reader_*; seconds)."""
    rounds = {}
    for rnd, key, value in db.execute("SELECT round, key, value FROM round_stats WHERE island=? AND value IS NOT NULL "
                                      "AND (key LIKE 'reader\\_%' ESCAPE '\\' OR key IN ('seconds','round_seconds'))", (letter,)):
        rounds.setdefault(rnd, {})[key.replace("reader_", "")] = value
    return {str(rnd): values for rnd, values in sorted(rounds.items())}


def _vocabulary():
    try:
        with open(os.path.join(yomidb.F, "vocab.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _panel_runs(db, letter, folder):
    """Every held-out panel run of the island's nets, with the win rate against each opponent and with each character and gem."""
    vocab = _vocabulary()

    def named(rates, kind):   # the per-character rows are keyed by the character and gem numbers of the engine's vocabulary
        names = vocab.get(kind) or []
        return {names[int(k)] if str(k).isdigit() and int(k) < len(names) else str(k): v for k, v in (rates or {}).items()}

    out = []
    for pid, t, tag, name, path, mean, held_out, hard, worst, raw in db.execute(
            "SELECT id, t, tag, name, path, panel_mean, held_out_mean, hard, worst, raw FROM panel WHERE path LIKE ? ORDER BY t", (f"%/{folder}/r%",)):
        try:
            row = json.loads(raw)
        except (TypeError, ValueError):
            row = {}
        stage = re.search(r"/r(\d+)-[a-z0-9]+-(main|exploiter)(?:/([^/]+))?\.pt$", (path or "").replace("\\", "/"))
        sealed, by_char = row.get("sealed_by") or {}, row.get("by_char") if row.get("by_char_of") == "sealed" else None
        if sealed and hard is not None:
            worst = min({"hard": hard, **sealed}.items(), key=lambda kv: kv[1])[0]
        out.append({"id": pid, "t": t, "tag": tag, "name": name,
                    "round": int(stage[1]) if stage else None, "role": stage[2] if stage else None, "net": stage[3] if stage else None,
                    "series": bool(re.match(rf"^{letter}-r\d+$", tag or "")), "panel": mean, "held": held_out, "hard": hard, "worst": worst,
                    "headline": row.get("headline"), "sealed": row.get("sealed"), "xh": row.get("xholdout"), "field": row.get("field"),
                    "opp": {**{k: v for k, v in row.items() if k not in PANEL_META and isinstance(v, (int, float))}, **{"vs " + n: v for n, v in sealed.items()}},
                    "by_char": {"c": named(by_char.get("c"), "characters"), "g": named(by_char.get("g"), "gems")} if by_char else by_char})
    return out


def _opponent_kind(opp, owner):
    """[the island a league opponent belongs to, what it is, its round]."""
    if opp == "hard":
        return ["", "hard", 0]
    m = re.match(r"^([^/]+)/r(\d+)-[a-z0-9]", opp)
    if m:
        return [owner.get(m[1], m[1]), "exploiter" if "exploiter" in opp else "main", int(m[2])]
    return [owner.get(opp.split("/")[0], ""), "base", 0]


def _opponent_mix(db, letter):
    """The opponents of each round's main, most played first ({round: [[opponent, games, wins]]}), and what each of them is."""
    import registry
    owner = {os.path.basename(island["dir"]): k for k, island in registry.ISLANDS.items()}
    rounds, who = {}, {}
    for rnd, opp, games, wins in db.execute(
            "SELECT s.round, p.opp, SUM(p.games), SUM(p.wins) FROM league_play p JOIN stages s ON s.id = p.stage_id "
            "WHERE s.island = ? AND s.role = 'main' AND s.round IS NOT NULL GROUP BY s.round, p.opp", (letter,)):
        rounds.setdefault(str(rnd), []).append([opp, games, wins])
        if opp not in who:
            who[opp] = _opponent_kind(opp, owner)
    for played in rounds.values():
        played.sort(key=lambda x: -x[1])
    return {"rounds": rounds, "who": who}


def _character_opponents(db, letter):
    try:
        import charskill
        return charskill.beta(letter, db)
    except Exception:
        return None


def island_detail(letter):
    """Everything the Island tab shows about one island, as JSON bytes: its header (rounds, settledness, pool, thinning, character opponents), the round-by-round summary, every
    held-out panel run of its nets, and the opponent mix of each round's main with who owns each opponent. Kept until the stage, panel or archive counts change, so a
    poll costs one small query."""
    import registry
    island = registry.ISLANDS.get(letter)
    if not island:
        return json.dumps({"error": "unknown island"}).encode()
    db = yomidb.connect()
    folder, archived = os.path.basename(island["dir"]), archived_islands()
    fingerprint = (db.execute("SELECT COUNT(*), COALESCE(MAX(t_last),0), COALESCE(SUM(rows),0) FROM stages WHERE island=?", (letter,)).fetchone(),
                   db.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM panel WHERE path LIKE ?", (f"%/{folder}/r%",)).fetchone(), tuple(archived))
    kept = _details.get(letter)
    if kept and kept[0] == fingerprint:
        return kept[1]
    out = {"letter": letter, "dir": folder, "lineage": registry.LINEAGE.get(letter, letter), "archived": letter in archived}
    settled = next((x for x in settledness() if x["island"] == letter), None)
    if settled:
        out["header"] = {k: settled.get(k) for k in ("rounds", "round", "settled", "score", "thin", "slots")}
    out.update(char_opps=_character_opponents(db, letter), rounds=_round_summaries(db, letter), panel=_panel_runs(db, letter, folder), mix=_opponent_mix(db, letter))
    body = json.dumps(finite(out), allow_nan=False).encode()
    _details[letter] = (fingerprint, body)
    return body


# ---- panel generations and shared exploiters ----

def panel_generations():
    """Panel scores by generation (a generation = one sealed set, python/panel_members.py), as JSON bytes: per generation, per island, per round the newest row's Hard, sealed
    and field and the fixed score (mean of Hard and sealed: the two parts that are the same opponents for every net of the generation, so islands and rounds compare
    directly)."""
    db = yomidb.connect()
    gens = [{"gen": g, "t": t, "members": json.loads(m or "[]"), "note": n or ""} for g, t, m, n in db.execute("SELECT gen, t, members, note FROM panel_gen ORDER BY gen")]
    by_set = {frozenset(g["members"]): g["gen"] for g in gens}
    data = {g["gen"]: {} for g in gens}
    for tag, name, raw in db.execute("SELECT tag, name, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY line"):
        m = re.match(r"^([A-Z])-r(\d+)$", tag or "")
        if not m or not re.match(r"^[A-Z]-r\d+r$", name or ""):
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        gen = int(row["panel_gen"]) if row.get("panel_gen") else by_set.get(frozenset(row.get("sealed_by") or {}))
        if gen not in data:
            continue
        hard, sealed = row.get("hard"), row.get("sealed")
        fixed = None if hard is None or sealed is None else (hard + sealed) / 2
        data[gen].setdefault(m[1], {})[int(m[2])] = {"hard": hard, "sealed": sealed, "field": row.get("field"), "fixed": fixed}   # a rescore of the same net replaces the earlier row
    return json.dumps(finite({"gens": gens, "data": {str(gen): islands for gen, islands in data.items()}})).encode()


def _shared_curve(db, stage):
    """A shared exploiter's win rate against each target (vs_<island>) per logged step of a stage."""
    stage_id = db.execute("SELECT id FROM stages WHERE dir=?", (stage,)).fetchone()
    if not stage_id:
        return []
    is_target = lambda key: key.startswith("vs_") and not key.startswith("vs_hard")
    steps = {}   # from the table format (iter_extra) and the older JSON column
    for step, key, value in db.execute("SELECT step, key, value FROM iter_extra WHERE stage_id=? AND key LIKE 'vs\\_%' ESCAPE '\\' ORDER BY step", stage_id):
        if is_target(key):
            steps.setdefault(step, {})[key] = value
    for step, extra in db.execute("SELECT step, extra FROM iters WHERE stage_id=? AND extra LIKE '%vs_%' ORDER BY step", stage_id):
        steps.setdefault(step, {}).update({k: v for k, v in json.loads(extra or "{}").items() if is_target(k)})
    return [{"step": step, **rates} for step, rates in sorted(steps.items())]


def shared_exploiters():
    """The shared (cross-island) exploiters, as JSON bytes: per exploiter its chunks (targets, status, worst win rate and the rate against each target) and the learning curve
    of the chunk in progress."""
    db = yomidb.connect()
    chunks_of = {}
    for k, gen, chunk, t, stage, targets, iters, status, rate, per_target in db.execute(
            "SELECT k, gen, chunk, t, stage, targets, iters, status, win_rate, per_target FROM shared_exploit ORDER BY k, gen, chunk"):
        chunks_of.setdefault(str(k), []).append({"gen": gen, "chunk": chunk, "t": t, "stage": stage, "targets": json.loads(targets or "[]"), "iters": iters, "status": status,
                                                 "win_rate": rate, "per_target": json.loads(per_target) if per_target else None})
    exploiters = []
    for k, chunks in chunks_of.items():
        now = chunks[-1]
        count = lambda word: sum(word in c["status"] for c in chunks)
        try:
            curve = _shared_curve(db, now["stage"])
        except Exception:
            curve = []
        exploiters.append({"k": k, "gen": now["gen"], "chunk": now["chunk"], "targets": now["targets"], "status": now["status"], "iters": now["iters"],
                           "snapshots": count("snapshot"), "resets": count("reset"), "retargets": count("retarget"), "curve": curve, "chunks": chunks[-40:]})
    return json.dumps({"exploiters": exploiters, "snapshots": sum(e["snapshots"] for e in exploiters)}).encode()
