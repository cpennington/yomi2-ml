"""One-way copy of league results to Datadog as structured logs (2026-12-22, Cale: logs instead of custom metrics; a trial of two dashboard views).

  python python/dd_logs.py          # print what would be sent
  python python/dd_logs.py --send   # one JSON line each to the local Datadog Agent's TCP log port (127.0.0.1:10518, scripts/datadog_logs_setup.ps1)

  python python/dd_logs.py --send --service yomi-results-test --set D-r48.sealed=0.1 --set T-D.win_rate=10   # a test: changed values in the outgoing lines only

Only changes are sent (2026-12-29, Cale: "in general only send changes"). The lines are taken in units (unit()): a round of an island, an island's loop turns, a whole table. A unit goes whole
when any of its lines differs from when it was last sent, so a dashboard shows the lines with the highest "sent" (the run's start in Unix seconds) of each unit. Nothing is repeated for its
age: what Datadog forgets is gone there (Cale: "I'll handle expiry, don't send extra data"). --set (NET or ISLAND-OPPONENT.FIELD=VALUE) is refused for the real service. Lines, by "kind":
  score    island, round, sealed (the newest panel generation's sealed score), net
  pair     island, net, opponent, opponent_net, win_rate (percent, of the island's newest net against the opponent island's newest): one cell of the grid, both ways round
The other kinds are in python/dd_rows.py; live training progress is sent by the trainer (python/dd_live.py).
yomi.db stays the authority; nothing is read back."""
import argparse, json, os, socket, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SERVICE = "yomi-results"
PORT = int(os.environ.get("YOMI_DD_LOG_PORT", "10518"))


def score_rows(rows, letters, rnd):
    """rows: db.sealed_rows, oldest first; letters: {stage folder: island}; rnd: path -> round. One line per scored main of the newest generation, the newest score of a net."""
    top = max((int(r[5]) for r in rows), default=0); out = {}
    for _, _, _, path, s, g in rows:
        I = letters.get(os.path.dirname(os.path.dirname(path)))
        if int(g) == top and I and rnd(path) and path.endswith("-reader-main/best.pt"):
            out[path] = dict(kind="score", island=I, round=rnd(path), sealed=round(s, 4), net=f"{I}-r{rnd(path)}")
    return sorted(out.values(), key=lambda r: (r["island"], r["round"]))


def pair_rows(nets, res):
    """nets: [(name, island, path)], one per island; res: tournament.results. One line per ordered pair that was played."""
    return [dict(kind="pair", island=I, net=n, opponent=J, opponent_net=m, win_rate=round(100 * res[p, q], 1)) for n, I, p in nets for m, J, q in nets if (p, q) in res]


def changed(rows, sets):
    """The rows with each 'NET or ISLAND-OPPONENT.FIELD=VALUE' applied to copies; an entry that matches no row or field is an error."""
    rows = [dict(r) for r in rows]
    for x in sets:
        key, v = x.split("=", 1); who, field = key.split(".", 1); hit = [r for r in rows if field in r and who == (f"{r['island']}-{r['opponent']}" if r["kind"] == "pair" else r["net"])]
        if len(hit) != 1:
            raise SystemExit(f"--set {x}: {len(hit)} lines have it")
        hit[0][field] = float(v)
    return rows


from dd_live import clock


def _message(r):
    if r["kind"] in ("score", "pair"):
        return f"yomi2 {r['kind']} {r['net']}" + (f" vs {r['opponent_net']}" if r["kind"] == "pair" else "")
    return " ".join(["yomi2", r["kind"], *(str(v) for v in list(r.values())[1:4] if isinstance(v, (str, int)))])[:200]


def envelope(rows, sent, service=SERVICE):
    return [dict(r, sent=sent, sent_at=clock(sent), message=_message(r), service=service, ddsource="yomi2") for r in rows]


WEEK = 7 * 86400
BLOB = "data/full/exp/datadog-all-islands.json"   # when every island's own tables were last sent


def collect(island=None, every=False, league=True, jobs=False):
    """[rows] and the names of the groups that failed. league: scores, pairs and the league tables; jobs: the experiments; island: that island's opponents, characters and gems;
    every: those of all islands. A group that fails leaves the others alone."""
    import matchup_ranges, registry, tournament as T
    import dd_rows as R
    from yomi.db import connect, sealed_rows
    db = connect(); out, bad = [], []

    def scores():
        roster = T.roster(db); new = set(T.latest(roster))
        return score_rows(sealed_rows(db), {v["dir"]: k for k, v in registry.ISLANDS.items()}, registry.round_of) + pair_rows([n for n in roster if n[0] in new], T.results(db))
    todo = ([("scores", scores), ("league", lambda: R.league(db)), ("matchup ranges", lambda: R.matchup_ranges(matchup_ranges.report()))] if league else []) + ([("experiments", lambda: R.experiments(db))] if jobs else [])
    todo += [(f"island {I}", lambda I=I: R.island(db, I)) for I in (list(registry.ISLANDS) if every else [island] if island else []) if db.execute("SELECT 1 FROM panel WHERE path LIKE ? LIMIT 1",
             (f"%/{os.path.basename(registry.ISLANDS[I]['dir'])}/r%",)).fetchone()]
    for name, f in todo:
        try:
            out += f()
        except Exception as e:
            bad.append(f"{name} ({type(e).__name__}: {e})")
    return out, bad


def week_passed(now):
    from yomi.db import get_blob
    r = get_blob(BLOB)
    return not r or now - r["sent"] > WEEK


BY_ROUND = ("score", "round", "mix", "panel_opponent", "loop_main", "mix_opponent", "panel_part", "char_round", "gem_round")   # a unit is a finished round of an island
BY_ISLAND = ("loop_turn", "loop_now")   # the charts read an island's whole newest set
TABLES = "tables"   # where the marks of the kinds that go as whole tables are kept
MARKS = "data/full/exp/datadog-rounds-%s.json"   # per island (and TABLES): what each unit's lines were when last sent


def unit(r):
    """(island or TABLES, name): the lines that go together. Every other kind is a whole table (job, arm, ladder, investigation, history, settled, shared_*): rows can leave those."""
    k = r["kind"]
    if k in BY_ROUND:
        return r["island"], f"{k} {r['round']}"
    if k == "gen_score":
        return r["island"], f"{k} {r['generation']} {r['round']}"
    if k == "pair":
        return r["island"], f"{k} {r['opponent']}"
    return (r["island"], k) if k in BY_ISLAND else (TABLES, k)


def unit_marks(rows):
    """{island or TABLES: {unit: digest of its lines}}."""
    import hashlib
    groups = {}
    for r in rows:
        groups.setdefault(unit(r), []).append(json.dumps(r, sort_keys=True))
    out = {}
    for (I, k), v in groups.items():
        out.setdefault(I, {})[k] = hashlib.sha1("\n".join(sorted(v)).encode()).hexdigest()[:16]
    return out


def unsent(rows, marks, old):
    """rows without the units whose lines are the same as when they were last sent. marks: unit_marks(rows); old: the stored ones."""
    same = {(I, k) for I, m in marks.items() for k, v in m.items() if old.get(I, {}).get(k) == v}
    return [r for r in rows if unit(r) not in same]


def keep_marks(marks):
    """Adds what this send held to the stored marks: a send holds the league's tables, but the opponents, characters and gems of one island only (2026-12-29: replacing the marks made every
    island forget its own at the others' sends, so its rounds went again each time)."""
    from yomi.db import get_blob, put_blob
    for I, m in marks.items():
        put_blob(MARKS % I, {**(get_blob(MARKS % I) or {}), **m})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--send", action="store_true")
    ap.add_argument("--service", default=SERVICE); ap.add_argument("--set", action="append", default=[], metavar="WHO.FIELD=VALUE")
    ap.add_argument("--jobs", action="store_true", help="also the experiments: jobs, arms, ladders, investigations, history"); ap.add_argument("--only-jobs", action="store_true")
    ap.add_argument("--island", help="also this island's opponents, characters and gems (every island's once a week)"); ap.add_argument("--all-islands", action="store_true")
    a = ap.parse_args()
    if a.set and a.service == SERVICE:
        ap.error(f"--set changes values: use another --service than {SERVICE}")
    sent = int(time.time()); real = a.service == SERVICE and a.send
    every = a.all_islands or bool(a.island and real and week_passed(sent))   # islands that are off can be scored again too; only what changed goes
    rows, bad = collect(a.island, every, league=not a.only_jobs, jobs=a.jobs or a.only_jobs)
    marks = unit_marks(rows) if real else {}
    if real:
        from yomi.db import get_blob
        rows = unsent(rows, marks, {I: get_blob(MARKS % I) or {} for I in marks})
    lines = envelope(changed(rows, a.set), sent, a.service); data = "".join(json.dumps(r) + "\n" for r in lines)
    if not a.send:
        print(data, end="")
    else:
        with socket.create_connection(("127.0.0.1", PORT), timeout=10) as s:
            s.sendall(data.encode())
        keep_marks(marks)
        if every and real and not any(x.startswith("island") for x in bad):
            from yomi.db import put_blob
            put_blob(BLOB, dict(sent=sent))
    print(f"sent={sent} {a.service}: {len(lines)} lines, {len(data) / 1024:.0f} KB" + (" sent to the Agent" if a.send else ""), file=sys.stderr)
    if bad:
        raise SystemExit("not sent: " + "; ".join(bad))


if __name__ == "__main__":
    main()
