"""Investigations: every research question we mean to come back to, with its next step, what it waits for and when it is due (2026-12-22, Cale: "We need a better way for you to keep track
of investigation threads long term"). Kept in yomi.db; shown on the dashboard's Experiments tab.

  yomi inv [list|due|all]                                     open ones (due first) | only the due ones | closed ones too
  yomi inv show <id>                                          everything about one, with its notes
  yomi inv add <id> "title" --next "..." [--why ".."] [--source ".."] [--prio 1|2|3] [--wait W | --park DATE]
  yomi inv note <id> "what happened" [--next "..."] [--wait W | --park DATE | --open]      progress; resets its clock
  yomi inv done <id> "result" | yomi inv drop <id> "reason"   closing always says why
  W: job:<queue job id>, round:<island>:<round>, id:<another investigation>, user (an answer from Cale)

An entry can not be forgotten: it is open (needs work within IDLE days), waiting (due when the job, round or investigation it names is finished, or the job is gone from the queue), or
parked until a date. The supervisor sends the due list to the session that looks after the experiments, at most every DIGEST_HOURS (digest()), and a finished job's message names the
investigations that waited for it (for-job, scripts/job_done.sh)."""
import argparse
import datetime
import os
import re
import sqlite3
import sys
import time

DAY = 86400
IDLE = {1: 1, 2: 3, 3: 7}      # days an open entry may go without a note, by priority
USER_DAYS, DIGEST_HOURS = 3, 12
SCHEMA = """CREATE TABLE IF NOT EXISTS investigations(id TEXT PRIMARY KEY, title TEXT, why TEXT, source TEXT, prio INTEGER, state TEXT, next TEXT, wait TEXT, until REAL, created REAL, touched REAL, result TEXT);
CREATE TABLE IF NOT EXISTS investigation_notes(id TEXT, t REAL, body TEXT);"""
COLS = ("id", "title", "why", "source", "prio", "state", "next", "wait", "until", "created", "touched", "result")
WAIT = re.compile(r"^(user|job:[\w.-]+|round:[A-Z]:\d+|id:[\w.-]+)$")


def connect(path=None):
    if path is None:
        from yomi.db import DB as path
    c = sqlite3.connect(path, timeout=30); c.execute("PRAGMA busy_timeout=30000"); c.executescript(SCHEMA)
    return c


def rows(c, closed=False):
    q = f"SELECT {','.join(COLS)} FROM investigations" + ("" if closed else " WHERE state NOT IN ('done','dropped')")
    return [dict(zip(COLS, r)) for r in c.execute(q)]


def world(c):
    """What waiting entries wait for: queued job ids, finished job ids, each island's last panel round, closed investigations."""
    from yomi.db import ROOT
    q = os.path.join(ROOT, "data", "full", "queue")
    ids = lambda d: {f[:-3] for f in os.listdir(d) if f.endswith(".sh")} if os.path.isdir(d) else set()
    import registry
    letter = {os.path.basename(v["dir"]): k for k, v in registry.ISLANDS.items()}; rounds = {}
    for (p,) in c.execute("SELECT path FROM panel WHERE path IS NOT NULL"):
        m = re.search(r"([^/]+)/r(\d+)-[^/]*main/", p.replace("\\", "/"))
        if m and m[1] in letter:
            rounds[letter[m[1]]] = max(rounds.get(letter[m[1]], 0), int(m[2]))
    return dict(queued=ids(q), finished=ids(os.path.join(q, "done")), rounds=rounds, closed={r[0] for r in c.execute("SELECT id FROM investigations WHERE state IN ('done','dropped')")})


def due(e, w, now):
    """Why this entry needs attention now, or None. Pure."""
    if e["state"] == "open":
        d = (now - e["touched"]) / DAY
        return f"no progress for {d:.0f} days" if d >= IDLE.get(e["prio"], 3) else None
    if e["state"] == "parked":
        return "its park date has come" if now >= e["until"] else None
    if e["state"] != "waiting":
        return None
    kind, _, what = e["wait"].partition(":")
    if kind == "job":
        return f"job {what} has finished" if what in w["finished"] else None if what in w["queued"] else f"job {what} is not in the queue"
    if kind == "round":
        I, r = what.split(":")
        return f"island {I} has reached round {r}" if (w["rounds"].get(I) or 0) >= int(r) else None
    if kind == "id":
        return f"{what} is closed" if what in w["closed"] else None
    return "waiting for Cale's answer" if now - e["touched"] >= USER_DAYS * DAY else None


def overview(c, closed=False, now=None):
    """Entries with their due reason: the due first, then by priority and the longest without a note; closed last."""
    now = now or time.time(); w = world(c)
    es = [dict(e, due=due(e, w, now)) for e in rows(c, closed)]
    return sorted(es, key=lambda e: (e["state"] in ("done", "dropped"), e["due"] is None, e["prio"], e["touched"]))


def line(e):
    s = {"waiting": f"waiting for {e['wait']}", "parked": "parked until " + time.strftime("%Y-%m-%d", time.localtime(e["until"] or 0))}.get(e["state"], e["state"])
    tail = f"result: {e['result']}" if e["state"] in ("done", "dropped") else f"next: {e['next']}"
    return f"{'!' if e['due'] else ' '} P{e['prio']} {e['id']} [{e['due'] or s}] {e['title']}\n      {tail}"


def digest(c, now=None):
    """The due list as a message, or None when nothing is due or the last one was sent less than DIGEST_HOURS ago. Calling it counts as sending it."""
    now = now or time.time()
    es = overview(c, now=now); late = [e for e in es if e["due"]]
    last = c.execute("SELECT MAX(t) FROM investigation_notes WHERE id='_digest'").fetchone()[0] or 0
    if not late or now - last < DIGEST_HOURS * 3600:
        return None
    with c:
        c.execute("DELETE FROM investigation_notes WHERE id='_digest'"); c.execute("INSERT INTO investigation_notes VALUES('_digest',?,'')", (now,))
    return f"{len(late)} of {len(es)} open investigations are due (yomi inv due):\n" + "\n".join(line(e) for e in late[:12])


def for_job(c, job):
    return [e for e in rows(c) if e["wait"] == f"job:{job}"]


def save(c, a, new=False):
    now = time.time()
    if a.wait and not WAIT.match(a.wait):
        raise SystemExit(f"--wait {a.wait!r}: use job:<id>, round:<island>:<round>, id:<investigation> or user")
    until = datetime.datetime.strptime(a.park, "%Y-%m-%d").timestamp() if a.park else None
    if until and until <= now:
        raise SystemExit("--park needs a date in the future")
    state = "waiting" if a.wait else "parked" if until else "open"
    with c:
        if new:
            c.execute(f"INSERT INTO investigations({','.join(COLS)}) VALUES({','.join('?' * len(COLS))})", (a.id, a.text, a.why, a.source, a.prio or 2, state, a.next, a.wait, until, now, now, None))
            return
        if not c.execute("UPDATE investigations SET touched=? WHERE id=?", (now, a.id)).rowcount:
            raise SystemExit(f"no investigation {a.id!r}")
        c.execute("INSERT INTO investigation_notes VALUES(?,?,?)", (a.id, now, a.text))
        if a.next:
            c.execute("UPDATE investigations SET next=? WHERE id=?", (a.next, a.id))
        if a.prio:
            c.execute("UPDATE investigations SET prio=? WHERE id=?", (a.prio, a.id))
        if a.wait or until or a.open:
            c.execute("UPDATE investigations SET state=?, wait=?, until=? WHERE id=?", (state, a.wait, until, a.id))


def close(c, id_, state, text):
    now = time.time()
    with c:
        if not c.execute("UPDATE investigations SET state=?, result=?, wait=NULL, until=NULL, touched=? WHERE id=?", (state, text, now, id_)).rowcount:
            raise SystemExit(f"no investigation {id_!r}")
        c.execute("INSERT INTO investigation_notes VALUES(?,?,?)", (id_, now, f"{state}: {text}"))


def main(argv, c=None):
    c = c or connect(); cmd = argv[0] if argv else "list"
    if cmd in ("list", "due", "all"):
        es = [e for e in overview(c, cmd == "all") if cmd != "due" or e["due"]]
        print("\n".join(line(e) for e in es) or "nothing due" if cmd == "due" or es else "no investigations")
        return 0
    if cmd == "for-job":
        es = for_job(c, argv[1])
        for e in es:
            print(f"-- investigation {e['id']} waited for this job: {e['title']}\n   next: {e['next']}\n   then: yomi inv note|done {e['id']} ...")
        if not es:
            print("-- no investigation waits for this job (yomi inv list)")
        return 0
    if cmd == "show":
        e = next((e for e in overview(c, True) if e["id"] == argv[1]), None)
        if e is None:
            raise SystemExit(f"no investigation {argv[1]!r}")
        print(line(e)); print(f"      why: {e['why'] or '-'}\n      source: {e['source'] or '-'}")
        for t, b in c.execute("SELECT t, body FROM investigation_notes WHERE id=? ORDER BY t", (e["id"],)):
            print("   ", time.strftime("%Y-%m-%d %H:%M", time.localtime(t)), b)
        return 0
    if cmd not in ("add", "note", "done", "drop"):
        print(__doc__); return 2
    ap = argparse.ArgumentParser(prog=f"yomi inv {cmd}"); ap.add_argument("id"); ap.add_argument("text")
    if cmd in ("add", "note"):
        ap.add_argument("--next", required=cmd == "add"); ap.add_argument("--prio", type=int, choices=(1, 2, 3))
        g = ap.add_mutually_exclusive_group(); g.add_argument("--wait"); g.add_argument("--park"); g.add_argument("--open", action="store_true")
        if cmd == "add":
            ap.add_argument("--why"); ap.add_argument("--source")
    a = ap.parse_args(argv[1:])
    if cmd in ("add", "note"):
        save(c, a, new=cmd == "add")
    else:
        close(c, a.id, "done" if cmd == "done" else "dropped", a.text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
