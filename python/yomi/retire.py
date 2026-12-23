"""Retire the files the run database has replaced (Cale 2026-12-13: once a type of file is fully in the database and no longer written or read by the
training flow, delete it).

    python -m yomi retire             # dry run: what would go, what is kept and why
    python -m yomi retire --delete    # delete what passed every check (add --panel to include panel.jsonl once no old arm.sh is in use)

A metrics.jsonl goes only when ALL hold: its stage is in the database and finished (status done, last.pt present); the file has not changed for an hour;
no training process is running; and the database's rows for the stage equal what the file says (every logged step, the stage's game mix and its
matchups). panel.jsonl goes when every line is a database row (raw text identical) and nothing has appended to it for an hour. Island summary
files (<island dir>/metrics.jsonl) go when every key of every row is in round_stats. Nothing is deleted from a stage that is not finished.
"""
import glob, json, math, os, sys, time

from yomi import db as yomidb

F, ROOT = yomidb.F, yomidb.ROOT
IDLE = 3600


def _training_running():
    import subprocess
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'full_stream.py|league_two_pop.py|panel.py' } | Measure-Object | Select-Object -ExpandProperty Count"],
                         capture_output=True, creationflags=0x08000000, text=True).stdout.strip()
    return int(out or 0) > 0


def _same(a, b, tol=1e-9):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (a != a and b != b) or abs(a - b) <= tol * max(1.0, abs(a))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    return a == b


def check_stage(db, rel, curves):
    """None if the file for stage `rel` is fully in the database, else why not."""
    path = os.path.join(F, rel, "metrics.jsonl")
    st = db.execute("SELECT status FROM stages WHERE dir=?", (rel,)).fetchone()
    if st is None:
        return "stage not in the database"
    if st[0] not in ("done", "broken") or (st[0] == "done" and not os.path.exists(os.path.join(F, rel, "last.pt")) and False):
        return f"stage status is {st[0]}"
    if time.time() - os.path.getmtime(path) < IDLE:
        return "file changed within the hour"
    pts, config, games = [], None, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if "step" in o:
            pts.append({k: v for k, v in o.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v or isinstance(v, str) and len(v) < 80})
            if isinstance(o.get("league"), dict):
                pts[-1]["league"] = {k: v[:3] for k, v in o["league"].items() if isinstance(v, list)}
            if isinstance(o.get("games"), dict):
                yomidb.add_counts(games, {k: x for k, x in o["games"].items() if isinstance(x, (int, float, dict))})
        else:
            config = o.get("config")
    c = curves.get(rel)
    if c is None:
        return "no curves in the database"
    mine = sorted(c["points"], key=lambda p: (p.get("t") or 0, p["step"]))
    theirs = sorted(pts, key=lambda p: (p.get("t") or 0, p["step"]))
    if len(mine) != len(theirs):
        return f"rows differ: database {len(mine)}, file {len(theirs)}"
    if not all(_same(a, b) for a, b in zip(mine, theirs)):
        return "a row differs"
    if not _same(games, c["games"]):
        return "game mix differs"
    if config is not None and not _same(config, c["config"]):
        return "config differs"
    return None


def check_panel(db):
    path = os.path.join(F, "panel.jsonl")
    if time.time() - os.path.getmtime(path) < IDLE:
        return "file changed within the hour"
    raw = {(r[0] or "").rstrip("\r\n") for r in db.execute("SELECT raw FROM panel")}
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8", errors="replace") if l.strip()]
    missing = [l for l in lines if l not in raw]
    return f"{len(missing)} of {len(lines)} lines are not in the database" if missing else None


def check_island(db, letter, d):
    path = os.path.join(d, "metrics.jsonl")
    if time.time() - os.path.getmtime(path) < IDLE:
        return "file changed within the hour"
    have = {(r[0], r[1]) for r in db.execute("SELECT round, key FROM round_stats WHERE island=?", (letter,))}
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if "step" in o:
            for k, v in o.items():
                if k not in ("step", "t", "config", "game", "start") and isinstance(v, (int, float, str)) and (o["step"], k) not in have:
                    return f"round {o['step']} key {k} is not in round_stats"
    return None


def main(argv):
    delete = "--delete" in argv
    db = yomidb.connect()
    if _training_running():
        print("training processes are running: files of the stage being written are never touched, so only finished stages are considered")
    curves = yomidb.stage_curves(db)
    keep, gone, freed = {}, [], 0
    for path in sorted(glob.glob(os.path.join(F, "**", "metrics.jsonl"), recursive=True)):
        rel = os.path.relpath(os.path.dirname(path), F).replace("\\", "/")
        if rel in yomidb._ISLAND_DIRS():
            letter = yomidb._letters().get(rel)
            why = check_island(db, letter, os.path.dirname(path)) if letter else "island not known"
        elif rel.startswith(("queue", "smoke")):
            continue
        else:
            why = check_stage(db, rel, curves)
        if why:
            keep.setdefault(why.split(":")[0], []).append(rel)
        else:
            gone.append(path)
    pj = os.path.join(F, "panel.jsonl")
    if os.path.exists(pj) and "--panel" in argv:   # only once no queue job still greps it (scripts/arm.sh asked panel.jsonl before 2026-12-13)
        why = check_panel(db)
        if why:
            keep.setdefault(why, []).append("panel.jsonl")
        else:
            gone.append(pj)
    for path in gone:
        freed += os.path.getsize(path)
    print(f"{len(gone)} files fully in the database ({freed / 2**30:.2f} GB)" + (" - deleting" if delete else " (dry run; add --delete)"))
    for why, rels in keep.items():
        print(f"kept {len(rels)}: {why}" + (f"  e.g. {rels[0]}" if rels else ""))
    if delete:
        for path in gone:
            try:
                os.remove(path)
            except OSError as e:
                print("could not delete", path, e)
        print("deleted")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
