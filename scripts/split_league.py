"""Split island L's history into the islands J, K, M (2026-12-15, Cale): each main's rounds 1..23 (league/rNN-mK-main and -exploiter) move to
data/full/lmK/rNN-reader-main and -reader-exploiter, mK-exploiter.state becomes lmK/reader-exploiter.state, and the run database follows: the stage, net, panel,
opponent-key and round-summary rows of those mains become J's, K's and M's. L keeps its league exploiters.

  python scripts/split_league.py [--dry-run] [--db PATH] [--no-files]      (run with nothing training: a queue job does)
  python scripts/split_league.py --undo                                    (moves the folders back from the move log; the database comes from the backup copy)

Idempotent: a folder that is already moved is skipped; the database rewrite only touches rows that still say league/rNN-mK-. Writes data/full/split-league.log (every move)."""
import argparse, json, os, re, shutil, sqlite3, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "data", "full")
LOG = os.path.join(F, "split-league.log")
LAST = 23
LET = {"1": "J", "2": "K", "3": "M"}
PAT = re.compile(r"league([/\\])r(\d\d)-m([123])-(main|exploiter)")


def mv(s):
    """The new spelling of every L-main path or opponent key in a string."""
    return PAT.sub(lambda m: f"lm{m.group(3)}{m.group(1)}r{m.group(2)}-reader-{m.group(4)}", s) if isinstance(s, str) else s


def move_folders(dry):
    done = []
    for k in "123":
        os.makedirs(os.path.join(F, f"lm{k}"), exist_ok=True)
        for r in range(1, LAST + 1):
            for role in ("main", "exploiter"):
                src, dst = os.path.join(F, "league", f"r{r:02d}-m{k}-{role}"), os.path.join(F, f"lm{k}", f"r{r:02d}-reader-{role}")
                if os.path.isdir(src) and not os.path.exists(dst):
                    done.append((src, dst))
                    if not dry:
                        os.rename(src, dst)
        st, dst = os.path.join(F, "league", f"m{k}-exploiter.state"), os.path.join(F, f"lm{k}", "reader-exploiter.state")
        if os.path.exists(st) and not os.path.exists(dst):
            body = open(st).read()
            done.append((st, dst))
            if not dry:
                open(dst, "w").write(mv(body))   # its "cont" path (the unfinished chunk) points into the moved folder
                os.remove(st)
    if not dry:
        with open(LOG, "a") as f:
            for s, d in done:
                f.write(json.dumps({"t": time.time(), "from": s, "to": d}) + "\n")
    return done


def seed_lr(dry):
    """The learning-rate counter of J, K, M continues from the main's own iterations (L's file counts all three mains together): stage rNN of main K starts
    at its own iteration (NN-1)*500 (what lr_stage in league_two_pop.py reads)."""
    src = json.load(open(os.path.join(F, "lr-schedule-l.json")))["stages"]
    for k, l in LET.items():
        dst = os.path.join(F, f"lr-schedule-{l.lower()}.json")
        if os.path.exists(dst):
            continue
        stages, own = {}, 0
        for key in sorted(src):
            m = re.search(rf"r(\d\d)-m{k}-main$", key)
            if m and src[key][1] is not None:
                stages[os.path.join(F, f"lm{k}", f"r{m.group(1)}-reader-main")] = [own, src[key][1]]
                own += src[key][1]
        print(f"  lr schedule {l}: {len(stages)} stages, next starts at iteration {own}")
        if not dry:
            json.dump({"stages": stages}, open(dst, "w"), indent=1)


def rewrite_db(path, dry):
    db = sqlite3.connect(path, timeout=120)
    db.create_function("mv", 1, mv)
    n = {}
    def run(sql, args=()):
        c = db.execute(sql, args); n[sql[:50]] = c.rowcount
    like = "%league%r__-m_-%"
    db.execute("BEGIN IMMEDIATE")
    # the main stages and exploiter stages
    db.create_function("mv2", 1, lambda s: re.sub(r"^(r\d\d)-m[123]-(main|exploiter)$", r"\1-reader-\2", s) if isinstance(s, str) else s)
    run("UPDATE stages SET island=CASE pop WHEN 'm1' THEN 'J' WHEN 'm2' THEN 'K' ELSE 'M' END, dir=mv(dir), name=mv2(name), config=mv(config), pop='reader' "
        "WHERE island='L' AND pop IN ('m1','m2','m3') AND dir LIKE 'league/r__-m_-%' AND round<=?", (LAST,))
    run("UPDATE nets SET island=CASE pop WHEN 'm1' THEN 'J' WHEN 'm2' THEN 'K' ELSE 'M' END, path=mv(path), pop='reader' "
        "WHERE island='L' AND pop IN ('m1','m2','m3') AND path LIKE ?", (like,))
    run("UPDATE stages SET config=mv(config) WHERE config LIKE ?", (like,))   # any stage that mentions an L main in its command line (kept as written, spelled new)
    # exploit results and round summaries
    run("UPDATE exploit_results SET island=CASE pop WHEN 'm1' THEN 'J' WHEN 'm2' THEN 'K' ELSE 'M' END, pop='reader' WHERE island='L' AND pop IN ('m1','m2','m3') AND round<=?", (LAST,))
    for k, l in LET.items():
        run(f"INSERT OR IGNORE INTO round_stats(island,round,t,key,value,text) SELECT '{l}', round, t, 'reader_'||substr(key, 4), value, text "
            f"FROM round_stats WHERE island='L' AND key LIKE 'm{k}\\_%' ESCAPE '\\' AND round<=?", (LAST,))
    # the held-out panel: name, tag, path, raw
    for k, l in LET.items():
        rows = db.execute("SELECT id, name, tag, path, raw FROM panel WHERE name LIKE ?", (f"L-r%m{k}",)).fetchall()
        for i, name, tag, p, raw in rows:
            m = re.match(r"L-r(\d+)m" + k + "$", name)
            if not m:
                continue
            rnd = int(m.group(1))
            new_name, new_tag = f"{l}-r{rnd}r", re.sub(r"^L-", f"{l}-", tag or "")
            try:
                o = json.loads(raw); o["name"], o["tag"], o["path"] = new_name, new_tag, mv(o.get("path")); raw = json.dumps(o)
            except (TypeError, ValueError):
                pass
            db.execute("UPDATE panel SET name=?, tag=?, path=?, raw=? WHERE id=?", (new_name, new_tag, mv(p), raw, i))
        n[f"panel {l}"] = len(rows)
    # every path and opponent key that names a moved folder, in the remaining tables
    for t, c in (("league_play", "opp"), ("league_wr", "opp"), ("iter_league", "league"), ("import_state", "path"), ("guests", "path"),
                 ("thinned", "path"), ("thinned", "twin"), ("nets", "path"), ("panel", "path")):
        run(f"UPDATE {t} SET {c}=mv({c}) WHERE {c} LIKE ?", (like,))
    run("UPDATE thinned SET island=CASE WHEN path LIKE '%/lm1/%' THEN 'J' WHEN path LIKE '%/lm2/%' THEN 'K' WHEN path LIKE '%/lm3/%' THEN 'M' ELSE island END WHERE island='L'")
    if dry:
        db.rollback()
    else:
        db.commit()
    db.close()
    return n


def undo():
    moves = [json.loads(l) for l in open(LOG)] if os.path.exists(LOG) else []
    for m in reversed(moves):
        if os.path.exists(m["to"]) and not os.path.exists(m["from"]):
            if not m["from"].endswith(".state"):   # the state files were rewritten (their cont paths); take those from the backup
                os.rename(m["to"], m["from"])
    print(f"moved {len(moves)} entries back; restore the database from the backup copy (data/scratch/yomi.db.before-split)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-files", action="store_true"); ap.add_argument("--undo", action="store_true")
    ap.add_argument("--db", default=os.path.join(F, "yomi.db"))
    a = ap.parse_args()
    if a.undo:
        undo(); sys.exit()
    moves = [] if a.no_files else move_folders(a.dry_run)
    if not a.no_files:
        seed_lr(a.dry_run)
    print(f"{'would move' if a.dry_run else 'moved'} {len(moves)} folders/files")
    for k, v in rewrite_db(a.db, a.dry_run).items():
        print(f"  {k}: {v}")
