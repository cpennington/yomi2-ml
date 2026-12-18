"""Command line: python -m yomi <command> ..."""
import sys

USAGE = __doc__ or ""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        import yomi
        print(yomi.__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "db":
        from yomi import db
        return db.main(["db"] + rest) or 0
    if cmd in ("plan", "status"):
        from yomi import planner
        sys.argv = ["yomi " + cmd] + ([] if cmd == "status" else ["plan"]) + rest   # the planner reads its own arguments
        return planner.main() or 0
    if cmd == "retire":
        from yomi import retire
        return retire.main(rest)
    if cmd == "job-result":   # python -m yomi job-result <job id>  < summary text on stdin
        from yomi import db
        db.set_job_result(rest[0], sys.stdin.read())
        return 0
    if cmd == "job-log":   # python -m yomi job-log <job id> [last N lines]
        from yomi import db
        for line in db.get_job_log(rest[0])[-(int(rest[1]) if len(rest) > 1 else 200):]:
            print(line)
        return 0
    if cmd == "sync":   # the dashboard's file data (logs, batches, ladders, queue) into the database
        from yomi import legacy
        print(f"{legacy.sync()} rows written")
        return 0
    if cmd == "thin":   # near-duplicate nets leave the pools: python -m yomi thin status|refresh|on|off|confirm|check
        from yomi import thin
        return thin.main(rest)
    if cmd == "charopps":   # opponents by skill with the dealt character and gem: python -m yomi charopps status|on <island|all> [beta]|off <island|all>
        import charskill
        return charskill.main(rest)
    if cmd == "archive":   # python -m yomi archive [show] | <letters...> | restore <letters...>: islands hidden from the dashboard (data and nets stay)
        import time
        from yomi import db
        c = db.connect()
        if rest[:1] == ["restore"]:
            with c:
                c.executemany("DELETE FROM archived WHERE island=?", [(x.upper(),) for x in rest[1:]])
        elif rest and rest[0] != "show":
            with c:
                c.executemany("INSERT OR REPLACE INTO archived(island, t) VALUES(?,?)", [(x.upper(), time.time()) for x in rest])
        print("archived:", " ".join(r[0] for r in c.execute("SELECT island FROM archived ORDER BY island")) or "none")
        return 0
    if cmd == "supervise":
        from yomi import supervisor
        return supervisor.main(rest) or 0
    if cmd == "pools":
        from yomi import pools
        if rest[:1] == ["parity"]:
            from yomi import db
            db.do_import(quiet=True)
            return 1 if pools.parity() else 0
    print(f"yomi: unknown command {' '.join(argv)!r}; try: python -m yomi help", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
