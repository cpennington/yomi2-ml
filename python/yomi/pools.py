"""Registry pools read from the SQLite mirror instead of the file system (2026-12-13, step 2 of the move to python/yomidb.py).

    import poolsdb; poolsdb.use_db()      # registry._exists / registry._glob now answer from the database (nets and stages tables)
    python -m yomi pools parity       # every island x round: registry.pool_for from files against from the database

The registry's pool logic is unchanged; only its two questions "does this net file exist" and "which stage folders match" go to the database,
so a pool no longer depends on counting files (last.pt) in the round folders.
"""
import fnmatch, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # python/ (registry.py)
import registry
from yomi import db as yomidb

_db = None
_orig = (registry._exists, registry._glob)


def use_db(refresh=False):
    global _db
    if refresh:
        yomidb.do_import()
    _db = yomidb.connect()
    nets = {r[0] for r in _db.execute("SELECT path FROM nets")}
    stages = [("data/full/" + r[0]) for r in _db.execute("SELECT dir FROM stages")]

    def _exists(p):
        p = p.replace("\\", "/")
        return p in nets if p.endswith(".pt") else os.path.exists(p)

    def _glob(pattern):
        pattern = pattern.replace("\\", "/")
        if not pattern.startswith("data/full/"):
            return _orig[1](pattern)
        if pattern.endswith(".pt"):   # a file pattern (shared exploiters' snapshot.pt): answered from the nets table, not the stage folders
            return sorted(n for n in nets if fnmatch.fnmatch(n, pattern))
        return sorted(s for s in stages if fnmatch.fnmatch(s, pattern))

    registry._exists, registry._glob = _exists, _glob


def use_files():
    registry._exists, registry._glob = _orig


def parity():
    bad = n = 0
    for isl in registry.ISLANDS:
        for r in range(1, 45):
            use_files(); a = registry.pool_for(isl, r)
            use_db(); b = registry.pool_for(isl, r)
            n += 1
            if a != b:
                bad += 1; print(f"  {isl} round {r}: files {len(a)} nets, db {len(b)}; only files: {sorted(set(a) - set(b))[:3]}; only db: {sorted(set(b) - set(a))[:3]}")
    use_files(); a = registry.arm_pool(); use_db(); b = registry.arm_pool(); n += 1; bad += a != b
    use_files()
    print(f"{n} pools compared, {bad} differ")
    return bad


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        yomidb.do_import()
        sys.exit(1 if parity() else 0)
