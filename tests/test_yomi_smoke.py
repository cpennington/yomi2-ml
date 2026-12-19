"""Smoke test for the yomi package: python -m pytest tests/test_yomi_smoke.py  (or: python tests/test_yomi_smoke.py)
Runs against the real data/full/yomi.db (read-only): the commands work, and the planner and the pools give the same answers from the database as from the files."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def run(*args):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    return subprocess.run([sys.executable, "-m", "yomi", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


def test_commands_run():
    assert run("help").returncode == 0
    assert "stages" in run("db", "status").stdout


def test_plan_comes_from_the_database():
    """The metrics files are gone (2026-12-13), so the plan can only come from the database: every island is scored and the order is a permutation."""
    r = run("plan", "--islands", "F", "E", "G", "H", "L")
    assert r.returncode == 0 and sorted(r.stdout.split()) == sorted("FEGHL"), r.stdout + r.stderr


def test_pools_come_from_the_database():
    """registry pools answer from the nets and stages tables (2026-12-18: the file version and its mirror are gone): every net in every island's pool is a present row
    of the nets table, and the pools are not empty for rounds the islands have played."""
    import registry
    from yomi import db
    db.catalog()
    c = db.connect()
    present = {r[0] for r in c.execute("SELECT path FROM nets WHERE state='present'")}
    n = 0
    for isl in registry.ISLANDS:
        for r in (1, 5, 12, 30):
            pool = registry.pool_for(isl, r)
            bad = [p for p in pool if p not in present and not p.startswith("data/full/xexp/")]
            assert not bad, (isl, r, bad[:3])
            n += len(pool)
    assert n > 500 and len(registry.pool_for("D", 30)) > 20


def test_next_round_ignores_missing_last_pt():
    """The round counter answers from the database, so deleting old last.pt files cannot move an island back."""
    from yomi import db
    d = db.connect()
    n = int(run("db", "next-round", "data/full/fresh", "1", "reader").stdout.split()[-1])
    assert n > 1 and d.execute("SELECT 1 FROM stages WHERE dir='fresh/r01-reader-main' AND status='done'").fetchone()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
