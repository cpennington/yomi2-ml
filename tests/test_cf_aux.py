"""The counterfactual heads (python/cf_aux.py, 2026-12-20): the data file parses, and the loss trains a head to the measured option scores (relative to the mean option)."""
import os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import torch
import cf_aux
from nets import Net


def write(path, n=200):
    # feature 0 or 1 decides which of two options is better (score +-5); a third column is noise
    with open(path, "w") as f:
        for i in range(n):
            k = i % 2
            f.write(f"{i // 4}\t12\t{3 + k}\t3:{5 * (1 - 2 * k)} 4:{-5 * (1 - 2 * k)}\t{k}:1.0 2:0.3\n")
        f.write("0\t5\t1\t3:1 4:2\t0:1.0\n")   # another phase: ignored


def test_heads_learn_the_option_scores():
    d = tempfile.mkdtemp(); p = os.path.join(d, "cf.tsv"); write(p)
    torch.manual_seed(0)
    net = Net(8, 6, hidden=32, layers=2)
    cf_aux.make_heads(net, ["main"])
    aux = cf_aux.CFAux([p], ["main"], 1.0, 8, 6, torch.device("cpu"), batch=64)
    assert aux.head_of["main"].sum() == 200
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        l = aux.loss(net); opt.zero_grad(); l.backward(); opt.step()
    r = aux.report(net)["main"]
    assert r["r2"] > 0.8 and r["head_best"] > 0.95, r


def test_job_comment_skips_bookkeeping_lines():
    import dashboard
    d = tempfile.mkdtemp(); p = os.path.join(d, "j.sh")
    open(p, "w").write("# owner-session: session_x\n# expect: 1.3\n# What it tests: a head start.\n# Second line.\ncd /d/x\n")
    c = dashboard.read_job(p)["comment"]
    assert c.startswith("What it tests") and "session_x" not in c and "1.3" not in c, c


def test_job_import_drops_rows_of_vanished_scripts():
    import sqlite3
    sys.path.insert(0, ROOT)
    from yomi import db as ydb, db_import
    d = tempfile.mkdtemp(); q = os.path.join(d, "data", "full", "queue"); os.makedirs(q)
    open(os.path.join(q, "0001-a.sh"), "w").write("# owner-session: s\n# What a tests.\ncd x\n")
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY, state TEXT, file TEXT, description TEXT, expect TEXT, owner TEXT, result TEXT, mtime REAL, meta TEXT)")
    c.execute("INSERT INTO jobs(id, state, file) VALUES('0360-gone', 'pending', 'data/full/queue/0360-gone.sh')")
    c.execute("INSERT INTO jobs(id, state, file, result) VALUES('0361-kept', 'done', 'data/full/queue/done/0361-kept.sh', 'r')")
    old = (ydb.ROOT, ydb.F); ydb.ROOT, ydb.F = d, os.path.join(d, "data", "full")
    try:
        db_import.import_jobs(c)
    finally:
        ydb.ROOT, ydb.F = old
    ids = {r[0] for r in c.execute("SELECT id FROM jobs")}
    assert ids == {"0001-a", "0361-kept"}, ids
    assert c.execute("SELECT description FROM jobs WHERE id='0001-a'").fetchone()[0] == "What a tests."


def test_distillation_moves_the_policy_to_the_best_option():
    d = tempfile.mkdtemp(); p = os.path.join(d, "cf.tsv"); write(p)
    torch.manual_seed(0)
    net = Net(8, 6, hidden=32, layers=2)
    cf_aux.make_heads(net, ["main"])
    aux = cf_aux.CFAux([p], ["main"], 0.1, 8, 6, torch.device("cpu"), batch=64, distill=1.0, tau=3.0)
    assert aux.policy_report(net)["main"]["policy_best"] < 0.8
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        l = aux.loss(net); opt.zero_grad(); l.backward(); opt.step()
    r = aux.policy_report(net)["main"]
    assert r["policy_best"] > 0.95, r
