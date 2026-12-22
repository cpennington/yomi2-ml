"""python/yomi/investigations.py: nothing open can be forgotten."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from yomi import investigations as V

W = dict(queued={"0410-a"}, finished={"0409-b"}, rounds={"S": 7}, closed={"ledger"})


def entry(**k):
    return dict(dict(id="x", prio=2, state="open", wait=None, until=None, touched=0.0), **k)


def test_every_state_becomes_due():
    d = V.DAY
    assert V.due(entry(), W, 2 * d) is None and "3 days" in V.due(entry(), W, 3 * d)
    assert V.due(entry(prio=1), W, 1 * d) and V.due(entry(prio=3), W, 6 * d) is None
    assert V.due(entry(state="parked", until=5 * d), W, 4 * d) is None and V.due(entry(state="parked", until=5 * d), W, 5 * d)
    wait = lambda w, t=0: V.due(entry(state="waiting", wait=w), W, t)
    assert wait("job:0410-a", 99 * d) is None and "finished" in wait("job:0409-b") and "not in the queue" in wait("job:0999-gone")
    assert wait("round:S:8") is None and wait("round:S:7") and wait("id:ledger") and wait("id:other") is None
    assert wait("user", 1) is None and wait("user", 4 * d)


def test_add_note_done_and_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "world", lambda c: W)
    c = V.connect(str(tmp_path / "t.db"))
    V.main(["add", "combo", "Combo planner", "--next", "write it up", "--wait", "job:0409-b"], c)
    V.main(["add", "later", "An idea", "--next", "read the file"], c)
    assert [e["id"] for e in V.overview(c)] == ["combo", "later"] and [e["id"] for e in V.for_job(c, "0409-b")] == ["combo"]
    m = V.digest(c); assert "1 of 2" in m and "combo" in m and V.digest(c) is None      # at most one per DIGEST_HOURS
    V.main(["note", "combo", "read the result", "--next", "try a new leaf", "--open"], c)
    e = V.overview(c)[0]; assert e["due"] is None and V.rows(c)[0]["state"] == "open"
    V.main(["done", "combo", "no gain"], c)
    assert [e["id"] for e in V.rows(c)] == ["later"] and len(V.rows(c, True)) == 2
    for bad in (["add", "z", "t"], ["add", "z", "t", "--next", "n", "--wait", "soon"], ["note", "nope", "t"]):
        try:
            sys.stderr = open(os.devnull, "w"); V.main(bad, c); assert False, bad
        except SystemExit:
            pass
        finally:
            sys.stderr.close(); sys.stderr = sys.__stderr__
    c.close()
