"""python/dd_live.py: the trainer's live lines, and that a dead Agent costs it nothing."""
import json, os, socket, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import dd_live as L


def test_a_line_leaves_out_empty_fields():
    r = L.line("exabT/r03-reader-main", "T", 3, "main", dict(step=5, t=100.7, seconds=2.5, kl=float("nan"), entropy=0.1234567, vs_hard=None, config="x"))
    assert r["entropy"] == 0.12346 and r["island"] == "T" and r["round"] == 3 and r["sent"] == 100 and not {"kl", "vs_hard", "config"} & set(r)


def test_the_clock_reads_like_a_clock():
    at = lambda h, m: L.clock(time.mktime((2026, 12, 2, h, m, 0, 0, 0, -1)))
    assert [at(0, 5), at(12, 0), at(20, 23)] == ["Dec 2, 12:05 AM", "Dec 2, 12:00 PM", "Dec 2, 8:23 PM"]


def test_lines_arrive_in_order():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1); s.settimeout(5)
    x = L.Live(port=s.getsockname()[1])
    for i in range(50): x.add({"i": i})
    c, _ = s.accept(); c.settimeout(5); got = b""
    while got.count(b"\n") < 50: got += c.recv(65536)
    assert [json.loads(l)["i"] for l in got.splitlines()] == list(range(50))
    c.close(); s.close()


def test_a_dead_agent_never_blocks():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    x = L.Live(port=port, size=10); t = time.time()
    for i in range(5000): x.add({"i": i})
    assert time.time() - t < 1.0


def test_a_row_outside_a_stage_or_a_broken_writer_is_ignored():
    L.iteration(None, {"step": 1}); L.iteration(object(), {"config": 1}); assert L._live is None


def test_only_the_loop_islands_are_marked():
    import dd_live
    mark = lambda I: dd_live.line("x/r01-reader-main", I, 1, "main", {"step": 10, "t": 1.0}).get("loop")
    assert mark("U") == 1 and mark("T") is None and mark(None) is None
