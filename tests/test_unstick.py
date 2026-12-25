"""python/unstick.py: an arm repeats the stuck stage's settings, and win rates by exploiter."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from unstick import argv, by_opponent, mean_rate, missing, SAME, FLAGS


def test_only_rate_pull_and_seed_change():
    c = {k: f"v-{k}" for k in SAME} | {k: True for k in FLAGS} | dict(no_critic=False, out="d/U\\r01-main", eval_games=512, group_own=["d/T"], field=["aggro"], pool=["p\\a.pt", "d/U/r01-main/best.pt"])
    a = argv(c, "x", 1e-4, 0.03, 2, 50)
    assert a[:4] == ["--init", "d/U/r01-main/best.pt", "--magnet", "d/U/r01-main/best.pt"]
    assert a[a.index("--lr") + 1] == "0.0001" and a[a.index("--alpha") + 1] == "0.03"
    assert a[a.index("--group-mix") + 1] == "v-group_mix" and "--no-critic" not in a and "--hub" in a and not any(x.startswith("--stop") for x in a)
    assert a[a.index("--group-own") + 1:a.index("--field")] == ["d/U", "d/T"]
    assert a[a.index("--pool") + 1:] == ["d/U/r01-main/best.pt", "p/a.pt", "--out", "data/full/exp/x"]
    b = argv(c, "x2", 1e-4, 0.0, 2, 50, start="data/full/exp/x/ema.pt")   # the arm's next turn
    assert b[:4] == ["--init", "data/full/exp/x/ema.pt", "--magnet", "data/full/exp/x/ema.pt"]
    assert b[b.index("--pool") + 1:] == ["data/full/exp/x/ema.pt", "d/U/r01-main/best.pt", "p/a.pt", "--out", "data/full/exp/x2"]


def test_rates_count_each_exploiter_once():
    d = by_opponent([{"league": {"r1-exploiter/s": [100, 40, 0.4], "main": [10, 5, 0.5]}}, {"league": {"r1-exploiter/s": [100, 60, 0.5], "r2-exploiter/s": [10, 3, 0.3]}}, {}])
    assert d == {"r1-exploiter/s": [200, 100], "r2-exploiter/s": [10, 3]}
    assert abs(mean_rate(d, list(d)) - 0.4) < 1e-9 and mean_rate(d, ["r3"]) is None


def test_missing_reads_named_nets(tmp_path=None):
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "a.pt"); open(p, "w").close()
    assert missing(["--field", "aggro", f"sp1={p}", p, "sp2=no/such.pt"]) == ["sp2=no/such.pt"]
