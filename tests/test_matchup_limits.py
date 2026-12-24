"""python/matchup_limits.py: the limits an exploiter sets on a matchup's value."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import matchup_limits as M

near = lambda x, y: all(abs(a - b) < 1e-9 for a, b in zip(x, y))


def test_limits_come_from_the_strongest_exploiter_and_mirror():
    weak = {"A vs B": [100, 0.6, 0.0, 0.05], "B vs A": [100, 0.4, 0.1, 0.05], "A vs A": [100, 0.5, 0.1, 0.05]}
    strong = {"A vs B": [100, 0.6, 0.1, 0.05], "B vs A": [100, 0.4, 0.05, 0.05], "A vs A": [100, 0.5, 0.2, 0.05]}
    lim = M.net_limits([weak, strong])
    assert near(lim["A", "B"], (0.6, 0.5, 0.7)) and near(lim["B", "A"], (0.4, 0.3, 0.5)) and near(lim["A", "A"], (0.5, 0.3, 0.7))


def test_several_nets_take_the_tightest_limit():
    c = M.combine({"x": {("A", "B"): (0.6, 0.4, 0.8)}, "y": {("A", "B"): (0.5, 0.3, 0.6)}})
    assert near(c["A", "B"], (0.55, 0.4, 0.6))
