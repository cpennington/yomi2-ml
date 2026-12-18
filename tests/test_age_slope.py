"""planner.age_slope: the exploiter's win-rate change per round at the same chunk age, with the reset cycle's rise taken out."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_recovers_slope_through_cycles():
    from yomi import planner as P
    level = {1: 0.2, 2: 0.4, 3: 0.55, 4: 0.65}   # the reset cycle's rise (chunk number -> level)
    obs, r = {}, 0
    for cyc in range(5):   # cycles of 3 or 4 chunks, the main getting harder by 0.02 a round
        for k in range(1, 3 + cyc % 2 + 1):
            r += 1; obs[r] = (k, level[k] - 0.02 * r)
    b, hw = P.age_slope(obs, r)
    assert abs(b + 0.02) < 1e-6 and hw < 0.02, (b, hw)
    # the raw slope would be dominated by the sawtooth; a flat main has slope ~0
    flat = {x: (k, level[k]) for x, (k, _) in obs.items()}
    assert abs(P.age_slope(flat, r)[0]) < 1e-6


def test_needs_data():
    from yomi import planner as P
    assert P.age_slope({1: (1, .3), 2: (2, .4)}, 2) is None
    assert P.age_slope({x: (x, .3) for x in range(1, 9)}, 8) is None   # no chunk number seen twice
