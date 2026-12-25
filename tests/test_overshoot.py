"""overshoot.py's pure parts."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import overshoot


def test_nash_mixes_mains_that_lose_to_different_exploiters():
    p, v = overshoot.nash(np.array([[0.7, 0.3, 0.5], [0.3, 0.7, 0.5], [0.35, 0.35, 0.35]]))
    assert abs(p[0] - 0.5) < 0.02 and p[2] < 0.02 and abs(v - 0.5) < 0.01
    p, v = overshoot.nash(np.array([[0.6, 0.6], [0.4, 0.5]]))
    assert p[0] > 0.97 and v > 0.59


def test_split_by_what_the_main_has_met():
    W = np.array([[0.5, 0.4, 0.5], [0.5, 0.6, 0.3]])   # rounds 2 and 4 against exploiters of rounds 1, 3 and 5
    just, before, later = overshoot.split(W, [2, 4], [1, 3, 5])[0]
    assert abs(just - 0.2) < 1e-9 and abs(before) < 1e-9 and abs(later + 0.2) < 1e-9
