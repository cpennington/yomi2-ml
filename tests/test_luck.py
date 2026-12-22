"""python/luck.py: the deal's share of a game's variance is recovered from repeated deals."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import luck


def _play(p, reps=16, seed=0):
    return (np.random.default_rng(seed).random(p.shape + (reps,)) < p[..., None]).astype(float)


def test_no_deal_effect():
    s = luck.summary(_play(np.full((2, 4000), 0.6)))
    assert abs(s["rate"] - 0.6) < 0.01 and s["deal_sd"] < 0.03


def test_the_deal_favours_a_side():
    d = np.random.default_rng(1).normal(0, 0.2, 4000)
    s = luck.summary(_play(np.clip(np.stack([0.5 + d, 0.5 - d]), 0, 1)))
    assert abs(s["deal_sd"] - 0.2) < 0.015 and s["seat_pull"] < -0.9
