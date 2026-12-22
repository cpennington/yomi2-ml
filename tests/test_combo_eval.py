"""python/combo_eval.py: the paired gain of one arm over another."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_gain_is_paired():
    from combo_eval import gain
    g, se = gain([1, 1, 0, 1], [1, 0, 0, 1])
    assert abs(g - 0.25) < 1e-9 and 0.21 < se < 0.22
    assert gain([1, 0], [1, 0]) == (0.0, 0.0)
