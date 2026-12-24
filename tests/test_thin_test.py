"""python/thin_test.py: which moves an arm takes away, and the gain by cell."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_moves_of_a_kind():
    from card_habits import KINDS
    from thin_test import moves, SLOW, VERY_SLOW
    t = np.full((2, 2, 4), KINDS.index("dodge")); t[1, 0, [0, 3]] = KINDS.index(SLOW); t[1, 1, 2] = KINDS.index(VERY_SLOW)
    assert moves(t, [SLOW]) == [[], [], [0, 3], []]
    assert moves(t, [SLOW, VERY_SLOW]) == [[], [], [0, 3], [2]]


def test_arms_are_known_kinds():
    from card_habits import KINDS
    from thin_test import arms
    assert all(k in KINDS for v in arms().values() for k in v) and len(arms()) == 11


def test_gain_by_cell():
    from thin_test import by
    g = by([1, 1, 0, 0], [0, 1, 0, 0], [3, 3, 5, 5])
    assert g[3][0] == 0.5 and g[5][0] == 0
