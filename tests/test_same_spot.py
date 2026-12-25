"""python/same_spot.py: two nets at the same positions."""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_forced_character_is_an_option_the_hub_accepts():
    from same_spot import force
    assert force(1, 12) == "--c1 12" and re.match(r"^(--[cg][01] \d{1,3})( --[cg][01] \d{1,3}){0,3}$", force(0, 3))   # SelfPlayHub.ForceArgs drops anything else without a word


def test_groups_come_by_moved_odds_and_small_ones_are_left_out():
    from same_spot import by_group
    d = np.tile([1.0, 0.0], (7, 1)); x = d.copy(); x[:3] = [0.9, 0.1]; x[3:6] = [0.5, 0.5]; g = np.array([0, 0, 0, 1, 1, 1, 2])
    r = by_group(x, d, g, ["A", "B", "C"], least=3)
    assert [z[0] for z in r] == ["B", "A"] and abs(r[0][2] - 0.5) < 1e-9 and np.allclose(r[1][3], [-0.1, 0.1])
