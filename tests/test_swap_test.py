"""python/swap_test.py: which rows each arm hands to the exploiter."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_arms_cover_every_decision_once():
    from swap_test import arms, PHASE0
    ph = ["31", "12", "25", "26", "32", "C0", "b0"]; A = arms(ph); cols = {p: PHASE0 + i for i, p in enumerate(sorted(ph))}
    def takes(arm, p):
        any_, not_, _ = A[arm]
        return not any_ or ((cols[p] in any_) != not_)
    for p in ph:
        assert sum(takes(k, p) for k in ("card", "between", "combo", "other")) == 1, p
        for k in ("card", "between", "combo", "other"):
            assert takes(k, p) != takes("all but " + k, p)
    assert takes("card", "25") and takes("between", "12") and takes("combo", "32") and takes("other", "C0")


def test_every_turn_is_in_one_stretch():
    from swap_test import arms
    A = arms(["12", "25", "26", "31", "32"])
    for t in range(1, 40):
        assert sum(all(lo <= t / 30 <= hi for _, lo, hi in A[k][2]) for k in ("turns 1-3", "turns 4-6", "turns 7+")) == 1, t


def test_gain_is_paired():
    from swap_test import gain
    g, se = gain([1, 1, 0, 1], [1, 0, 0, 1])
    assert abs(g - 0.25) < 1e-9 and abs(se - 0.25) < 1e-9
