"""python/mismatch_sweep.py: what the pairs share."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_a_character_weak_everywhere_comes_first():
    from mismatch_sweep import shared
    C = "ABCDEFGH"
    g = {p: {c: base + (0.1 if c == "B" else 0.05 if c == odd else 0.0) for c in C} for p, base, odd in (("x", 0.3, "D"), ("y", 0.0, "E"), ("z", 0.2, "F"))}
    s = shared(g)
    assert s[0][0] == "B" and s[0][2] == 3 and abs(sum(x[1] for x in s)) < 1e-9   # above the pair's own average, whatever the pair's size


def test_habits_count_pairs_that_agree():
    from mismatch_sweep import habits
    k = ["throw", "dodge"]; H = {"x": (k, {"A": dict(change=[0.1, -0.06]), "all": dict(change=[1, 1])}), "y": (k, {"A": dict(change=[0.2, 0.07])})}
    h = habits(H)
    assert h[0][:2] == ("A", "throw") and h[0][3] == 2 and abs(h[0][2] - 0.15) < 1e-9 and h[1][3] == 1 and len(h) == 2
