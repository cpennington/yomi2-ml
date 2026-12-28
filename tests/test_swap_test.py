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


def test_split_and_spread():
    import numpy as np
    from swap_test import split, spread
    rows = [dict(c=0, o=1, base=0.0, x=1.0), dict(c=0, o=1, base=1.0, x=1.0), dict(c=1, o=0, base=1.0, x=0.0), dict(c=1, o=0, base=0.0, x=0.0)]
    s = split(rows, lambda r: r["c"])
    assert s[0][0] == 2 and abs(s[0][2] - 0.5) < 1e-9 and abs(s[1][2] + 0.5) < 1e-9
    rng = np.random.default_rng(1); se = 0.03
    even = [(0.2 + e, se) for e in rng.normal(0, se, 484)]; uneven = [(0.2 + e, se) for e in rng.normal(0, np.hypot(se, 0.1), 484)]
    assert spread(even)[0] < 0.015 and abs(spread(uneven)[0] - 0.1) < 0.015


def test_a_split_covers_every_card_decision_once():
    from swap_test import situation_arms, SPLITS
    A = situation_arms(["12", "25", "26", "31", "32"])
    for k, (col, scale, _) in SPLITS.items():
        for v in ([0, 1] if scale == 1 else range(0, 13) if scale == 10 else range(1, 40) if k == "turn" else range(-40, 101)):
            assert sum(all(lo <= v / scale <= hi for _, lo, hi in x[2]) for n, x in A.items() if n.startswith("card, " + k)) == 1, (k, v)
    assert "card, own knocked down 1" in A and "card, its life at most 33" in A and "card, turn from 11" in A


def test_river_is_in_one_stance_at_a_time():
    from swap_test import stance_arms, EFFECTS, FINESSE, HYPER, PHASE0, TURN
    def fnv(s):
        h = 2166136261
        for c in s:
            h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
        return h % 128
    assert (fnv("FS"), fnv("HS")) == (FINESSE, HYPER) and EFFECTS == TURN + 12 + 6   # FullEncoder.Hash; the global block is 12 columns and 6 gems
    for me, side, hand in ((True, EFFECTS, 62), (False, EFFECTS + 128, 72)):
        A = stance_arms(["12", "25", "26", "31", "32"], me)
        for on in ((0, 0), (1, 0), (0, 1)):
            for n in range(0, 14):
                x = {side + FINESSE: on[0], side + HYPER: on[1], hand: n / 10}
                hit = [k for k, v in A.items() if all(lo <= x[c] <= hi for c, lo, hi in v[2])]
                assert len([k for k in hit if ", its hand" not in k]) == 1 and len(hit) == 2, (on, n, hit)
