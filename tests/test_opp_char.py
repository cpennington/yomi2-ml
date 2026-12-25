"""full_stream --opp-char and python/char_read.py: the exploiter of one character."""
import os, sys
from types import SimpleNamespace as N
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_character_goes_to_the_other_seat():
    from full_stream import opp_force
    assert opp_force(N(opp_char=12), 0) == ("--c1 12",) and opp_force(N(opp_char=12), 1) == ("--c0 12",) and opp_force(N(opp_char=0), 1) == ("--c0 0",)
    assert opp_force(N(opp_char=None), 0) == ()


def test_only_for_an_exploiter_that_plays_the_pool_alone():
    from full_stream import check_opp_char
    ok = dict(league_frac=0, group_mix="", hard_frac=0, pool_frac=1.0)
    check_opp_char(N(opp_char=12, **ok)); check_opp_char(N(opp_char=None, **{**ok, "hard_frac": 0.1}))
    for bad in (dict(hard_frac=0.1), dict(pool_frac=0.5), dict(league_frac=0.4)):
        try:
            check_opp_char(N(opp_char=12, **{**ok, **bad})); raise AssertionError(bad)
        except SystemExit:
            pass


def test_the_plan_carries_the_option():
    import numpy as np
    from full_stream import Trainer
    t = Trainer.__new__(Trainer); t.pool = ["x.pt"]; t.rng = np.random.default_rng(0)
    t.a = N(opp_char=12, league_frac=0, group_mix="", hard_frac=0.0, pool_frac=1.0, games=64, workers=4, hard_cost=4.0)
    groups, specs, wgroup, learner = t.plan(1)
    assert sorted((g[2], g[7]) for g in groups) == [(0, "--c1 12"), (1, "--c0 12")] and sum(s[2] for s in specs) == 64


def test_scores_follow_the_seat():
    from char_read import scores
    assert scores([[dict(seed=2, winner=1), dict(seed=1, winner=0)], [dict(seed=5, winner=1), dict(seed=6, winner=-1)]]) == [1.0, 0.0, 1.0, 0.5]


def test_the_learners_own_character_against_one_pool_net():
    from full_stream import own_force
    own = {os.path.normcase(os.path.abspath("a/snapshot.pt")): 12}
    assert own_force(own, "a/snapshot.pt", 0) == ("--c0 12",) and own_force(own, "a/snapshot.pt", 1) == ("--c1 12",)
    assert own_force(own, "b/snapshot.pt", 0) == () and own_force({}, "a/snapshot.pt", 0) == () and own_force(None, "a/snapshot.pt", 1) == ()
