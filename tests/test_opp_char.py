"""full_stream --opp-char and python/char_read.py: the exploiter of one character."""
import os, sys
from types import SimpleNamespace as N
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_character_goes_to_the_other_seat():
    from match_plan import character_option
    assert character_option(1, 12) == "--c1 12" and character_option(0, 12) == "--c0 12" and character_option(0, 0) == "--c0 0"
    assert character_option(1, None) == ""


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
    t.a = N(opp_char=12, league_frac=0, group_mix="", hard_frac=0.0, pool_frac=1.0, games=64, workers=4, hard_cost=4.0, seed=0)
    groups, specs, worker_group = t.plan(1)
    assert sorted((g.learner_seat, g.options) for g in groups) == [(0, "--c1 12"), (1, "--c0 12")] and sum(s[2] for s in specs) == 64


def test_scores_follow_the_seat():
    from char_read import scores
    assert scores([[dict(seed=2, winner=1), dict(seed=1, winner=0)], [dict(seed=5, winner=1), dict(seed=6, winner=-1)]]) == [1.0, 0.0, 1.0, 0.5]


def test_the_learners_own_character_against_one_pool_net():
    import numpy as np
    from match_plan import mixed_games, net_key
    a = N(group_mix="snap=0.5,self=0.5", group_picks="snap=2", games=64, hard_cost=4.0, league_uniform=0.0)
    groups = mixed_games(a, ["a/snapshot.pt", "b/snapshot.pt"], lambda o: "snap", {}, np.random.default_rng(0), {net_key("a/snapshot.pt"): 12})
    assert sorted((g.opponent, g.learner_seat, g.options) for g in groups if g.opponent) == [
        ("a/snapshot.pt", 0, "--c0 12"), ("a/snapshot.pt", 1, "--c1 12"), ("b/snapshot.pt", 0, ""), ("b/snapshot.pt", 1, "")]
