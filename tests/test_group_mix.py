"""--group-mix (python/full_stream.py, Cale 2026-12-19): the league by groups, so many near-identical own checkpoints cannot take the share of the elite set."""
import os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import full_stream as FS


def trainer(pool, elite):
    t = FS.Trainer.__new__(FS.Trainer)
    t.a = types.SimpleNamespace(group_mix="hard=0.15,elite=0.4,snap=0.15,recent=0.15,self=0.15", group_picks="elite=4,snap=2,recent=3", league_uniform=0.0, games=2048, workers=16,
                                hard_cost=4.0, seed=0, group_exploiters=False, group_own=[], out="data/full/exabR/r03-reader-main")
    t.pool = pool; t.wr = {}; t.own_chars = {}; t.focus = {}; t.rng = np.random.default_rng(1)
    t.elite = {os.path.normcase(os.path.abspath(p)) for p in elite}
    return t


def test_groups_get_their_shares_whatever_the_number_of_entries():
    own = [f"data/full/exabR/r03-reader-main/net-{i:05d}.pt" for i in range(10, 260, 10)]   # 25 near-copies of the current net
    elite = [f"data/full/fresh/r{i:02d}-reader-main/best.pt" for i in (12, 29, 43)]
    snaps = ["data/full/exabR/r02-reader-exploiter/snapshot.pt", "data/full/xexp/e1-g001-c03/snapshot.pt"]
    other = ["data/full/lm1/r30-reader-main/best.pt"]   # another island's net that is not elite: no games
    t = trainer(own + elite + snaps + other, elite)
    groups, specs, worker_group = t.plan(1)
    games = {"elite": 0, "snap": 0, "recent": 0, "hard": 0, "self": 0}
    for g in groups:
        if g.opponent is None:
            games["self" if g.label == "net vs net" else "hard"] += g.games
        else:
            games[t.group_of(g.opponent)] += g.games
    tot = sum(games.values())
    assert tot == 2048, games
    assert abs(games["elite"] / tot - 0.4) < 0.03 and abs(games["recent"] / tot - 0.15) < 0.03 and abs(games["snap"] / tot - 0.15) < 0.03, games
    assert not any(g.opponent and "lm1" in g.opponent for g in groups), "a non-elite net of another island gets no games"
    assert t.group_of(snaps[0]) == "snap" and t.group_of(elite[0]) == "elite" and t.group_of(own[0]) == "recent" and t.group_of(other[0]) is None


def test_the_exploiters_in_focus_share_their_games_equally():
    d = "data/full/exabR"; focus = [f"{d}/r05-reader-exploiter/snapshot.pt", f"{d}/r05-league-exploiter2/snapshot.pt"]
    own, elite, snap = [f"{d}/r03-reader-main/best.pt"], ["data/full/fresh/r12-reader-main/best.pt"], [f"{d}/r02-reader-exploiter/snapshot.pt"]
    t = trainer(own + elite + snap + focus, elite); t.a.focus_share = 0.3
    t.focus = {FS.match_plan.net_key(p): 1 for p in focus}; t.own_chars = {FS.match_plan.net_key(focus[0]): 7}
    t.wr = {FS.match_plan.net_key(focus[0]): 0.95}   # nearly beaten: it keeps its part all the same
    groups, specs, _ = t.plan(1); n = lambda nets: sum(g.games for g in groups if g.opponent in nets)
    assert sum(g.games for g in groups) == 2048 == sum(s[2] for s in specs) and n(focus[:1]) == n(focus[1:]) and abs(n(focus) / 2048 - 0.3) < 0.01
    assert abs(n(snap) / 2048 - 0.15 * 0.7) < 0.01 and abs(n(elite) / 2048 - 0.4 * 0.7) < 0.01, "the others keep their proportions"
    assert {g.options for g in groups if g.opponent == focus[0]} == {"--c0 7", "--c1 7"} and {g.options for g in groups if g.opponent == focus[1]} == {""}


def test_the_parts_of_the_exploiters_in_focus_can_follow_weights():
    d = "data/full/exabR"; focus = [f"{d}/r05-league-exploiter{k}/snapshot.pt" for k in range(2, 24)]; elite = ["data/full/fresh/r12-reader-main/best.pt"]
    t = trainer(elite + focus, elite); t.a.focus_share = 0.3; weights = [0.25, 0.05] + [0.001] * 20
    t.focus = dict(zip(map(FS.match_plan.net_key, focus), weights)); groups, specs, _ = t.plan(1); n = [sum(g.games for g in groups if g.opponent == p) for p in focus]
    assert sum(g.games for g in groups) == 2048 and abs(n[0] / n[1] - 5) < 0.3 and min(n) == 2, "at least one game a seat"


def test_a_few_exploiters_an_iteration_get_their_parts_on_average():
    d = "data/full/exabR"; focus = [f"{d}/r05-league-exploiter{k}/snapshot.pt" for k in range(2, 24)]; elite = ["data/full/fresh/r12-reader-main/best.pt"]
    t = trainer(elite + focus, elite); t.a.focus_share, t.a.focus_slots = 0.3, 5; w = np.array([0.3, 0.1] + [0.03] * 20); n = np.zeros(22)
    t.focus = dict(zip(map(FS.match_plan.net_key, focus), w))
    for it in range(1, 801):
        groups, _, _ = t.plan(it); k = np.array([sum(g.games for g in groups if g.opponent == p) for p in focus]); n += k
        assert sum(g.games for g in groups) == 2048 and 4 <= (k > 0).sum() <= 5 and abs(k.sum() - 0.3 * 2048) < 12
    assert np.abs(n / n.sum() - w).max() < 0.006, "on average the same parts as with all of them"
