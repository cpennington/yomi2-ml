"""python/dd_rows.py: the lines for the Datadog dashboards."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import dd_rows as R


def test_empty_fields_are_left_out():
    assert R.flat("x", a=None, b=float("nan"), c=0.1234567, d=0, e="") == {"kind": "x", "c": 0.12346, "d": 0, "e": ""}


def test_a_round_takes_its_row_of_the_newest_generation():
    g = {"gens": [{"gen": 1}, {"gen": 2}], "data": {"1": {"D": {"4": {"sealed": 0.5, "hard": 0.7}}}, "2": {"D": {"4": {"sealed": 0.4, "hard": 0.7}}}}}
    r = R.rounds({("D", 4): {"reader_exploit_last": 0.6, "round_seconds": 120.0}, ("D", 5): {}}, g)
    assert r == [dict(kind="round", island="D", round=4, sealed=0.4, hard=0.7, exploit_last=0.6, minutes=2.0), dict(kind="round", island="D", round=5)]
    assert [(x["generation"], x["newest"]) for x in R.generations(g)] == [(1, 0), (2, 1)]


def test_settled_names_both_exploiter_signals_alike():
    row = lambda key, score: dict(island="D", rounds=9, settled=False, score=score, thin=None, slots=[dict(key=key, value=[0.1, 0.02], ratio=2.0), dict(key="panel", value=None, ratio=None)])
    a, b = R.settled([row("tte", 2.0), row("exploit", None)])
    assert a["exploiter_change"] == b["exploiter_change"] == 0.1 and a["state"] == "unsettled" and b["state"] == "too few rounds" and "panel_change" not in a


def test_job_status_follows_the_dashboard():
    f = lambda **k: R.job_status(dict(dict(state="queued", arms=[]), **k), 1000, {"live-s1"})
    assert f() == "queued" and f(state="held") == "held" and f(arms=[{"name": "live-s1"}]) == "running" and f(prog=dict(updated=900)) == "running"
    assert f(prog=dict(updated=0)) == "queued" and f(log=dict(done=False)) == "started, not finished"


def test_arms_keep_the_newest_final_row_and_the_checkpoints():
    rows = [dict(tag="exp-cap-s2", t=1, sealed=0.4), dict(tag="exp-cap-s2", t=2, sealed=0.5), dict(tag="exp-cap-s2-best", t=1, sealed=0.6), dict(tag="exp-cap-s2-300", t=1, sealed=0.3), dict(tag="D-r04", t=1)]
    assert R.arms(rows) == [dict(kind="arm", arm="cap-s2", option="cap", seed=2, sealed=0.5, best_sealed=0.6), dict(kind="arm_point", arm="cap-s2", iteration=300, sealed=0.3)]


def test_ladder_elo_orders_the_nets():
    r = R.ladder_elo(dict(hard={"a": 0.5}, h2h={"a vs b": 0.36, "a vs c": 0.5, "b vs c": 0.64}, games=1000))
    assert r[0][1] == 0 and abs(r[1][1] - 100) < 1 and abs(r[2][1]) < 1 and 0 < r[1][2] < 20


def test_history_links_to_the_write_up_and_has_no_body():
    h = R.history([("d", "t", "results: a.md", "## Read\nIt held. More."), ("d", "u", "", "Change: x\nResult (docs/results/a.md): refuted.\nmore")], {"a.md"})
    assert h[0]["result"] == "It held. More." and h[0]["link"].endswith("docs/results/a.md") and h[1]["result"] == "refuted." and "body" not in h[1] and h[1]["tags"] == "-"


def test_mix_shares_and_owners():
    r = R.mix("T", [(1, "hard", 10, 9), (2, "hard", 25, 20), (2, "exabT/r01-reader-exploiter/snapshot", 75, 30), (2, "x/base", 0, 0)], {"exabT": "T"})
    assert [(x["round"], x["owner"], x["share"]) for x in r if x["kind"] == "mix"] == [(1, "Hard AI", 1.0), (2, "Hard AI", 0.25), (2, "base nets", 0.0), (2, "own exploiters", 0.75)]
    assert [x["win_rate"] for x in r if x["kind"] == "mix_opponent"] == [0.9, 0.8, 0.4]


def test_mix_opponents_cover_the_newest_rounds_only():
    r = R.mix("T", [(i, "hard", 10, 5) for i in range(1, 31)], {})
    assert [x["round"] for x in r if x["kind"] == "mix_opponent"] == list(range(11, 31)) and len([x for x in r if x["kind"] == "mix"]) == 30


def test_panel_parts_hold_every_round_once():
    row = lambda rnd, net, t, w: dict(series=True, round=rnd, net=net, t=t, hard=0.8, opp={"vs E-r14": 0.5}, by_char={"c": {"Jaina": [w, 10]}, "g": {}})
    r = [x for x in R.panel("T", [row(1, "best", 1, 5), row(1, "ema", 2, 6), row(2, "best", 3, 7), dict(row(2, "best", 4, 0), by_char=None)]) if x["kind"] == "panel_part"]
    assert [(x["round"], x["win_rate"]) for x in r] == [(1, 0.6), (2, 0.7)]


def test_shared_exploiters_name_their_islands():
    c = dict(gen=1, chunk=2, status="training", targets=["F", "I"], iters=500, win_rate=0.5, t=1, per_target={"F": 0.4})
    a, b = R.shared({"exploiters": [{"k": "2", "chunks": [c]}]})
    assert a["island"] == ["F", "I"] and a["targets"] == "F, I" and b["island"] == b["target"] == "F"


def test_a_round_is_sent_as_counts_that_add_up():
    m1, m2 = [("all", "Zane", "Rook", 6, 4), ("all", "Rook", "Rook", 3, 1), ("net vs net", "Zane", "Rook", 2, 1), ("net vs hard", "Zane", "Rook", 9, 9)], [("all", "Rook", "Zane", 5, 5), ("all", "Zane", "Lum", 0, 0)]
    p = [("Zane", "Red", "Rook", "Blue", 2, 1)]
    a, b = R.round_tables("D", 1, m1, p, {("Zane", "Rook"): (0.55, 6)}), R.round_tables("D", 2, m2, [], {}); get = lambda rows, **k: [r for r in rows if all(r.get(x) == v for x, v in k.items())]
    z = get(a, kind="char_round", games_type="all", character="Zane")[0]
    assert z == dict(kind="char_round", island="D", round=1, games_type="all", character="Zane", wins=6, seats=10, vs={"Rook": dict(wins=6, games=10)}, best={"Rook": dict(value=0.55, gem=6)})
    s = get(a, games_type="self-play", character="Rook")[0]
    assert s["own"] == {"Blue": dict(wins=1, seats=3)} and s["opp"] == {"Red": dict(wins=1, seats=3)} and "best" not in s
    assert get(a, kind="gem_round", gem="Red") == [dict(kind="gem_round", island="D", round=1, games_type="self-play", gem="Red", wins=2, seats=3, vs={"Blue": dict(wins=2, games=3)})]
    new = {}
    for r in get(a + b, games_type="all"):
        for o, c in r["vs"].items():
            x = new.setdefault((r["character"], o), [0, 0]); x[0] += c["wins"]; x[1] += c["games"]
    assert new == {("Zane", "Rook"): [11, 20], ("Rook", "Zane"): [9, 20], ("Rook", "Rook"): [4, 8]} and "Lum" not in str(b)


def test_the_loop_turn_by_turn():
    e, m = lambda r, start, c=None, k="reader-exploiter": (r, "exploiter", f"r{r:02d}-{k}", start, c, 500), lambda r: (r, "main", f"r{r:02d}-reader-main", "x", None, 300)
    st = [e(1, "data/full/T/r08-reader-main/best.pt"), m(1), m(2), e(3, "data/full/U\\r01-reader-exploiter\\last.pt"), e(3, "data/full/U/r03-reader-exploiter/last.pt", k="league-exploiter2"), m(3),
          e(4, "data/full/U/r01-reader-exploiter/snapshot.pt", 1), m(4)]
    x = {(1, "exploit"): 0.6, (1, "loop_win_after"): 0.55, (2, "loop_win_before"): 0.55, (2, "loop_win_after"): 0.48, (3, "r03-reader-exploiter"): 0.49, (3, "exploit"): 0.53, (3, "loop_win_after"): 0.47,
         (4, "exploit"): 0.7, (4, "loop_win_after"): 0.65}
    r = R.loop_turns("U", "U", st, x, ["Grave", "Jaina"], dict(win_rate=0.65, hist=[0.7, 0.65]))
    assert [t["run"] for t in r] == [1, 1, 1, 2, 2, 2, 3, 3, 3] and [t["reset"] for t in r[:-1]] == [1, 0, 0, 0, 0, 0, 0, 0] and [t["begins"] for t in r[:-1]] == [1, 0, 0, 1, 0, 0, 1, 0]
    assert [t.get("win_before") for t in r[:-1]] == [None, 0.6, 0.55, 0.48, 0.49, 0.53, None, 0.7] and [t.get("past") for t in r if t.get("side") == "main"] == [0, 1, 1, 0]
    assert r[6]["exploiter"] == "03 Jaina (r4)" and r[7]["total_iters"] == 3200 and r[-1]["kind"] == "loop_now" and r[-1]["next"] == "main" and r[-1]["turns_in_a_row"] == 1


def test_the_exploiters_win_rate_while_the_main_trains():
    assert R.recent_rate([(1, 400, 200), (12, 400, 100), (25, 600, 600)], need=600) == [(20, 1 - 300 / 800), (30, 0.0)] and R.recent_rate([]) == [] == R.recent_rate([(3, 10, 5)])
    t = [dict(kind="loop_turn", island="U", turn=n, run=1, round=n, side=s, iters=i, total_iters=a) for n, s, i, a in ((1, "exploiter", 500, 500), (2, "main", 300, 800))] + [dict(kind="loop_now")]
    c = R.loop_mains(t, {2: [(10, 0.59), (310, 0.5)]})
    assert [(x["turn"], x["step"], x["total_iters"], x["win_rate"]) for x in c] == [(2, 10, 510, 0.59)]


def test_a_main_against_several_exploiters_follows_the_hardest_one():
    names = ["Grave", "Jaina"]; e = lambda k, c: (1, "exploiter", k, "data/full/T/r08-reader-main/best.pt", c, 500)
    st = [e("r01-league-exploiter2", 1), e("r01-league-exploiter3", 0), (1, "main", "r01-reader-main", "x", None, 300)]
    t = R.loop_turns("X", "X", st, {(1, "loop_win_after"): 0.9}, names, dict(win_rate=0.9, hist=[0.95, 0.9])); jaina, grave = [(10, 0.7), (20, 0.9)], [(10, 0.8), (30, 0.6)]
    trained = {"X/r01-league-exploiter2": 1, "X/r01-league-exploiter3": 2}
    u, several = R.against_several(t, trained, {3: {"X/r01-league-exploiter3": grave, "X/r01-league-exploiter2": jaina}})
    assert t[2]["attacks"] == "Grave" and u[2] == dict(t[2], attacks="Jaina, Grave", exploiter="01 Jaina (r1)") and u[:2] == t[:2] and u[2]["win_after"] == 0.9
    assert t[3]["kind"] == "loop_now" and u[3] == dict(t[3], attacks="Jaina, Grave", exploiter="01 Jaina (r1)")
    assert R.against_several(t[:2] + [dict(t[3], turn=2)], trained, {})[0][2]["attacks"] == "Grave", "after a turn of the exploiter the one in training stays"
    m = R.loop_mains(u, {3: grave}, several)
    assert [(x["step"], x["win_rate"], x.get("win_2")) for x in m] == [(10, 0.7, 0.8), (20, 0.9, None)] and "win_2" not in m[1]
    assert R.against_several(t, trained, {}) == (t, {}) and R.loop_mains(t, {3: grave}, {}) == R.loop_mains(t, {3: grave}) and [x["win_rate"] for x in R.loop_mains(t, {3: grave})] == [0.8, 0.6]


def test_matchup_ranges_leave_out_the_limits_nobody_set():
    import dd_logs as L, dd_rows as R
    d = {"names": ["A", "B"], "cells": {"A|B": [0.6, 0.2, None, 100], "B|A": [0.4, None, 0.8, 100]}, "loops": ["U", "W"], "rounds": 5,
         "summary": {"matchups": 1, "both": 0, "one": 1, "width": None, "holds": []}, "attacks": [{"char": "A", "loop": "U", "round": 7, "own": None, "kept": 0.21234567}]}
    a, b, x, s = R.matchup_ranges(d)
    assert a == {"kind": "matchup_range", "character": "A", "rank": 1, "vs": {"B": {"est": 0.6, "low": 0.2, "games": 100}}} and b["rank"] == 2 and b["vs"]["A"] == {"est": 0.4, "high": 0.8, "games": 100}
    assert x == {"kind": "matchup_attack", "island": "U", "character": "A", "round": 7, "kept": 0.21235}
    assert s == {"kind": "matchup_summary", "matchups": 1, "both": 0, "one": 1, "rounds": 5, "loops": "U, W", "holds_n": 0, "holds": "none yet"}
    assert R.matchup_ranges(dict(d, summary=dict(d["summary"], holds=[["A", "B"]])))[-1]["holds"] == "A over B"
    assert {L.unit(r) for r in (a, x, s)} == {(L.TABLES, k) for k in ("matchup_range", "matchup_attack", "matchup_summary")}, "whole tables"
