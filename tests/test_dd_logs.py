"""python/dd_logs.py: the lines sent to Datadog."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import dd_logs as L
import registry


def test_a_rescored_round_is_sent_once_with_its_newest_score():
    p = "data/full/fresh/r%02d-reader-main/best.pt"
    rows = [(1, "", "", p % 1, 0.9, "1"), (2, "", "", p % 2, 0.5, "2"), (3, "", "", p % 2, 0.6, "2"), (4, "", "", "data/full/other/r02-reader-main/best.pt", 0.6, "2")]
    assert L.score_rows(rows, {"data/full/fresh": "D"}, registry.round_of) == [dict(kind="score", island="D", round=2, sealed=0.6, net="D-r2")]


def test_a_grid_row_holds_only_pairs_that_were_played():
    r = L.matchup_rows([("D-r2", "D", "d"), ("E-r1", "E", "e"), ("F-r1", "F", "f")], {("d", "e"): 0.625, ("e", "d"): 0.375})
    assert r[0] == dict(kind="matchup", island="D", net="D-r2", vs_E=62.5) and r[2] == dict(kind="matchup", island="F", net="F-r1")
