"""The dashboard's Island tab: its data comes from the run database only (dashboard.island_detail), and the matchup card lives in that tab, not the overview."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_island_detail_shape():
    import dashboard
    o = json.loads(dashboard.island_detail("J"))
    assert o["letter"] == "J" and o["dir"] == "lm1" and o["lineage"] == "J"
    assert len(o["rounds"]) >= 23 and "vs_hard" in o["rounds"]["5"]
    assert any(p["series"] and p["round"] == 5 for p in o["panel"])
    assert all("xholdout" not in p["opp"] for p in o["panel"])
    rounds = o["mix"]["rounds"]
    assert rounds and all(isinstance(v[0][1], int) or isinstance(v[0][1], float) for v in rounds.values())
    assert o["mix"]["who"]["hard"][1] == "hard"
    assert any(w[0] == "G" and w[1] == "main" for w in o["mix"]["who"].values()), "other islands' mains are told apart from base nets"
    assert dashboard.island_detail("J") is dashboard.island_detail("J"), "cached while the database rows are unchanged"
    assert "error" in json.loads(dashboard.island_detail("Z"))


def test_matchup_card_moved():
    html = open(os.path.join(ROOT, "python", "dashboard.html"), encoding="utf-8").read()
    a, b, c = html.index('id="isdView"'), html.index('id="islMxCard"'), html.index('id="expsView"')
    assert a < b < c, "the character matchups card is inside the Island tab"
    assert html.index('id="islView"') < a
