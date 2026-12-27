"""The dashboard's settledness card shows the planner's own scoring: the same status() the supervisor orders islands by (python/yomi/planner.py), with
nothing about the signals written in the page. This fails if the two drift apart or a signal gets hard-coded into the page again."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
HERE = os.path.dirname(os.path.abspath(__file__))


def test_dashboard_card_equals_planner_status():
    import dash_islands, dashboard
    from yomi import planner
    planner.SOURCE = "db"
    for _ in range(3):   # read the planner before and after the card: training may finish a round in between, then all are read again
        status = {i: planner.status(i) for i in planner.ISL}
        dash_islands._settled[:] = [0.0, None]
        card = {c["island"]: c for c in dashboard.settledness()}
        if status == {i: planner.status(i) for i in planner.ISL}:
            break
    else:
        raise AssertionError("the planner's status changed during each of three reads")
    assert set(card) == set(planner.ISL)
    for i in planner.ISL:
        s = status[i]
        c = card[i]
        assert (c["score"], c["settled"], c["rounds"]) == (s["score"], s["settled"], s["rounds"]), i
        h = s["history"].get(s["last_round"], {})
        shown = {x["key"] for x in c["slots"]}
        assert shown <= set(planner.MARGIN) and len(c["slots"]) == 4, i
        assert set(h.get("signals", {})) <= shown, f"{i}: a signal the planner scores is missing from the card"
        assert {x["key"]: x["margin"] for x in c["slots"]} == {k: planner.MARGIN[k] for k in shown}, i


def test_page_has_no_signal_names_of_its_own():
    html = open(os.path.join(HERE, "..", "python", "dashboard.html"), encoding="utf-8").read()
    a = html.index("function renderSettled"); b = html.index("// ---------- Island tab")
    body = html[a:b]
    for word in (r"\btte\b", r"\"exploit\"", r"\"selfplay\"", r"\"panel\"", r"0\.005", r"0\.002"):
        assert not re.search(word, body), f"renderSettled writes {word} itself; it must come from the planner's slots"
