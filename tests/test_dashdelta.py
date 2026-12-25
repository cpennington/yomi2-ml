"""A page that follows the dashboard's changes holds the same data as one that loads all of it."""
import copy, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import dashdelta


def apply(page, body):   # what applyDelta in dashboard.html does
    m = json.loads(body); page = {} if m["base"] is None else dict(page)
    for name, s in m["sections"].items():
        if s.get("order") is None and "" in s["rows"]:
            page[name] = s["rows"][""]; continue
        have = page.get(name) or {}
        if s["list"]:
            have = {str(x["id"]): x for x in have}
        order = s.get("order") or list(have); have = {**have, **s["rows"]}
        page[name] = [have[k] for k in order] if s["list"] else {k: have[k] for k in order}
    return m["tag"], page


BASE = {"runs": [{"id": f"r{i}", "points": list(range(300))} for i in range(50)], "batches": [{"id": "b", "games": 1}], "islmx": {"u": {"1": [1]}, "t": {"1": [2]}},
        "islands": {"u": [1]}, "experiments": {"jobs": [], "panel": [1]}, "refs": {"x": 1.5}, "now": None}


def test_follows_changes_and_sends_little():
    tag, parts = dashdelta.cut(BASE); full = dashdelta.since(tag, parts, ""); at, page = apply({}, full)
    assert at == tag and page == BASE
    assert len(dashdelta.since(tag, parts, tag)) < 100
    d = copy.deepcopy(BASE)
    d["runs"][3]["points"].append(7); d["runs"].insert(0, {"id": "new", "points": []}); d["runs"].pop(); d["islmx"]["u"]["2"] = [3]; del d["islmx"]["t"]; d["refs"] = {}
    d["runs"][1]["loss"] = float("nan")
    tag2, parts2 = dashdelta.cut(d); body = dashdelta.since(tag2, parts2, at); at, page = apply(page, body); d["runs"][1]["loss"] = None
    assert at == tag2 != tag and page == d and len(body) < len(full) / 5
    d["runs"] = d["runs"][::-1]
    tag3, parts3 = dashdelta.cut(d); at, page = apply(page, dashdelta.since(tag3, parts3, at))
    assert page == d and [r["id"] for r in page["runs"]] == [r["id"] for r in d["runs"]]


def test_an_unknown_version_gets_everything():
    tag, parts = dashdelta.cut(BASE); body = dashdelta.since(tag, parts, "0" * 16)
    assert json.loads(body)["base"] is None and apply({"left": 1}, body)[1] == BASE


def test_old_versions_are_dropped():
    first = dashdelta.cut(BASE)[0]
    for i in range(dashdelta.KEEP + 3):
        dashdelta.cut(dict(BASE, refs={"i": i}))
    assert len(dashdelta._versions) == dashdelta.KEEP and first not in dashdelta._versions
