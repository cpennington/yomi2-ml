"""human_odds.py's yardsticks on hand-made choices: a player who follows the net's odds shows no difference from it."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import human_odds


def test_expected_shares_and_errors():
    rows = [dict(game=f"g{i // 10}", at=0 if i % 10 < 8 else 1, options=[["play A0", "fast attack", 0.8], ["play d1", "dodge", 0.18], ["play L0", "low block", 0.02]]) for i in range(200)]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.jsonl"); open(p, "w").write("\n".join(json.dumps(r) for r in rows)); got = human_odds.load(p)
    assert abs(got[0]["low_net"] - 0.02) < 1e-9 and got[0]["low"] == 0 and got[9]["kind"] == "dodge"
    diff, se = human_odds.per_game(got, lambda r: (r["kind"] == "fast attack") - r["exp"]["fast attack"])
    assert abs(diff) < 1e-9 and se < 1e-9   # every game has the same 8 of 10
    assert abs(human_odds.per_game(got, lambda r: r["low"])[0]) < 1e-9
