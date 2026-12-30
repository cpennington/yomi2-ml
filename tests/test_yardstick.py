"""When a loop's exploitability is measured again, and what the measurements say (python/yardstick.py)."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_names_go_both_ways_and_other_runs_do_not_count():
    import yardstick as Y
    assert Y.parse(Y.name("U", 30)) == ("U", 30) and Y.name("U", 30) == "eh-u30-from-u30-s1" and Y.parse(Y.name("W", 0)) == ("W", 0)
    assert Y.parse("eh-x31-from-x31-s1e") == ("X", 31) and Y.parse("eh-x31-from-x31-s2") is None
    assert Y.parse("eh-u30-from-e-s1") is None and Y.parse("eh-u30-from-u16-s1") is None


def test_measured_at_the_start_and_every_fifteen_rounds():
    import yardstick as Y
    assert Y.due([], 0) == 0 and Y.due([0], 14) is None and Y.due([0], 15) == 15 and Y.due([16, 30], 44) is None and Y.due([16, 30], 47) == 47


def test_two_measurements_without_a_drop_mean_change():
    import yardstick as Y
    assert "too few" in Y.verdict([0.55, 0.55])
    assert "NO PROGRESS" in Y.verdict([0.58, 0.55, 0.545, 0.55]) and "harder" in Y.verdict([0.55, 0.55, 0.53]) and "harder" in Y.verdict([0.57, 0.54, 0.54])


def test_not_judged_before_the_whole_cast_was_attacked():
    import yardstick as Y
    assert Y.covered([4.0, -1.0, 11.0, 4.0]) == 2 and Y.covered([]) == 0
    flat = [0.55, 0.55, 0.55]
    assert "8 of 22" in Y.verdict(flat, 8) and "NO PROGRESS" not in Y.verdict(flat, 21) and "NO PROGRESS" in Y.verdict(flat, Y.CAST)
