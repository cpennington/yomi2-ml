"""python/matchup_ranges.py: matchup estimates and the limits that the loops' exploiters set on them."""
import os, sqlite3, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import matchup_ranges as M


def test_pairs_both_ways_without_mirrors():
    t = M.by_pair([("A", "B", 10, 6, 3, 1), ("B", "A", 10, 5, 5, 0), ("A", "A", 9, 5, 4, 0)])
    assert t == {("A", "B"): [20, 11.5], ("B", "A"): [20, 8.5]}
    assert M.attacked([("A", "C"), ("C", "A"), ("B", "C")]) == "C" and M.attacked([("A", "C"), ("B", "D")]) is None and M.attacked([]) is None


def test_the_tightest_loop_sets_the_limit_and_a_side_without_an_attack_has_none():
    own = {"U": {("A", "B"): [100, 70], ("B", "A"): [100, 30], ("A", "D"): [100, 60], ("D", "A"): [100, 40]}, "W": {("A", "B"): [1000, 600], ("B", "A"): [1000, 400]}}
    c = M.ranges(own, {("U", "A"): (3, {"B": 0.45, "D": 0.7}), ("W", "A"): (5, {"B": 0.6, "D": 0.4}), ("U", "B"): (4, {"A": 0.9})})
    x = c["A", "B"]; assert abs(x["est"] - 0.65) < 1e-9 and abs(x["low"] - 0.55) < 1e-9 and x["high"] == 0.9 and x["games"] == 1100
    y = c["B", "A"]; assert abs(y["low"] - 0.1) < 1e-9 and y["high"] == 0.45
    assert abs(c["A", "D"]["low"] - 0.6) < 1e-9 and c["A", "D"]["high"] is None
    s = M.summary(c); assert (s["matchups"], s["both"], s["one"]) == (2, 1, 1) and abs(s["width"] - 0.35) < 1e-9 and s["holds"] == [("A", "D"), ("A", "B")]


def test_reads_the_latest_long_enough_exploiter_of_a_character_from_the_database():
    db = sqlite3.connect(":memory:")
    db.executescript("CREATE TABLE stages(id INTEGER, dir TEXT, round INTEGER); CREATE TABLE exploit_snap(key TEXT, scope TEXT, win_rate REAL); CREATE TABLE stage_matchups(stage_id, label, a, b, n, wins_a, wins_b, draws);")
    stages = ["exabU/r01-reader-main", "exabU/r02-reader-exploiter", "exabU/r09-league-exploiter2", "exabU/r09-league-exploiter3"]
    db.executemany("INSERT INTO stages VALUES(?,?,?)", [(i, s, int(s[7:9])) for i, s in enumerate(stages)]); play = lambda *r: db.execute("INSERT INTO stage_matchups VALUES(?,?,?,?,?,?,?,?)", r)
    play(0, "net vs net", "A", "B", 10, 6, 4, 0); play(0, "net vs hard", "A", "B", 10, 10, 0, 0)
    for sid, wins in ((1, 9), (2, 8), (3, 7)):
        play(sid, "all", "B", "A", 10, wins, 10 - wins, 0); play(sid, "all", "A", "D", 10, 10 - wins, wins, 0)
    for k in (1, 2, 3):
        db.execute("INSERT INTO exploit_snap VALUES('exabU/loop-chars',?,0)", ("data/full/" + stages[k],))
    db.execute("INSERT INTO exploit_snap VALUES('exabU/loop-chars','data/full/exabU/r01-reader-main',-1)"); db.execute("INSERT INTO exploit_snap VALUES('smoke/turns/loop-chars','x',0)")
    old = M.RUN_GAMES
    try:
        M.RUN_GAMES = 40; assert M.read(db)[1] == {("U", "A"): (9, {"B": 0.7, "D": 0.7})}, "the two turns of round 9 count together"
        M.RUN_GAMES = 41; assert M.read(db)[1] == {}
        M.RUN_GAMES = 20; own, attacks = M.read(db)
    finally:
        M.RUN_GAMES = old
    assert own == {"U": {("A", "B"): [10, 6], ("B", "A"): [10, 4]}} and attacks == {("U", "A"): (9, {"B": 0.7, "D": 0.7})}
