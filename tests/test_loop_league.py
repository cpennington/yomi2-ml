"""python/loop_league.py: the alternating loop, turn by turn, with the trainer and the games replaced."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import loop_league as LL
LL.load_torch_early = lambda after=20: None   # its thread would import hub_eval while a later test does, and one of the two gets half a module

F = "data/full"


def test_starts_are_the_best_of_different_families():
    e25, e20, f, d, x = f"{F}/seedE/r25-reader-main/best.pt", f"{F}/seedE/r20-reader-main/best.pt", f"{F}/zero/r27-reader-main/best.pt", f"{F}/fresh/r40-reader-main/best.pt", f"{F}/fresh/r49-reader-exploiter/snapshot.pt"
    assert LL.pick_starts({e25: 0.50, e20: 0.49, f: 0.44, x: 0.42}, 2) == [e25, f]
    assert LL.pick_starts({e25: 0.50, e20: 0.49}, 2) == [e25, e20]
    c = LL.candidates([e25, d], [x, f, e20], e25, own=[f"{F}/fresh"])
    assert c == [x], "not the target, not the lineage's own mains, no main that is only in the pool"
    assert LL.family(x) == "D-exploiter" and LL.family(d) == "D"


def test_what_several_exploiters_still_win_together():
    from loop_rule import still_open
    assert abs(still_open([0.6, 0.7, 0.4]) - 0.8) < 1e-9 and still_open([0.3, 0.49]) == 0.5


def test_an_exploiter_that_is_beaten_rests_until_it_wins_half_again():
    from loop_rule import resting
    r = resting(dict(a=0.44, b=0.45, c=0.7)); assert r == {"a"}
    assert resting(dict(a=0.49, b=0.49, c=0.7), r) == {"a"} and resting(dict(a=0.5, b=0.3, c=0.7), r) == {"b"} and resting({}, r) == set()


def test_whose_turn():
    from loop_rule import turn
    assert turn(None, []) == "new" and turn(0.62, [0.62]) == "main" and turn(0.49, [0.49]) == "exploiter" and turn(0.5, [0.5]) == "main"
    assert turn(0.60, [0.66, 0.64, 0.62, 0.60]) == "main", "the main is getting somewhere"
    assert turn(0.65, [0.66, 0.655, 0.65]) == "main" and turn(0.65, [0.66, 0.66, 0.655, 0.65]) == "new", "stuck only after three turns"
    assert turn(0.47, [0.40, 0.42, 0.45, 0.47]) == "exploiter" and turn(0.41, [0.40, 0.42, 0.41, 0.41]) == "new"


def test_when_an_exploiter_has_levelled_off():
    from loop_rule import CHAR_LEVEL, levelled
    assert not levelled([]) and not levelled([0.53]) and not levelled([0.53, 0.53]), "three turns at least"
    assert not levelled([0.52, 0.54, 0.55]) and levelled([0.52, 0.54, 0.55, 0.555]) and levelled([0.55, 0.56, 0.54]), "two turns that gain less than 0.02 together"
    assert not levelled([0.6], CHAR_LEVEL) and levelled([0.6, 0.62], CHAR_LEVEL) and not levelled([0.6, 0.64], CHAR_LEVEL), "one turn that gains less than 0.03"
    assert levelled([0.5, 0.6, 0.7, 0.8], CHAR_LEVEL) and not levelled([0.5, 0.6, 0.7, 0.8]) and levelled([0.1 * k for k in range(8)])


class Loop:
    """The loop with the trainer and the games replaced: beat(exploiter path, main path) gives the measured win rate."""
    def __init__(self, tmp, beat, extra=()):
        self.extra = list(extra)
        self.tmp, self.beat, self.state, self.calls, self.logged, self.main = str(tmp), beat, {}, [], [], "m/r00-reader-main/best.pt"

    def turn(self, rnd):
        """One call for this round; returns the stage that trained and its arguments."""
        from yomi import db as yomidb
        me, n = self, len(self.calls)
        cwd = os.getcwd(); os.chdir(self.tmp)
        json.dump({"members": [dict(path=p) for p in ("a/r01-reader-main/best.pt", "b/r01-reader-main/best.pt")]}, open("e.json", "w"))

        def run(args, o):
            me.calls.append((os.path.basename(o), args)); os.makedirs(o, exist_ok=True)
            for f in ("last.pt", "best.pt", "ema.pt"):
                open(os.path.join(o, f), "w").write(f)
        class Log:
            def __init__(self, *a, **k): pass
            def log(self, step, **row): me.logged.append(row)
        old = LL.L.run, LL.L.rows, LL.L.RunLog, LL.win_rates, yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit, yomidb.exploit_key
        LL.L.run, LL.L.RunLog = run, Log
        LL.L.rows = lambda o: [dict(step=500, field_mean=0.7, vs_hard=0.8, loop_open=2, loop_value=0.5, loop_worst=0.51)]
        LL.win_rates = lambda t, nets, g, s, chars=None: {p: me.beat(p, t, chars[p]) if chars and p in chars else me.beat(p, t) for p in nets}
        yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit = (lambda k: dict(me.state.get(k, {}))), (lambda k, v: me.state.__setitem__(k, v)), (lambda *a: None)
        yomidb.exploit_key = lambda o, n: o + "/" + n
        try:
            LL.main(["--init", self.main, "--round", str(rnd), "--pool", self.main, "--elite-list", "e.json", "--out", "isl", *self.extra, "--trainer", "--hub", "--cap-loss"])
            assert LL.L.TRAINER_EXTRA == ["--hub", "--cap-loss"]
        finally:
            LL.L.run, LL.L.rows, LL.L.RunLog, LL.win_rates, yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit, yomidb.exploit_key = old
            LL.L.TRAINER_EXTRA[:] = ["--hub"]; os.chdir(cwd)
        assert len(self.calls) == n + 1, "one stage a turn"
        name, args = self.calls[-1]
        if name.endswith("reader-main"):
            self.main = f"isl/{name}/best.pt"
        return name, args


def test_the_exploiter_trains_until_it_wins_then_the_main(tmp_path):
    rate = {"r01-reader-exploiter": 0.45, "r01-league-exploiter2": 0.56}
    lo = Loop(tmp_path, lambda p, t: 0.48 if t.endswith("r01-reader-main/best.pt") or "r01-reader-main" in t else rate.get(p.replace("\\", "/").split("/")[1], 0.4))
    n1, a1 = lo.turn(1); assert n1 == "r01-reader-exploiter" and a1[1] == "m/r00-reader-main/best.pt", "the first exploiter starts as a copy of the main"
    assert a1[a1.index("--iters") + 1] == "500" and not os.path.exists(tmp_path / "isl" / n1 / "snapshot.pt")
    n2, a2 = lo.turn(1); assert n2 == "r01-league-exploiter2" and a2[1].replace("\\", "/") == "isl/r01-reader-exploiter/last.pt", "it goes on from its last turn"
    assert os.path.exists(tmp_path / "isl" / n2 / "snapshot.pt")
    n3, a3 = lo.turn(1); assert n3 == "r01-reader-main" and any(x.replace("\\", "/") == "isl/r01-league-exploiter2/snapshot.pt" for x in a3) and a3[a3.index("--iters") + 1] == "500"
    assert open(tmp_path / "isl" / n3 / "best.pt").read() == "ema.pt" and not os.path.exists(tmp_path / "isl" / n3 / "best-raw.pt")
    row = lo.logged[-1]; assert row["loop_win_before"] == 0.56 and row["loop_win_after"] == 0.48 and row["loop_exploit_turns"] == 2 and row["loop_main_open"] == 2
    assert lo.turn(2)[0] == "r02-reader-exploiter", "the exploiter is losing now"


def test_a_stuck_main_gets_a_new_exploiter(tmp_path):
    lo = Loop(tmp_path, lambda p, t: {"a": 0.42, "b": 0.41}.get(p.split("/")[0], 0.66))
    names = [lo.turn(1)[0]] + [lo.turn(r)[0] for r in (1, 2, 3)]
    assert names == ["r01-reader-exploiter", "r01-reader-main", "r02-reader-main", "r03-reader-main"]
    n, a = lo.turn(4); assert n == "r04-reader-exploiter" and a[1].startswith("a/"), "the second exploiter starts from the best net of another family"
    assert lo.state["isl/loop-turns"]["gen"] == 2 and list(lo.state["isl/loop-turns"]["snaps"]) == ["a/r01-reader-main"] and lo.turn(4)[0] == "r04-reader-main"


def test_exploiters_that_never_win_do_not_keep_the_main_waiting(tmp_path):
    lo = Loop(tmp_path, lambda p, t: 0.4); names = [lo.turn(1)[0] for _ in range(LL.MAX_TURNS + 1)]
    assert names[-1] == "r01-reader-main" and not any("main" in n for n in names[:-1]) and lo.state["isl/loop-turns"]["gen"] >= 2


def test_a_cut_off_turn_is_done_again_the_same_way(tmp_path):
    lo = Loop(tmp_path, lambda p, t: 0.45); lo.turn(1); keep = json.loads(json.dumps(lo.state)); a = lo.turn(1)
    lo.state = keep; assert lo.turn(1) == a


def test_an_older_loop_goes_on_from_its_strongest_exploiter(tmp_path):
    for n in ("r01-reader-exploiter", "r01-league-exploiter2", "r02-reader-exploiter"):
        os.makedirs(tmp_path / "isl" / n); open(tmp_path / "isl" / n / "snapshot.pt", "w").write("x")
    lo = Loop(tmp_path, lambda p, t: 0.65 if "exploiter2" in p else 0.55)
    assert lo.turn(2)[0] == "r02-reader-main" and "league-exploiter2" in lo.state["isl/loop-turns"]["cont"], "round 2's own leftovers do not count"


def test_stage_arguments_are_the_trainers(tmp_path):
    import stream_config
    lo = Loop(tmp_path, lambda p, t: 0.6); ex, main = [stream_config.parse([*lo.turn(1)[1], "--hub", "--out", "x"]) for _ in range(2)]
    assert ex.iters == main.iters == 500 and ex.pool_only and ex.field == ["target=m/r00-reader-main/best.pt"] and not ex.stop_main and not ex.stop_exploiter
    assert main.stop_main == 0.5 and main.group_exploiters and abs(sum(float(x.split("=")[1]) for x in main.group_mix.split(",")) - 1) < 1e-9


def test_the_supervisor_takes_a_turn_without_a_new_main(tmp_path):
    import registry as R
    from yomi import supervisor as S
    said, ran = [], []
    sup = S.Supervisor(dry=True); sup.dry = False
    sup.say, sup.run, sup.send_results, sup.next_round, sup.round_cmd, sup.rules_env, sup.stop = said.append, (lambda c, **k: ran.append(c) or 0), (lambda *a: None), (lambda I: 2), (lambda I, n: ["x"]), (lambda *a, **k: {}), (lambda: False)
    sup.island = lambda I, k: str(tmp_path / "none") if k == "dir" else None
    assert sup._round("U") is True and ran == [["x"]] and "turn of the exploiter" in said[-1], "no panel, no retry"


def test_supervisor_and_pool_of_a_loop_island():
    import registry as R
    from yomi import supervisor as S
    d = f"{F}/exabZ"; R.ISLANDS["Z"] = dict(dir=d, seed="seed.pt", first=1, isolated=True, no_shared=True, pool_of=("D", 49), elite=True, loop=True)
    keep = R.pool_for, R.refresh
    nets = [f"{d}/r01-reader-main/best.pt", f"{d}/r01-reader-exploiter/last.pt", f"{d}/r01-league-exploiter2/last.pt", f"{d}/r01-league-exploiter2/snapshot.pt", f"{d}/r02-reader-exploiter/snapshot.pt"]
    try:
        R.use_fixture(nets)
        assert R.finished_rounds(d, 1) == [nets[0], nets[3]]
        R.pool_for, R.refresh = (lambda *a, **k: ["p.pt"]), lambda: None
        sup = S.Supervisor(dry=True); c1, c2 = sup.round_cmd("Z", 1), sup.round_cmd("Z", 2)
        a = LL.parse(c2[2:])
        assert LL.parse(c1[2:]).init == "seed.pt" and a.init == f"{d}/r01-reader-main/best.pt" and a.pool == ["p.pt"] and a.group_own == [f"{F}/fresh"] and a.out == d
        assert a.trainer[0] == "--hub" and "--cap-loss" in a.trainer
    finally:
        R.pool_for, R.refresh = keep; del R.ISLANDS["Z"]; R.use_fixture(); R._cache["t"] = 0.0


def test_the_loop_and_its_comparison_take_turns_by_iterations():
    import registry as R
    from yomi import supervisor as S
    assert R.next_by_budget(["T", "U"], {"T": 0, "U": 0}) == "U" and R.next_by_budget(["T", "U"], {"T": 0, "U": 4500}) == "T" and R.next_by_budget(["T", "U"], {"T": 5000, "U": 4500}) == "U"
    assert R.next_by_budget(["D", "U"]) is None and R.next_by_budget([]) is None and R.spent("D") is None
    assert R.history_dirs("U") == [f"{F}/exabT", f"{F}/fresh"] and R.history_dirs("T") == [f"{F}/fresh"] and R.history_dirs("E") == []
    assert R.ISLANDS["T"]["apart"] == ("U",) and R.ISLANDS["U"]["apart"] == ("T", "V") and R.ISLANDS["V"]["apart"] == ("U",)
    sup = S.Supervisor(dry=True); sup.next_round = lambda I: 9
    keep = R.spent; R.spent = lambda I: {"T": 60500, "U": 10**9, "W": 10**9, "X": 10**9}.get(I)
    try:
        assert sup.candidates(["T", "U", "W", "X", "D"]) == ["U", "W", "X", "D"], "T's iterations are used up"
        sup.next_round = lambda I: 10**6
        assert sup.candidates(["T", "U", "W", "X"]) == ["U", "W", "X"], "the loops have no last round and no limit of iterations (Cale, 2026-12-31)"
    finally:
        R.spent = keep


def test_the_loop_islands_pool_and_iterations_come_from_the_parents():
    import registry as R
    from yomi import supervisor as S
    d, t, u = f"{F}/fresh", f"{F}/exabT", f"{F}/exabU"
    nets = [f"{d}/r48-reader-main/best.pt", f"{t}/r08-reader-main/best.pt", f"{t}/r08-reader-exploiter/snapshot.pt", f"{t}/r09-reader-main/best.pt", f"{u}/r01-reader-main/best.pt"]
    keep = R.sealed_paths, R.guests, R.refresh; R.sealed_paths, R.guests, R.refresh = (lambda: set()), (lambda *a, **k: []), (lambda: None)
    R.use_fixture(nets, state={"exabT/reader-exploiter": 1})
    try:
        p = R.pool_for("U", 2, elite=False)
        assert set(nets) - set(p) == {nets[3]}, "T's rounds after the fork stay out"
        sup = S.Supervisor(dry=True); a = LL.parse(sup.round_cmd("U", 1)[2:])
        assert a.init == nets[1] and a.group_own == [t, d] and a.out == u
        assert "--group-own" in sup.round_cmd("T", 9) and "loop_league" not in sup.round_cmd("T", 9)[1]
    finally:
        R.sealed_paths, R.guests, R.refresh = keep; R.use_fixture(); R._cache["t"] = 0.0


def test_the_row_is_the_characters_the_exploiter_does_best_against():
    r = [(12, 0.2), (3, 0.1), (5, 0.05), (7, 0.0), (9, -0.1)]
    assert LL.pick_row(r, 2) == [12, 3] and LL.pick_row(r, 5) == [12, 3, 5], "none it does no better against than the main itself"
    assert LL.pick_row([(4, -0.01), (2, -0.2)], 5) == [4], "but always one"
    assert LL.pick_row([(9, 0.2), (4, -0.01), (2, 0.1)], 2) == [9, 2], "the next one up to n"


def test_the_row_takes_characters_never_attacked_first():
    r = [(12, 0.2), (3, 0.1), (5, 0.05), (7, 0.0), (9, -0.1)]
    assert LL.pick_row(r, 2, {12, 3, 5}) == [7, 9], "also those it does no better against than the main itself"
    assert LL.pick_row(r, 3, {12, 3, 5, 7}) == [9, 12, 3] and LL.pick_row(r, 2, set()) == [12, 3], "the weakest first, and the usual choice fills the row"
    assert LL.pick_row(r, 5, {12, 3, 5, 7, 9}) == LL.pick_row(r, 5) == [12, 3, 5], "once all were attacked it is the usual choice"


def test_a_covering_row_in_the_loop(tmp_path):
    old = LL.char_names, LL.weakest, LL.ROW, LL.add_random
    LL.char_names = lambda: ["Aa", "Bb", "Cc", "Dd"]; LL.ROW = 2; LL.add_random = lambda row, chars, seed: (row, None)
    LL.weakest = lambda t, nets, chars, seed: [(c, 0.1 * c) for c in sorted(chars, reverse=True)]
    pick = LL.pick_row; LL.pick_row = lambda rates, n=2, seen=None: pick(rates, n, seen)
    try:
        for extra, want in ((["--cover"], [None, 3, 2, None, 1, 0, None, 3, 2]), ([], [None, 3, 2, None, 3, 2, None, 3, 2])):
            me = lo = Loop(tmp_path / f"c{len(extra)}", lambda p, t, c=None: 0.3 if me.calls[-1][0].endswith("reader-main") else 0.6, ["--char-exploiters", "all", *extra]); os.makedirs(lo.tmp); seen = []
            for rnd in range(1, 10):
                n, a = lo.turn(rnd); seen.append(int(a[a.index("--opp-char") + 1]) if "--opp-char" in a else None)
                while not n.endswith("main"): n, a = lo.turn(rnd)
            assert seen == want, (extra, seen)
    finally:
        LL.char_names, LL.weakest, LL.ROW, LL.add_random = old; LL.pick_row = pick


def test_one_character_of_the_row_is_drawn_at_random():
    row, chars = [12, 3, 5], list(range(22)); got = [LL.add_random(row, chars, s) for s in range(400)]
    assert all(len(r) == 4 and [c for c in r if c != x] == row and x not in row for r, x in got), "one more, the others in their order"
    assert {x for _, x in got} == set(chars) - set(row) and {r.index(x) for r, x in got} == {0, 1, 2, 3}, "any character, at any place"
    assert LL.add_random(row, chars, 7) == LL.add_random(row, chars, 7) and LL.add_random([0, 1], [0, 1], 7) == ([0, 1], None)


def test_the_whole_main_then_a_row_of_characters(tmp_path):
    old = LL.char_names, LL.weakest, LL.ROW, LL.add_random; judged = []
    LL.add_random = lambda row, chars, seed: ([row[0], 0, *row[1:]], 0)   # 0 is the only one the row leaves out
    LL.char_names = lambda: ["Aa", "Bb", "Cc", "Dd"]
    def weakest(t, nets, chars, seed):
        judged.append([p.replace("\\", "/") for p in nets]); return [(c, 0.1 * c) for c in sorted(chars, reverse=True)]
    LL.weakest = weakest
    try:
        level = {"win": 0.6}   # the exploiter always wins after its turn, the main always answers
        def beat(p, t, c=None):
            return 0.3 + 0.01 * (c or 0) if me.calls[-1][0].endswith("reader-main") else level["win"]
        me = lo = Loop(tmp_path, beat, ["--char-exploiters", "all"]); oc = lambda a: int(a[a.index("--opp-char") + 1]) if "--opp-char" in a else None
        seen, starts = [], []; snap = lambda n: os.path.exists(tmp_path / "isl" / n / "snapshot.pt")
        for rnd in range(1, 8):
            n, a = lo.turn(rnd); assert "exploiter" in n; seen.append(oc(a)); starts.append(a[1].replace("\\", "/"))
            c, k, last = oc(a), 3 if oc(a) is None else 2, n   # nothing says yet that it has levelled off: one more turn against a character, two against the whole main
            for t in range(2, k + 1):
                assert not snap(last) and lo.state["isl/loop-chars"]["hists"]["level"] == [0.6] * (t - 1)
                n, a = lo.turn(rnd); assert n.endswith(f"exploiter{t}") and a[1].replace("\\", "/") == f"isl/{last}/last.pt" and oc(a) == c; last = n
            assert snap(last) and lo.state["isl/loop-chars"]["hists"]["level"] == []
            n, a = lo.turn(rnd); assert n == f"r{rnd:02d}-reader-main" and "--opp-char" not in a
            if rnd == 2: i = a.index("--own-chars"); assert a[i + 1].replace("\\", "/") == "isl/r02-league-exploiter2/snapshot.pt=3" and abs(lo.logged[-1]["loop_win_after"] - 0.33) < 1e-9
        assert seen == [None, 3, 0, 2, 1, None, 3], "the whole main, the characters it was weakest with in a row, the whole main again"
        g = "isl/r01-league-exploiter3/last.pt"; assert starts[1:6] == [g] * 5 and judged == [[g], ["isl/r06-league-exploiter3/last.pt"]], "every run of the row starts from the general exploiter, which also names the characters"
        st = lo.state["isl/loop-chars"]; assert st["hist"] == [-1, 3, 0, 2, 1, -1, 3] and st["hists"] == {"queue": [0, 2, 1], "level": [], "random": [0, 0]} and st["cont"].replace("\\", "/") == "isl/r06-league-exploiter3/last.pt"
        level["win"] = 0.4; n, a = lo.turn(8); assert oc(a) == 0
        n, a = lo.turn(8); assert "exploiter" in n and oc(a) == 0 and a[1].replace("\\", "/") == "isl/r08-reader-exploiter/last.pt", "it goes on with the same character until it wins"
        lo.extra = []; n, a = lo.turn(8); assert "exploiter" in n and oc(a) is None, "switched off again"
    finally:
        LL.char_names, LL.weakest, LL.ROW, LL.add_random = old


def together(tmp, row, beat, n=3):
    """A loop that attacks n characters at once; the row the general exploiter names is `row`. Returns it, a turn that gives (stage, attacked character), and what puts the module back."""
    old = LL.char_names, LL.weakest, LL.add_random
    LL.char_names, LL.weakest, LL.add_random = (lambda: ["Aa", "Bb", "Cc", "Dd", "Ee"]), (lambda t, nets, chars, seed: [(c, 0.1) for c in row]), (lambda row, chars, seed: (row, None))
    lo = Loop(tmp, beat, ["--char-exploiters", "all", "--together", str(n)])
    def turn(rnd):
        name, a = lo.turn(rnd); return name, int(a[a.index("--opp-char") + 1]) if "--opp-char" in a else None, a
    def back(): LL.char_names, LL.weakest, LL.add_random = old
    return lo, turn, back


def focus_of(a):
    """The nets in focus of a main's stage."""
    return [x.replace("\\", "/") for x in a[a.index("--focus") + 1:a.index("--focus-share")]] if "--focus" in a else []


def test_the_main_trains_against_several_exploiters_at_once(tmp_path):
    left = {}   # what each character's exploiter still wins after a turn of the main
    lo, turn, back = together(tmp_path, [3, 0, 2, 1], lambda p, t, c=None: left.get(c, 0.3) if lo.calls[-1][0].endswith("reader-main") else 0.6)
    try:
        for _ in range(3): assert turn(1)[1] is None
        n, c, a = turn(1); assert n == "r01-reader-main" and not focus_of(a), "the exploiter of the whole main is met as before"
        seen = [turn(2)[:2] for _ in range(6)]; assert [c for _, c in seen] == [3, 3, 0, 0, 2, 2] and all("exploiter" in n for n, _ in seen), "three in a row, each until it has levelled off"
        left.update({3: 0.55, 0: 0.4, 2: 0.52}); n, c, a = turn(2); f = focus_of(a)
        assert n == "r02-reader-main" and f == [f"isl/r02-league-exploiter{k}/snapshot.pt" for k in (2, 4, 6)] and a[a.index("--focus-share") + 1] == "0.3" and set(f) <= {x.replace("\\", "/") for x in a}
        own = a[a.index("--own-chars") + 1:a.index("--focus")]; assert sorted(x[-1] for x in own) == ["0", "2", "3"] and all(x.replace("\\", "/")[:-2] in f for x in own)
        st = lo.state["isl/loop-turns"]; assert st["win_rate"] == 0.55 and abs(st["hist"][-1] - 0.57) < 1e-9 and "exploiter2" in st["cont"] and abs(lo.logged[-1]["loop_win_before"] - 0.6) < 1e-9
        left.update({3: 0.45, 0: 0.51, 2: 0.4}); n, c, a = turn(3); assert n == "r03-reader-main" and focus_of(a) == [f[0], f[2]], "the one that wins under 0.45 leaves its share to the others"
        assert set(f) <= {x.replace("\\", "/") for x in a[a.index("--pool"):]} and len(a[a.index("--own-chars") + 1:a.index("--focus")]) == 3, "it stays in the pool, with its character"
        left.update({0: 0.49}); n, c, a = turn(4); assert n == "r04-reader-main" and focus_of(a) == f[:2], "one that wins half again is back, one at 0.45 has not left"
        assert [turn(5)[1] for _ in range(2)] == [1, 1]; n, c, a = turn(5); assert n == "r05-reader-main" and len(focus_of(a)) == 1, "the row has only one left"
        assert turn(6)[1] is None, "then the whole main again"
    finally:
        back()


def test_cycles_over_the_whole_cast(tmp_path):
    left = {}; won = {0: 0.7, 1: 0.6, 2: 0.44, 3: 0.55, 4: 0.8}   # Cc's exploiter never gets to half
    lo, turn, back = together(tmp_path, [3], lambda p, t, c=None: 0.6 if c is None else left.get(c, 0.3) if lo.calls[-1][0].endswith("reader-main") else won[c], n="all")
    old, LL.self_rates = LL.self_rates, lambda t, chars, seed: {c: 0.5 for c in chars}
    try:
        lo.extra[lo.extra.index("all", 3) - 1:] = []   # a loop in the old way first: its exploiter of the whole main is in play
        assert turn(1)[1] is None and "isl/loop-group" not in lo.state
        lo.extra += ["--together", "all"]
        seen = [turn(1) for _ in range(10)]; assert [c for _, c, _ in seen] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], "every character, each until it has levelled off, also one that wins less than half"
        assert lo.state["isl/loop-group"]["hists"]["cycle"] == [1]
        left.update({0: 0.6, 1: 0.5, 2: 0.3, 3: 0.44, 4: 0.7}); n, c, a = turn(1); f = focus_of(a); assert n == "r01-reader-main" and len(f) == 4, "the one under 0.45 has no part"
        w = [float(x) for x in a[a.index("--focus-weights") + 1:a.index("--pool")]]; assert all(abs(x - y / 0.65) < 1e-4 for x, y in zip(w, [0.2, 0.1, 0.05, 0.3]))
        m = lo.state["isl/loop-map"]["hists"]; assert m["1"] == [won[c] for c in range(5)] and m["1 self"] == [0.5] * 5 and m["1 after"] == [0.6, 0.5, 0.3, 0.44, 0.7]
        n, c, a = turn(2); assert n == "r02-reader-main" and len(focus_of(a)) == 3, "the map is drawn once, the main goes on"
        left.update({0: 0.5, 4: 0.49}); assert turn(3)[0] == "r03-reader-main"
        n, c, a = turn(4); assert (n, c) == ("r04-reader-exploiter", 0) and lo.state["isl/loop-group"]["hists"]["cycle"] == [2], "none wins more than half: the next cycle"
        assert lo.state["isl/loop-map"]["hists"]["1"] == [won[c] for c in range(5)]
    finally:
        LL.self_rates = old; back()


def test_a_hole_is_what_the_exploiter_wins_more_than_the_main_itself(tmp_path):
    own = {0: 0.62, 1: 0.5, 2: 0.36, 3: 0.5, 4: 0.5}; left = {0: 0.64, 1: 0.6, 2: 0.46, 3: 0.44, 4: 0.5}   # Aa is weak by itself, Cc strong
    lo, turn, back = together(tmp_path, [3], lambda p, t, c=None: 0.6 if c is None else left[c], n="all"); old, LL.self_rates = LL.self_rates, lambda t, chars, seed: {c: own[c] for c in chars}
    try:
        for _ in range(10): turn(1)
        n, c, a = turn(1); w = [float(x) for x in a[a.index("--focus-weights") + 1:a.index("--pool")]]
        assert n == "r01-reader-main" and a[a.index("--focus-slots") + 1] == str(LL.SLOTS) and len(focus_of(a)) == 4 and all(abs(x - y / 0.24) < 1e-4 for x, y in zip(w, [0.02, 0.1, 0.1, 0.02])), "Cc's 0.46 is a hole of 0.1, Aa's 0.64 hardly one"
        assert lo.state["isl/loop-group"]["hists"]["own"] == list(own.values()) and lo.state["isl/loop-map"]["hists"]["1 after self"] == list(own.values())
        own[0] = 0.55; left.update({0: 0.55, 1: 0.5, 2: 0.36, 3: 0.44, 4: 0.5}); assert turn(2)[0] == "r02-reader-main"
        assert turn(3)[:2] == ("r03-reader-exploiter", 0), "none wins more than the main itself: the next cycle, though Aa's wins 0.55"
    finally:
        LL.self_rates = old; back()


def test_a_cycle_ends_when_the_main_gets_no_further(tmp_path):
    from loop_rule import cast_done, focus_weights
    assert cast_done([0.5, 0.3], [0.5]) and not cast_done([0.7], [0.9, 0.8]) and not cast_done([0.7], [1.5, 1.4, 1.38, 1.36]) and cast_done([0.7], [1.5, 1.44, 1.43, 1.42])
    w = focus_weights(dict(a=0.75, b=0.55, c=0.47)); assert abs(w["a"] / w["b"] - 5) < 1e-9 and abs(sum(w.values()) - 1) < 1e-9 and abs(w["c"] / w["b"] - 0.4) < 1e-9


def test_an_exploiter_goes_on_from_its_loops_last_one_against_that_character(tmp_path):
    d = [str(tmp_path / x).replace("\\", "/") for x in ("r09-reader-exploiter", "r10-reader-exploiter", "r10-league-exploiter12", "r10-league-exploiter3", "r99-league-exploiter2")]
    for x in d[:4]: os.makedirs(x); open(x + "/last.pt", "w").write("x")
    assert LL.last_against(4, dict.fromkeys(d, 4)) == d[2] + "/last.pt" and LL.last_against(4, {d[0]: 4, d[1]: 3}) == d[0] + "/last.pt" and LL.last_against(5, {d[0]: 4}) is None


def test_attacking_together_starts_with_the_exploiter_in_play_and_can_be_switched_off(tmp_path):
    lo, turn, back = together(tmp_path, [3, 0, 2, 1], lambda p, t, c=None: 0.58 if lo.calls[-1][0].endswith("reader-main") else 0.6)
    try:
        on, lo.extra = lo.extra, lo.extra[:2]
        for _ in range(4): turn(1)
        lo.state["isl/loop-turns"].update(win_rate=0.4, hist=[0.4]); assert [turn(2)[1] for _ in range(2)] == [3, 3]; n, c, a = turn(2); assert n == "r02-reader-main" and not focus_of(a)
        lo.extra = on; assert [turn(3)[1] for _ in range(4)] == [0, 0, 2, 2]; n, c, a = turn(3)
        assert n == "r03-reader-main" and focus_of(a) == ["isl/r02-league-exploiter2/snapshot.pt", "isl/r03-league-exploiter2/snapshot.pt", "isl/r03-league-exploiter4/snapshot.pt"]
        lo.extra = on[:2]; n, c, a = turn(4); assert n == "r04-reader-main" and not focus_of(a) and not lo.state["isl/loop-group"]["snaps"]
    finally:
        back()


def test_an_exploiter_that_never_wins_does_not_hold_up_the_others(tmp_path):
    lo, turn, back = together(tmp_path, [3, 0], lambda p, t, c=None: 0.3 if lo.calls[-1][0].endswith("reader-main") else 0.4 if c == 0 else 0.6, n=2)
    try:
        for _ in range(4): turn(1)
        assert [turn(2)[1] for _ in range(2)] == [3, 3]; seen = []
        while len(seen) < 12:
            n, c, a = turn(2); seen.append(c)
            if n.endswith("main"): break
        assert seen[:-1] == [0] * (len(seen) - 1) and 4 <= len(seen) <= 6 and focus_of(a) == ["isl/r02-league-exploiter2/snapshot.pt"], "the main trains against the one that wins"
    finally:
        back()


def test_one_at_a_time_with_a_fixed_share(tmp_path):
    left = {}
    lo, turn, back = together(tmp_path, [3, 0], lambda p, t, c=None: left.get(c, 0.3) if lo.calls[-1][0].endswith("reader-main") else 0.6, n=1)
    try:
        for _ in range(4): n, c, a = turn(1)
        assert n == "r01-reader-main" and not focus_of(a); left[3] = 0.55
        assert [turn(2)[1] for _ in range(2)] == [3, 3]; f = ["isl/r02-league-exploiter2/snapshot.pt"]
        n, c, a = turn(2); assert n == "r02-reader-main" and focus_of(a) == f and abs(lo.state["isl/loop-turns"]["hist"][-1] - 0.55) < 1e-9
        left[3] = 0.45; n, c, a = turn(3); assert n == "r03-reader-main" and focus_of(a) == f
        assert turn(4)[1] == 0, "beaten: the next character"
    finally:
        back()


def test_other_loops_exploiters_meet_the_character_they_attacked(tmp_path):
    lo = Loop(tmp_path, lambda p, t, c=None: 0.6)
    lo.state["oth/loop-chars"] = {"snaps": {"oth/r02-reader-exploiter": 7.0, "oth/r09-reader-exploiter": 3.0}}
    pool = [f"oth/r0{k}-reader-exploiter/snapshot.pt" for k in (1, 2)] + ["oth/r02-reader-main/best.pt"]
    def own(extra):
        lo.extra = [*extra]; real = LL.parse
        LL.parse = lambda argv=None: (lambda a: (a.pool.extend(pool), a)[1])(real(argv))
        try:
            while True:
                n, a = lo.turn(1)
                if n.endswith("main"): return [x.replace("\\", "/") for x in a[a.index("--own-chars") + 1:a.index("--pool")]] if "--own-chars" in a else []
        finally:
            LL.parse = real
    assert own([]) == [], "off: any character, as before"
    lo.state.pop("isl/loop-turns"); assert own(["--peer-chars"]) == [pool[1] + "=7"], "only the exploiter that attacked one character, and no main"


def test_the_switch_for_the_other_loops_characters():
    import registry as R
    from yomi import supervisor as S
    keep = R.sealed_paths, R.guests, R.refresh; R.sealed_paths, R.guests, R.refresh = (lambda: set()), (lambda *a, **k: []), (lambda: None); R.use_fixture([], stages=[]); real = open
    try:
        for name, flag, text, want in ((n, f, *x) for n, f in (("PEERCHARS", "peer_chars"), ("COVER", "cover")) for x in (("UWX", True), ("UW", False), (None, False))):
            def fake(p, *a, **k):
                import io
                if str(p).endswith("/CHAREXP"): return io.StringIO("UWX all")
                if str(p).endswith(f"/{name}"):
                    if text is None: raise FileNotFoundError(p)
                    return io.StringIO(text)
                return real(p, *a, **k)
            S.open = fake; a = LL.parse(S.Supervisor(dry=True).round_cmd("X", 1)[2:]); assert getattr(a, flag) == want and a.trainer[0] == "--hub", text
    finally:
        del S.open; R.sealed_paths, R.guests, R.refresh = keep; R.use_fixture(); R._cache["t"] = 0.0


def test_the_switch_for_attacking_together():
    import registry as R
    from yomi import supervisor as S
    keep = R.sealed_paths, R.guests, R.refresh; R.sealed_paths, R.guests, R.refresh = (lambda: set()), (lambda *a, **k: []), (lambda: None); R.use_fixture([], stages=[]); real = open
    try:
        for text, want in (("X 4 0.3", 4), ("W 1 0.3\nX 4 0.3\n", 4), ("X 1 0.3", 1), ("W 4 0.3", 0), ("X", 0), (None, 0)):
            def fake(p, *a, **k):
                import io
                if str(p).endswith("/CHAREXP"): return io.StringIO("UWX all")
                if str(p).endswith("/TOGETHER"):
                    if text is None: raise FileNotFoundError(p)
                    return io.StringIO(text)
                return real(p, *a, **k)
            S.open = fake; a = LL.parse(S.Supervisor(dry=True).round_cmd("X", 1)[2:]); assert a.together == want and a.char_exploiters == ["all"] and a.trainer[0] == "--hub", text
    finally:
        del S.open; R.sealed_paths, R.guests, R.refresh = keep; R.use_fixture(); R._cache["t"] = 0.0


def test_the_exploiter_of_the_whole_main_trains_until_it_levels_off(tmp_path):
    old = LL.char_names; LL.char_names = lambda: ["Aa", "Bb"]
    try:
        for gains, turns in (([0.45, 0.51, 0.55, 0.56, 0.565, 0.5], 5), ([0.6 + 0.02 * k for k in range(20)], LL.MAX_TURNS), ([0.45, 0.455, 0.46, 0.55, 0.552, 0.553, 0.5], 6)):
            lo = Loop(tmp_path / str(turns), lambda p, t, c=None: gains[len(lo.calls) - 1], ["--char-exploiters", "all"]); os.makedirs(lo.tmp)
            names = [lo.turn(1)[0] for _ in range(turns)]; assert all("exploiter" in n for n in names) and lo.state["isl/loop-turns"]["win_rate"] == gains[turns - 1]
            assert [n for n in names if os.path.exists(os.path.join(lo.tmp, "isl", n, "snapshot.pt"))] == names[-1:], "only the last one joins the pool"
            n, a = lo.turn(1); assert n == "r01-reader-main" and any(x.replace("\\", "/") == f"isl/{names[-1]}/snapshot.pt" for x in a)
    finally:
        LL.char_names = old


def test_a_weak_character_is_not_the_nets_weakness():
    """Character 1 loses more often, but it does so against the target itself too; character 0 loses more to the exploiter than the target's own play explains."""
    import types
    win = {(0, "t"): 0.4, (0, "x"): 0.6, (1, "t"): 0.7, (1, "x"): 0.75}
    class Hub:
        def play(self, me, matches):
            return [[dict(winner=1 - s if k < win[int(f.split()[1]), p[0]] * n else s) for k in range(n)] for p, s, n, _, f in matches]
        def close(self): pass
    old = sys.modules.get("hub_eval"); sys.modules["hub_eval"] = types.SimpleNamespace(HubEval=Hub)
    try:
        r = LL.weakest("t", ["x"], [0, 1], 1); assert [c for c, _ in r] == [0, 1] and abs(r[0][1] - 0.2) < 0.01 and abs(r[1][1] - 0.05) < 0.01
    finally:
        if old: sys.modules["hub_eval"] = old
        else: del sys.modules["hub_eval"]


def test_loops_that_train_with_each_other():
    """Peers (Cale 2026-12-26): only while one of them is switched on; their newest main and the one four rounds back are the strong nets, their exploiters are in the pool."""
    import registry as R
    from yomi import supervisor as S
    u, w, x = (f"{F}/exab{i}" for i in "UWX")
    nets = [f"{w}/r{r:02d}-reader-main/{n}.pt" for r in range(1, 7) for n in ("best", "last")] + [f"{w}/r03-reader-exploiter/snapshot.pt", f"{w}/r04-reader-exploiter/last.pt"]
    keep = R.sealed_paths, R.guests, R.refresh, R.active_islands; R.sealed_paths, R.guests, R.refresh = (lambda: set()), (lambda *a, **k: []), (lambda: None)
    R.use_fixture(nets, stages=sorted({n.rsplit("/", 1)[0] for n in nets}))
    try:
        R.active_islands = lambda default=(): ["U", "V"]
        assert R.peers("U") == () and R.peer_mains("U") == [] and not set(nets) & set(R.pool_for("U", 28, elite=False)), "off: U trains as before"
        R.active_islands = lambda default=(): ["U", "W", "X"]
        assert R.peer_mains("U") == [f"{w}/r06-reader-main/best.pt", f"{w}/r02-reader-main/best.pt", R.ISLANDS["X"]["seed"]] and R.peers("T") == ()
        p = R.pool_for("U", 28); assert nets[-2] in p and nets[-1] not in p
        a = LL.parse(S.Supervisor(dry=True).round_cmd("X", 1)[2:]); assert a.init == R.ISLANDS["X"]["seed"] and a.group_own == [f"{F}/zero"] and nets[-2] in a.pool and a.trainer[a.trainer.index("--oracle-from") + 1] == "2521"
        assert R.next_by_budget(["U", "W", "X"], {"U": 17500, "W": 17000, "X": 17600}) == "W"
    finally:
        R.sealed_paths, R.guests, R.refresh, R.active_islands = keep; R.use_fixture(); R._cache["t"] = 0.0


def test_the_switch_for_shorter_turns_against_one_character():
    import registry as R
    from yomi import supervisor as S
    keep = R.sealed_paths, R.guests, R.refresh; R.sealed_paths, R.guests, R.refresh = (lambda: set()), (lambda *a, **k: []), (lambda: None); R.use_fixture([], stages=[]); real = open
    try:
        for text, want in (("W 200", 0), ("W 300\nX 200\n", 200), ("X", 0), (None, 0)):
            def fake(p, *a, **k):
                import io
                if str(p).endswith("/CHAREXP"): return io.StringIO("UWX all")
                if str(p).endswith("/CHARTURN"):
                    if text is None: raise FileNotFoundError(p)
                    return io.StringIO(text)
                return real(p, *a, **k)
            S.open = fake; a = LL.parse(S.Supervisor(dry=True).round_cmd("X", 1)[2:]); assert a.char_turn_iters == want and a.turn_iters == 500 and a.trainer[0] == "--hub", text
    finally:
        del S.open; R.sealed_paths, R.guests, R.refresh = keep; R.use_fixture(); R._cache["t"] = 0.0


def test_only_the_turns_against_one_character_are_shorter(tmp_path):
    old = LL.char_names, LL.weakest, LL.queue_look; LL.char_names, LL.weakest, LL.queue_look = (lambda: ["Aa", "Bb"]), (lambda *a: [(0, 0.1), (1, -0.1)]), (lambda *a: None)
    try:
        lo = Loop(tmp_path, lambda p, t, c=None: 0.3 if t != "m/r00-reader-main/best.pt" else 0.6, ["--char-exploiters", "all", "--char-turn-iters", "200"])
        seen = []
        for r in (1, 1, 1, 1, 2, 2, 2):
            n, a = lo.turn(r if lo.main.startswith("m/") else 2); seen.append((n.endswith("reader-main"), "--opp-char" in a, a[a.index("--iters") + 1]))
        assert (False, True, "200") in seen and (False, False, "500") in seen and (True, False, "500") in seen, seen
        assert all(i == ("200" if c else "500") for _, c, i in seen), seen
    finally:
        LL.char_names, LL.weakest, LL.queue_look = old


def test_a_short_run_that_still_gains_goes_on_for_as_many_iterations_as_a_long_one(tmp_path):
    from loop_rule import CHAR_LEVEL, char_rule
    assert char_rule(500) == char_rule(500, 500) == CHAR_LEVEL and char_rule(500, 200) == (1, 0.03, 10) and char_rule(500, 1000)[2] == 4
    old = LL.char_names, LL.weakest, LL.queue_look; LL.char_names, LL.weakest, LL.queue_look = (lambda: ["Aa", "Bb"]), (lambda *a: [(0, 0.1), (1, -0.1)]), (lambda *a: None)
    try:
        for k, (extra, most) in enumerate(((["--char-turn-iters", "200"], 10), ([], 4))):
            run = []

            def rate(p, target, c=None):   # the main always recovers; an exploiter of one character gains 0.04 a turn, one of the whole main nothing
                return 0.3 if lo.calls[-1][0].endswith("reader-main") else 0.6 if c is None else 0.52 + 0.04 * len(run)
            os.makedirs(tmp_path / str(k)); lo = Loop(tmp_path / str(k), rate, ["--char-exploiters", "all", *extra]); r = 1
            for _ in range(40):
                n, a = lo.turn(r)
                if "--opp-char" in a: run.append(a[a.index("--opp-char") + 1])
                elif run: break   # the main's turn after the run
                r += n.endswith("reader-main")
            assert len(run) == most and len(set(run)) == 1 and n.endswith("reader-main"), (run, most)
    finally:
        LL.char_names, LL.weakest, LL.queue_look = old
