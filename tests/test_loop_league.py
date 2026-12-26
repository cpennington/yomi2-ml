"""python/loop_league.py: the alternating loop, turn by turn, with the trainer and the games replaced."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import loop_league as LL

F = "data/full"


def test_starts_are_the_best_of_different_families():
    e25, e20, f, d, x = f"{F}/seedE/r25-reader-main/best.pt", f"{F}/seedE/r20-reader-main/best.pt", f"{F}/zero/r27-reader-main/best.pt", f"{F}/fresh/r40-reader-main/best.pt", f"{F}/fresh/r49-reader-exploiter/snapshot.pt"
    assert LL.pick_starts({e25: 0.50, e20: 0.49, f: 0.44, x: 0.42}, 2) == [e25, f]
    assert LL.pick_starts({e25: 0.50, e20: 0.49}, 2) == [e25, e20]
    c = LL.candidates([e25, d], [x, f, e20], e25, own=[f"{F}/fresh"])
    assert c == [x], "not the target, not the lineage's own mains, no main that is only in the pool"
    assert LL.family(x) == "D-exploiter" and LL.family(d) == "D"


def test_whose_turn():
    from loop_rule import turn
    assert turn(None, []) == "new" and turn(0.62, [0.62]) == "main" and turn(0.49, [0.49]) == "exploiter" and turn(0.5, [0.5]) == "main"
    assert turn(0.60, [0.66, 0.64, 0.62, 0.60]) == "main", "the main is getting somewhere"
    assert turn(0.65, [0.66, 0.655, 0.65]) == "main" and turn(0.65, [0.66, 0.66, 0.655, 0.65]) == "new", "stuck only after three turns"
    assert turn(0.47, [0.40, 0.42, 0.45, 0.47]) == "exploiter" and turn(0.41, [0.40, 0.42, 0.41, 0.41]) == "new"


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
    assert open(tmp_path / "isl" / n3 / "best.pt").read() == "ema.pt" and open(tmp_path / "isl" / n3 / "best-raw.pt").read() == "best.pt"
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
    assert R.ISLANDS["T"]["budget"][1] == R.ISLANDS["U"]["budget"][1] and R.ISLANDS["T"]["apart"] == ("U",) and R.ISLANDS["U"]["apart"] == ("T", "V") and R.ISLANDS["V"]["apart"] == ("U",)
    sup = S.Supervisor(dry=True); sup.next_round = lambda I: 9
    keep = R.spent; R.spent = lambda I: {"T": 23000, "U": 60500}.get(I)
    try:
        assert sup.candidates(["T", "U", "D"]) == ["T", "D"]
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


def test_the_character_attacked_next_is_the_weakest_that_was_not_attacked_lately():
    r = [(12, 0.7), (3, 0.6), (5, 0.55), (7, 0.5), (9, 0.4)]
    assert LL.pick_char(r, []) == 12 and LL.pick_char(r, [12]) == 3 and LL.pick_char(r, [12, 3]) == 5 and LL.pick_char(r, [12, 3, 5]) == 12
    assert LL.pick_char([(4, 0.5)], [4]) == 4


def test_single_character_exploiters(tmp_path, monkeypatch=None):
    old = LL.char_names, LL.weakest; LL.char_names = lambda: ["Aa", "Bb", "Cc", "Dd"]; LL.weakest = lambda t, nets, chars, seed: [(c, 0.1 * c) for c in sorted(chars, reverse=True)]
    try:
        gen = {"win": 0.4}; wins = {"r01-reader-exploiter": 0.45, "r01-league-exploiter2": 0.60}
        def beat(p, t, c=None):
            f = p.replace("\\", "/").split("/")[1]
            if c is None: return gen["win"]
            if "r01-reader-main" in t: return 0.3 + 0.01 * c
            return wins.get(f, 0.4 + 0.01 * c)
        lo = Loop(tmp_path, beat, ["--char-exploiters", "Bb", "Dd"]); oc = lambda a: a[a.index("--opp-char") + 1]
        n1, a1 = lo.turn(1); assert n1 == "r01-reader-exploiter" and oc(a1) == "1", "no exploiter to judge by yet: the first named"
        n2, a2 = lo.turn(1); assert n2 == "r01-league-exploiter2" and oc(a2) == "1", "it goes on with the same character until the main trains"
        n3, a3 = lo.turn(1); assert n3 == "r01-reader-main" and "--opp-char" not in a3
        i = a3.index("--own-chars"); assert a3[i + 1].replace("\\", "/") == "isl/r01-league-exploiter2/snapshot.pt=1" and a3[i + 2] == "--pool"
        assert abs(lo.logged[-1]["loop_win_after"] - 0.31) < 1e-9, "measured against that character"
        n4, a4 = lo.turn(2); assert n4 == "r02-reader-exploiter" and "--opp-char" not in a4, "then the whole main"
        assert "--opp-char" not in a4 and lo.state["isl/loop-chars"]["hist"] == [1, -1] and lo.state["isl/loop-chars"]["cont"].replace("\\", "/") == "isl/r02-reader-exploiter/last.pt"
        gen["win"] = 0.6; n5, a5 = lo.turn(2); assert "exploiter" in n5 and "--opp-char" not in a5, "the run goes on against the whole main"
        gen["win"] = 0.4; assert lo.turn(2)[0] == "r02-reader-main"
        n6, a6 = lo.turn(3); assert n6 == "r03-reader-exploiter" and oc(a6) == "3", "then the character not attacked yet"
        n7, a7 = lo.turn(3); assert "exploiter" in n7 and oc(a7) == "3"; lo.state["isl/loop-turns"]["round"] = 0
        n8, a8 = lo.turn(4); assert "--opp-char" not in a8 and "/r02-" in a8[1].replace("\\", "/"), "the exploiter of the whole main goes on where it stopped"
        lo.extra = []; n9, a9 = lo.turn(4); assert "exploiter" in n9 and "--opp-char" not in a9, "switched off again"
    finally:
        LL.char_names, LL.weakest = old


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
