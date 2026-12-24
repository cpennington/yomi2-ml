"""python/loop_league.py: one round of the alternating loop, with the trainer and the games replaced."""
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


def test_outcome():
    p = lambda n, w: [dict(step=i, vs_target=w) for i in range(0, n + 1, 10)]
    assert LL.outcome(p(700, 0.62), 0.6, 2000) == (0.62, 700, "goal") or abs(LL.outcome(p(700, 0.62), 0.6, 2000)[0] - 0.62) < 1e-9
    assert LL.outcome(p(1500, 0.52), 0.6, 2000)[1:] == (1500, "stuck") and LL.outcome(p(2000, 0.52), 0.6, 2000)[1:] == (2000, "cap")


def one_round(tmp, wins, rnd=1, monkey=None):
    """Runs a round whose k-th exploiter ends at wins[k]; returns (the stages as (folder, arguments), the logged row)."""
    from yomi import db as yomidb
    calls, logged, state = [], {}, monkey if monkey is not None else {}
    cwd = os.getcwd(); os.chdir(tmp); out, el = "isl", "e.json"
    json.dump({"members": [dict(path=p) for p in ("a/r01-reader-main/best.pt", "b/r01-reader-main/best.pt")]}, open(el, "w"))

    def run(args, o):
        calls.append((os.path.basename(o), args)); os.makedirs(o, exist_ok=True)
        for f in ("last.pt", "best.pt", "ema.pt"):
            open(os.path.join(o, f), "w").write(f)
    n_ex = lambda o: 1 if "reader-exploiter" in o else 2

    def rows(o):
        if "exploiter" in o:
            return [dict(step=i, vs_target=wins[n_ex(o) - 1]) for i in range(0, 910, 10)]
        return [dict(step=800, field_mean=0.7, vs_hard=0.8, loop_open=0, loop_value=0.5, loop_worst=0.51)]
    class Log:
        def __init__(self, *a, **k): pass
        def log(self, step, **row): logged.update(row)
    old = LL.L.run, LL.L.rows, LL.L.RunLog, LL.win_rates, yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit, yomidb.exploit_key
    LL.L.run, LL.L.rows, LL.L.RunLog = run, rows, Log
    LL.win_rates = lambda t, nets, g, s: {p: 0.5 - i / 100 for i, p in enumerate(nets)}
    yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit = (lambda k: state.get(k, {})), (lambda k, v: state.__setitem__(k, v)), (lambda *a: None)
    yomidb.exploit_key = lambda o, n: o + "/" + n
    try:
        LL.main(["--init", "m/r00-reader-main/best.pt", "--round", str(rnd), "--pool", "m/r00-reader-main/best.pt", "--elite-list", el, "--out", out, "--trainer", "--hub", "--cap-loss"])
        assert LL.L.TRAINER_EXTRA == ["--hub", "--cap-loss"]
    finally:
        LL.L.run, LL.L.rows, LL.L.RunLog, LL.win_rates, yomidb.load_exploit, yomidb.save_exploit, yomidb.record_exploit, yomidb.exploit_key = old
        LL.L.TRAINER_EXTRA[:] = ["--hub"]; os.chdir(cwd)
    return calls, logged, os.path.join(str(tmp), out)


def test_a_found_weakness_ends_the_search_and_joins(tmp_path):
    calls, row, out = one_round(tmp_path, [0.62, 0.9])
    assert [c[0] for c in calls] == ["r01-reader-exploiter", "r01-reader-main"] and row["loop_exploit1_end"] == "goal"
    pool = calls[-1][1]; assert os.path.join("isl", "r01-reader-exploiter", "snapshot.pt") in pool
    assert open(os.path.join(out, "r01-reader-main", "best.pt")).read() == "ema.pt" and open(os.path.join(out, "r01-reader-main", "best-raw.pt")).read() == "best.pt"


def test_only_exploiters_that_beat_the_main_join(tmp_path):
    calls, row, out = one_round(tmp_path, [0.47, 0.53])
    assert [c[0] for c in calls] == ["r01-reader-exploiter", "r01-league-exploiter2", "r01-reader-main"]
    assert [calls[k][1][1].split("/")[0] for k in (0, 1)] == ["m", "a"]
    assert row["loop_joined"] == 1 and abs(row["reader_exploit_best"] - 0.53) < 1e-9 and row["loop_main_open"] == 0
    assert not os.path.exists(os.path.join(out, "r01-reader-exploiter", "snapshot.pt"))


def test_a_cut_off_round_keeps_its_starts(tmp_path):
    st = {}; one_round(tmp_path, [0.47, 0.53], monkey=st)
    k = next(iter(st)); st[k]["targets"] = ["z/r01-reader-main/best.pt"]
    calls, _, _ = one_round(tmp_path, [0.47, 0.53], monkey=st)
    assert calls[0][1][1] == "z/r01-reader-main/best.pt" and len(calls) == 2
    calls, _, _ = one_round(tmp_path, [0.47, 0.53], rnd=2, monkey=st)
    assert [c[1][1].split("/")[0] for c in calls[:2]] == ["a", "m"], "even rounds try the other family first"
    assert len(st[k]["snaps"]) == 3, "the unfinished exploiter of the last round may go on"


def test_stage_arguments_are_the_trainers(tmp_path):
    import stream_config
    calls, _, _ = one_round(tmp_path, [0.47, 0.53])
    ex, _, main = [stream_config.parse([*c[1], "--hub", "--out", "x"]) for c in calls]
    assert ex.stop_exploiter == 0.6 and ex.pool_only and ex.field == ["target=m/r00-reader-main/best.pt"] and not ex.stop_main
    assert main.stop_main == 0.5 and main.group_exploiters and abs(sum(float(x.split("=")[1]) for x in main.group_mix.split(",")) - 1) < 1e-9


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
    assert R.ISLANDS["T"]["budget"][1] == R.ISLANDS["U"]["budget"][1] and R.ISLANDS["T"]["apart"] == "U" and R.ISLANDS["U"]["apart"] == "T"
    sup = S.Supervisor(dry=True); sup.next_round = lambda I: 9
    keep = R.spent; R.spent = lambda I: {"T": 23000, "U": 24500}.get(I)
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
