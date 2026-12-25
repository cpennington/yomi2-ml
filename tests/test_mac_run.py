"""The hand-run Mac jobs (python/mac_run.py, python/mac_import.py): when training waits, what a speed test decides, and which logged rows count."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_waits_on_battery_and_heat():
    import mac_run as M
    ac, bat = "Now drawing from 'AC Power'\n", "Now drawing from 'Battery Power'\n"
    calm = "Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\n"
    assert M.why_wait(ac, calm) is None and M.why_wait("", "") is None
    assert M.why_wait(bat, calm) == "on battery" and M.why_wait(bat, calm, on_battery=True) is None
    assert "warning" in M.why_wait(ac, "Thermal Warning Level = 2\n") and M.why_wait(ac, "Thermal Warning Level = 0\n") is None
    assert "60%" in M.why_wait(ac, "CPU_Speed_Limit = 60\n") and M.why_wait(ac, "CPU_Speed_Limit = 100\n") is None


def test_the_newest_full_speed_test_counts(tmp_path):
    import mac_run as M
    def put(name, quick, failed):
        json.dump({"settings": {"quick": quick}, "result": {"failed_checks": failed, "workers": 12}, "update": {"fp32": 2.0, "bf16": 1.5, "fp32 fused": 1.0}}, open(tmp_path / name, "w"))
    assert M.tested(tmp_path) == (None, None)
    put("speedtest-20270101-000000.json", False, []); put("speedtest-20270103-000000.json", True, [])
    f, r = M.tested(tmp_path)
    assert f.endswith("0101-000000.json") and M.choose(r) == (12, "bf16")
    put("speedtest-20270102-000000.json", False, ["network"])
    assert M.tested(tmp_path) == (None, None), "a newer test that failed wins over an older pass"


def test_a_resumed_runs_repeated_rows_count_once():
    import mac_import as I
    t = "\n".join(json.dumps(o) for o in ({"config": {"a": 1}}, {"step": 0, "x": 0}, {"step": 1, "x": 1}, {"step": 2, "x": 2}, {"step": 1, "x": 5}, {"step": 2, "x": 6}, {"step": 3, "x": 7}))
    rows = I.rows_of(t)
    assert rows[0] == {"config": {"a": 1}} and [(r["step"], r["x"]) for r in rows[1:]] == [(0, 0), (1, 5), (2, 6), (3, 7)]


def test_results_go_to_the_connected_share_once(tmp_path):
    import mac_share as S
    mac, desk = tmp_path / "mac", tmp_path / "share"; (mac / "results").mkdir(parents=True); desk.mkdir()
    (mac / "speedtest-1.json").write_text("{}"); (mac / "results" / "a.zip").write_bytes(b"zip"); (mac / "results" / "b.zip.tmp").write_bytes(b"half")
    assert sorted(S.send(str(mac), str(desk))) == ["a.zip", "speedtest-1.json"]
    assert sorted(os.listdir(desk)) == ["a.zip", "speedtest-1.json"] and S.send(str(mac), str(desk)) == []
    (desk / "a.zip").write_bytes(b"z")   # cut short: sent again
    assert S.send(str(mac), str(desk)) == ["a.zip"] and (desk / "a.zip").read_bytes() == b"zip"
    assert S.send(str(mac), str(tmp_path / "gone")) == [], "a lost connection is no error"


def test_an_update_is_checked_whole_and_leaves_results_alone(tmp_path):
    import mac_package as P, mac_update as U
    pkg, up, mac = (tmp_path / x for x in ("pkg", "up", "mac"))
    for d in (pkg / "python", pkg / "bin", mac / "python", mac / "bin", mac / "results"):
        d.mkdir(parents=True)
    (pkg / "run.sh").write_text("new"); (pkg / "python" / "a.py").write_text("a2"); (pkg / "bin" / "Yomi.Headless").write_text("engine")
    (mac / "run.sh").write_text("old"); (mac / "python" / "a.py").write_text("a1"); (mac / "results" / "x.zip").write_text("mine")
    P.send(str(pkg), str(up))
    (up / "python" / "a.py").write_text("cut")   # damaged on the way: nothing changes
    try:
        U.update(str(mac), str(up)); assert False
    except ValueError:
        pass
    assert (mac / "run.sh").read_text() == "old" and not list(mac.rglob("*.new"))
    P.send(str(pkg), str(up))
    assert sorted(U.update(str(mac), str(up))) == ["bin/Yomi.Headless", "python/a.py", "run.sh"] and (mac / "python" / "a.py").read_text() == "a2"
    (mac / "bin" / "Yomi.Headless").write_text("engine, signed here")
    assert U.update(str(mac), str(up)) == [] and (mac / "results" / "x.zip").read_text() == "mine"
    assert not any(U.allowed(r) for r in ("../x", "/etc/x", "python/../../x", "results/x.zip", ".venv/bin/python", "C:/x", "python\\x", "")) and U.allowed("data/full/vocab.json")


def test_the_profile_adds_up_cpu_time_by_program():
    import mac_profile as F
    a = F.programs("    1   0:10.00 launchd\n   20   1:00.50 Yomi.Headless\n   21  1-02:00:01 Python\n")
    b = F.programs("    1   0:10.00 launchd\n   20   2:00.50 Yomi.Headless\n   21  1-02:00:31 Python\n   30   0:15.00 mds stores\n")
    assert a[21] == ("Python", 93601.0) and F.busiest(a, b, 10) == [("Yomi.Headless", 6.0), ("Python", 3.0), ("mds stores", 1.5)]


def test_a_failed_job_sends_the_end_of_its_log(tmp_path):
    import argparse, time, mac_run as M, mac_share as S
    root, desk = tmp_path / "mac", tmp_path / "share"; (root / "python").mkdir(parents=True); desk.mkdir()
    (root / "python" / "full_stream.py").write_text("raise RuntimeError('boom')")
    old = M.ROOT, M.PAUSE, S.share
    M.ROOT, M.PAUSE, S.share = str(root), str(root / "PAUSE"), lambda: str(desk)
    try:
        M.run_job({"name": "j", "out": "data/full/exp/j", "args": [], "env": {}}, 1, "fp32", time.time() + 60, argparse.Namespace(poll=0.2, on_battery=True, profile=False, profile_minutes=1), None); assert False
    except SystemExit as e:
        assert "boom" in str(e)
    finally:
        M.ROOT, M.PAUSE, S.share = old
    sent = list(desk.glob("error-*.txt")); assert len(sent) == 1 and "RuntimeError: boom" in sent[0].read_text()


def test_tuning_keeps_the_default_unless_another_setting_is_clearly_faster(tmp_path):
    import mac_run as M, mac_tune as T
    s = T.settings(16)
    assert s[0] == (4, 16) and len(s) == len(set(s)) and all(t >= 1 and w >= 2 for t, w in s + T.settings(8))
    assert T.best({(4, 16): [5.0, 5.1, 9.0], (8, 16): [5.05, 5.05, 5.05]}) == (4, 16) and T.best({(4, 16): [5.0], (8, 16): [4.0]}) == (8, 16)
    assert M.tuned(tmp_path) == {}
    (tmp_path / "tune-1.json").write_text('{"best": {"threads": 8, "workers": 12}}')
    assert M.tuned(tmp_path) == {"threads": 8, "workers": 12}


def test_jobs_run_in_the_order_they_were_packed(tmp_path):
    import mac_run as M
    (tmp_path / "jobs").mkdir(); (tmp_path / "results").mkdir()
    for n, o in (("a", 12), ("b", 11), ("c", None), ("d", 10)):
        (tmp_path / "jobs" / (n + ".json")).write_text(json.dumps({"name": n, **({"order": o} if o else {})}))
    (tmp_path / "results" / "d.zip").write_text("")
    assert [j["name"] for j in M.waiting(tmp_path)] == ["c", "b", "a"]
