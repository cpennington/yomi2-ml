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
