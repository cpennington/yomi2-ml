"""The hand-run Mac jobs (python/mac_run.py, python/mac_import.py): when training waits, what a speed test decides, and which logged rows count."""
import json, os, sys, time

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
        M.run_job({"name": "j", "iters": 1, "out": "data/full/exp/j", "args": [], "env": {}}, 1, "fp32", time.time() + 60, argparse.Namespace(poll=0.2, on_battery=True, profile=False, profile_minutes=1), None); assert False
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


def test_the_queue_reaches_the_mac_whole_and_in_order(tmp_path):
    import mac_queue as Q, mac_run as M
    desk, share, mac = (str(tmp_path / x) for x in ("desk", "share", "mac")); os.makedirs(share); os.makedirs(mac)
    for n in ("t", "s"):
        os.makedirs(f"{desk}/data/full/{n}"); open(f"{desk}/data/full/{n}/best.pt", "w").write("net " + n)
    t, s = "data/full/t/best.pt", "data/full/s/best.pt"; kw = dict(root=desk, share=share, recipe=["--pool-only"])
    Q.add("one", t, s, "20", "1", **kw); Q.add("two", t, "-", "20", "2", **kw); Q.add("zero", s, "-", "20", "3", first=True, **kw)
    for bad in (("one", t, s, "20", "1"), ("x/../y", t, s, "20", "1"), ("y", "data/full/none.pt", "-", "20", "1"), ("y", "../t.pt", "-", "20", "1")):
        try:
            Q.add(*bad, **kw); assert False, bad
        except SystemExit:
            pass
    M.sync(mac, share); jobs = M.waiting(mac)
    assert [j["name"] for j in jobs] == ["zero", "one", "two"] and all(M.fetch(j, mac, share) for j in jobs)
    open(f"{mac}/{t}", "w").write("another net"); assert not M.fetch(jobs[1], mac, None) and M.fetch(jobs[1], mac, share) and open(f"{mac}/{t}").read() == "net t"
    Q.remove("zero", share); M.sync(mac, None); assert len(M.waiting(mac)) == 3, "without the connection the copy stays"
    M.sync(mac, str(tmp_path / "gone")); assert len(M.waiting(mac)) == 3
    M.sync(mac, share); assert [j["name"] for j in M.waiting(mac)] == ["one", "two"]
    evil = dict(jobs[1], name="evil", out="../../x"); json.dump(evil, open(f"{share}/queue/evil.json", "w"))
    M.sync(mac, share); assert [j["name"] for j in M.waiting(mac)] == ["one", "two"]


def test_watching_takes_a_job_that_comes_later_and_survives_a_failed_one(tmp_path):
    import argparse, threading, time, mac_queue as Q, mac_run as M, mac_share as S
    desk, share, mac = (str(tmp_path / x) for x in ("desk", "share", "mac")); os.makedirs(share); os.makedirs(f"{mac}/python"); os.makedirs(f"{desk}/data/full/t")
    t = "data/full/t/best.pt"; open(f"{desk}/{t}", "w").write("net"); kw = dict(root=desk, share=share)
    open(f"{mac}/python/full_stream.py", "w").write("import sys\nif 'fail' in sys.argv: raise RuntimeError('boom')\nopen(sys.argv[sys.argv.index('--out') + 1] + '/last.pt', 'w').write('x')\n")
    Q.add("bad", t, "-", "20", "1", recipe=["fail"], **kw)
    old = M.ROOT, M.PAUSE, S.share
    M.ROOT, M.PAUSE, S.share = mac, f"{mac}/PAUSE", lambda: share
    a = argparse.Namespace(watch=True, poll=0.1, idle=0.2, on_battery=True, profile=False, profile_minutes=1)
    w = threading.Thread(target=M.work, args=(a, 1, "fp32", time.time() + 6, None)); w.start()
    try:
        time.sleep(1.5); Q.add("good", t, "-", "20", "1", recipe=[], **kw); w.join(20)
    finally:
        M.ROOT, M.PAUSE, S.share = old
    assert not w.is_alive() and os.path.exists(f"{share}/good.zip") and not os.path.exists(f"{share}/bad.zip")
    assert len([f for f in os.listdir(share) if f.startswith("error-")]) == 1, "a failed job is not tried over and over"
    assert "no jobs" in json.load(open(f"{share}/mac-status.json"))["text"]


def test_watching_restarts_for_a_new_version_and_keeps_its_end_time(tmp_path):
    import argparse, time, mac_run as M, mac_share as S
    share, mac = str(tmp_path / "share"), str(tmp_path / "mac"); os.makedirs(f"{share}/update"); os.makedirs(f"{share}/queue"); os.makedirs(mac)
    index = f"{share}/update/files.json"; open(index, "w").write("1"); got = []

    class Restarted(Exception):
        pass

    def execvpe(f, args, env):
        got.append((args, env)); raise Restarted
    old = M.ROOT, M.PAUSE, S.share, os.execvpe, time.sleep, sys.argv
    M.ROOT, M.PAUSE, S.share, os.execvpe, sys.argv = mac, f"{mac}/PAUSE", lambda: share, execvpe, ["mac_run.py", "--watch", "--profile", "--hours", "9"]
    time.sleep = lambda s: open(index, "w").write("2")   # the new version arrives during the first wait
    os.environ["YOMI_NO_UPDATE"] = "1"; end = time.time() + 60
    try:
        M.work(argparse.Namespace(watch=True, poll=1, idle=1, on_battery=True), 1, "fp32", end, None); assert False
    except Restarted:
        pass
    finally:
        M.ROOT, M.PAUSE, S.share, os.execvpe, time.sleep, sys.argv = old; del os.environ["YOMI_NO_UPDATE"]
    (args, env), = got
    assert args[2:] == ["watch", "--hours", "9"] and "YOMI_NO_UPDATE" not in env and float(env["YOMI_UNTIL"]) == end


def test_the_address_of_the_connected_folder_never_holds_a_password():
    import mac_share as S
    out = "/dev/disk3s1 on / (apfs, local)\n//ann:pw@desk.local/other on /Volumes/other (smbfs, nodev)\n//PC;ann@10.0.0.2/mac-results on /Volumes/mac-results-1 (smbfs, nodev, mounted by ann)\n"
    assert S.address(out, "/Volumes/mac-results-1") == "smb://PC;ann@10.0.0.2/mac-results"
    assert S.address(out, "/Volumes/other") == "smb://ann@desk.local/other" and S.address(out, "/Volumes/mac-results") is None and S.address(out, "/") is None


def test_a_lost_connection_is_made_again_without_a_pile_of_windows(tmp_path):
    import types, mac_share as S
    root = str(tmp_path); here, asked, up, now = [None], [], [True], [1000.0]
    old = S.share, S.sys, S.answers, S.mount, S.time, dict(S._tries), os.environ.pop("YOMI_SHARE", None)
    S.share, S.sys, S.answers = lambda: here[0], types.SimpleNamespace(platform="darwin"), lambda url: up[0]
    S.mount = lambda url: asked.append(url) or "macOS error -1"; S.time = types.SimpleNamespace(time=lambda: now[0], strftime=lambda f: "")
    try:
        assert S.connect(root) is None and not asked, "never connected before: nothing to go by"
        open(f"{root}/.share", "w").write("smb://ann@desk/mac-results")
        up[0] = False; assert S.connect(root) is None and S.connect(root, by_hand=True) is None and not asked, "a desktop that is off is left alone"
        up[0] = None; S.connect(root); assert not asked, "cannot tell whether it is on: only by hand"
        up[0] = True
        for _ in range(2000):   # a watch asks once a minute
            S.connect(root); now[0] += 60
        assert len(asked) == 3, "failed tries stop"
        S.connect(root, by_hand=True); assert len(asked) == 4
        S.mount = lambda url: here.__setitem__(0, "/Volumes/mac-results")
        assert S.connect(root, by_hand=True) == "/Volumes/mac-results"
        S.share = lambda: None; S.mount = lambda url: asked.append(url)
        S.connect(root); assert len(asked) == 5, "after a connection that worked, a watch may try again"
    finally:
        S.share, S.sys, S.answers, S.mount, S.time, tries, env = old; S._tries.update(tries)
        if env is not None:
            os.environ["YOMI_SHARE"] = env


def test_a_folder_that_hangs_does_not_hold_up_the_watch(tmp_path):
    import threading, time, types, mac_share as S
    free = threading.Event(); asked = []; old = S.os, S.sys, S.mount, os.environ.get("YOMI_SHARE")
    os.environ["YOMI_SHARE"] = str(tmp_path)
    S.os = types.SimpleNamespace(environ=os.environ, path=types.SimpleNamespace(isdir=lambda d: free.wait(30), join=os.path.join))
    try:
        began = time.time()
        assert S.share(wait=0.2) is None and S.stuck() and S.share() is None and time.time() - began < 5
        del os.environ["YOMI_SHARE"]; S.sys, S.mount = types.SimpleNamespace(platform="darwin"), asked.append
        assert S.connect(str(tmp_path)) is None and not asked, "macOS still holds the old connection"
        os.environ["YOMI_SHARE"] = str(tmp_path); free.set(); S._look["t"].join(5)
        assert S.share() == str(tmp_path), "it answers again"
    finally:
        free.set(); S.os, S.sys, S.mount, env = old; os.environ.pop("YOMI_SHARE", None)
        if env is not None:
            os.environ["YOMI_SHARE"] = env


def test_the_status_line_connects_again_during_a_run_and_sends_what_waited(tmp_path):
    import mac_run as M, mac_share as S
    root, desk = tmp_path / "mac", tmp_path / "share"; (root / "results").mkdir(parents=True); desk.mkdir(); (root / "results" / "earlier.zip").write_text("x")
    old = M.ROOT, S.share, S.connect; here = [None]
    M.ROOT, S.share, S.connect = str(root), lambda: here[0], lambda r: here.__setitem__(0, str(desk)) or here[0]
    try:
        M.say("76 %"); M._say["t"].join(10)
    finally:
        M.ROOT, S.share, S.connect = old
    assert json.load(open(desk / "mac-status.json"))["text"] == "76 %" and (desk / "earlier.zip").exists()


def test_whether_the_desktop_answers():
    import socket, mac_share as S
    s = socket.create_server(("127.0.0.1", 0)); port = s.getsockname()[1]
    try:
        assert S.answers(f"smb://ann@127.0.0.1:{port}/x") is True and S.answers("smb://ann@DESK._smb._tcp.local/x") is None
    finally:
        s.close()
    assert S.answers(f"smb://ann@127.0.0.1:{port}/x") is False


def test_a_trial_of_a_shorter_update_goes_through_the_queue(tmp_path):
    import mac_queue as Q, mac_run as M
    desk, share, mac = (str(tmp_path / x) for x in ("desk", "share", "mac")); os.makedirs(share); os.makedirs(mac); os.makedirs(f"{desk}/data/full/t"); t = "data/full/t/best.pt"; open(f"{desk}/{t}", "w").write("net")
    Q.trial("mac-update-1", t, root=desk, share=share); M.sync(mac, share); j = M.waiting(mac)[0]
    assert j["kind"] == "trial" and M.sound(j) and M.fetch(j, mac, share) and not M.sound(dict(j, kind="shell"))
    Q.trial("mac-engine-1", t, engine=True, root=desk, share=share); M.sync(mac, share); j = M.waiting(mac)[0]
    Q.trial("mac-update-2", t, root=desk, share=share, on=8); k = Q.queued(share)[0]
    assert k["name"] == "mac-update-2" and M.sound(k) and k["args"] == ["--net", t] and (k["env"]["YOMI_ENGINE"], k["env"]["YOMI_GEM_INPUTS"], k["env"]["YOMI_HUB_CPU_THREADS"]) == ("1", "1", "8")
    r = Q.make(1, "x", t, t, "10", "1", [], desk); assert r["env"]["YOMI_ENGINE"] == r["env"]["YOMI_GEM_INPUTS"] == r["env"]["YOMI_LIVE_COLUMNS"] == "1" and r["env"]["YOMI_HUB_CPU_THREADS"] == "4" and r["args"][r["args"].index("--oracle-from") + 1] == "2521"
    assert j["name"] == "mac-engine-1" and M.sound(j) and "--engine" in j["args"] and j["env"]["YOMI_GEM_INPUTS"] == "1"
    Q.trial("mac-threads-1", t, root=desk, share=share, threads="4,6,8"); k = Q.queued(share)[0]
    assert k["name"] == "mac-threads-1" and M.sound(k) and k["args"][:4] == ["--net", t, "--threads", "4,6,8"] and k["env"]["YOMI_ENGINE"] == "1" and "YOMI_HUB_CPU_THREADS" not in k["env"]
    for bad in (("mac-update-1", t), ("x", "../t.pt"), ("x/y", t)):
        try:
            Q.trial(*bad, root=desk, share=share); assert False, bad
        except SystemExit:
            pass


def test_what_a_trial_says():
    from mac_trial import verdict
    kl = {"once": [0.001, -0.002, 0.003], "live": [0.05, 0.051, 0.049]}; apart = {"once": 0.01, "live": 0.01, "order": 0.03}; secs = {"now": [5, 5, 6], "once": [4.5, 4.6, 6.5], "live": [4, 4, 4]}
    v = verdict(kl, apart, secs)
    assert v["once"]["same"] and not v["once"]["always_shorter"] and abs(v["once"]["shorter"] - 0.08) < 1e-9
    assert not v["live"]["same"] and v["live"]["always_shorter"], "faster, but another step"
    assert not verdict(kl, dict(apart, once=0.04), secs)["once"]["same"], "further away than another order of the rows"


def test_the_threads_trial_compares_with_the_first_and_stops_at_an_error():
    import mac_threads_trial as T
    v = T.verdict({4: [4.0, 5.0, 4.0], 6: [3.0, 5.5, 3.0], 8: [4.0, 5.0, 4.0]}); assert abs(v[6]["shorter"] - 0.25) < 1e-9 and v[6]["rounds"] == 2 and v[8] == {"shorter": 0, "rounds": 0, "of": 3}
    whole, u, g = T.beside(lambda: time.sleep(0.02), lambda: time.sleep(0.05)); assert whole >= g > u
    import threading; hook, threading.excepthook = threading.excepthook, lambda e: None
    try: T.beside(lambda: None, lambda: 1 / 0); assert False
    except SystemExit: pass
    finally: threading.excepthook = hook


def test_the_engine_trial_needs_the_engine_and_compares_with_today(tmp_path):
    import mac_engine_trial as T
    s = T.settings(4, 16, 16); assert s == [(0, 4, 16), (1, 4, 16), (1, 8, 16), (1, 8, 8)]
    v = T.verdict({s[0]: [5, 6, 5], s[1]: [4, 6.5, 4]}); assert abs(v[s[1]]["shorter"] - 0.2) < 1e-9 and not v[s[1]]["always"]

    def off():
        try:
            T.installed(str(tmp_path)); return False
        except SystemExit:
            return True
    assert off(); os.makedirs(tmp_path / "data" / "engine"); dll = tmp_path / "e.dylib"; (tmp_path / T.ENGINE).write_text(str(dll) + "\n"); assert off()
    dll.write_text("x"); assert not off(); (tmp_path / "e.dylib.off").write_text("differs"); assert off()


def test_a_new_engine_is_built_once_with_its_package(tmp_path):
    import types
    import mac_engine as E
    root, share = tmp_path / "root", tmp_path / "share"; (root / "data" / "engine").mkdir(parents=True); (share / "engine").mkdir(parents=True)
    calls = []

    def works(rev, code=0):
        def run(cmd, cwd, **k):
            calls.append(rev); assert cmd[1].endswith("build-mac.sh") and cwd == str(root)
            if not code:
                at = root / "data" / "engine" / f"yomi2_engine-{rev}.dylib"; at.write_text("x"); (root / "data" / "engine" / "yomi2_engine.txt").write_text(f"{at}\n")
            return types.SimpleNamespace(returncode=code)
        return run
    go = lambda run, mac=True, s=str(share): E.build(str(root), s, run=run, mac=mac)
    E.FAILED.clear()
    assert not go(works("aaaaaaa"), s=None) and not go(works("aaaaaaa"))   # no folder, no version yet (rev comes last)
    (share / "engine" / "build-mac.sh").write_text("x"); (share / "engine" / "rev").write_text("aaaaaaa\n")
    assert not go(works("aaaaaaa"), mac=False) and not calls
    assert go(works("aaaaaaa")) and not go(works("aaaaaaa")) and calls == ["aaaaaaa"]
    (share / "engine" / "rev").write_text("bbbbbbb\n"); (root / "bin").mkdir(); program = root / "bin" / "Yomi.Headless.dll"; program.write_text("the new one"); (share / "engine" / "hub").write_text(E.sha(program) + "\n"); program.write_text("the old one")
    assert not go(works("bbbbbbb")) and len(calls) == 1, "its package is not installed"
    program.write_text("the new one")
    assert not go(works("bbbbbbb", code=1)) and not go(works("bbbbbbb")) and len(calls) == 2 and E.installed(str(root)) == "aaaaaaa", "a failed one waits for the next start"
    E.FAILED.clear()
    assert go(works("bbbbbbb")) and E.installed(str(root)) == "bbbbbbb"
    E.FAILED.clear()


def test_the_progress_line_counts_only_training_time():
    import time, mac_run as M
    now = time.mktime((2026, 12, 30, 14, 0, 0, 0, 0, -1)); it = lambda i, s: f"iter {i}: 126,922 decisions in 1s (192,963/s), kl 0.06  [{s}s]"
    assert M.progress(["iter 0: win rate 0.5"], 3000, now) == (0, None) and M.progress([it(1, 9), it(2, 15)], 3000, now) == (2, None)
    log = [it(i, 6 * i) for i in range(1, 201)] + [it(i, 6 * i + 4000) for i in range(201, 301)] + [it(i, 6 * (i - 290)) for i in range(291, 1501)]   # a long wait, then a start from a checkpoint
    assert M.progress(log[:250], 3000, now) == (250, now + 6 * 2750) and M.progress(log, 3000, now) == (1500, now + 9000)
    assert M.bar(1500, 3000, now + 9000, now, 10) == "[#####-----]  50 %, 1500/3000, 2 h 30 min left, ready 16:30"
    assert M.bar(0, 3000, None, now, 4) == "[----]   0 %, 0/3000" and "ready Thu 01:00" in M.bar(1, 3, now + 39600, now) and M.bar(3, 3, now, now, 4).startswith("[####] 100 %")
