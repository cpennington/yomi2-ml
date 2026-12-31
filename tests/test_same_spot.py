"""python/same_spot.py: two nets at the same positions."""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_forced_character_is_an_option_the_hub_accepts():
    from same_spot import force
    assert force(1, 12) == "--c1 12" and re.match(r"^(--[cg][01] \d{1,3})( --[cg][01] \d{1,3}){0,3}$", force(0, 3))   # SelfPlayHub.ForceArgs drops anything else without a word


def test_a_look_goes_to_the_mac_and_comes_back(tmp_path):
    import argparse, json, time
    import looks as K, mac_import as I, mac_queue as Q, mac_run as M, mac_share as S, torch, yardstick as Y
    from yomi import db
    desk, share, mac = (str(tmp_path / x) for x in ("desk", "share", "mac")); os.makedirs(share); os.makedirs(f"{mac}/python"); os.makedirs(f"{desk}/n")
    for i, k in enumerate(("old", "new", "main")):
        torch.save({"body.0.weight": torch.full((2, Y.INPUTS + 6), float(i))}, f"{desk}/n/{k}.pt")
    res = {"char": "Jaina", "worth": [dict(arm=n, win_rate=w, gain=g, se=0.005, share=s) for n, w, g, s in (("none", 0.5, 0.0, 0), ("all", 0.6, 0.1, 1), ("card", 0.58, 0.08, 0.4), ("card, turn from 11", 0.55, 0.05, 0.1), ("card, turn at most 5", 0.5, 0.0, 0.2))],
           "exploiters": dict(kinds=["dodge", "low block"], change=[0.1, 0.001], change_se=[0.01, 0.01], mix=dict(old=[0.1, 0.2], new=[0.2, 0.201]))}
    open(f"{mac}/python/same_spot.py", "w").write(f"import sys\nassert '--char' in sys.argv and sys.argv[-1] == '3'\nprint('looked')\nopen(sys.argv[sys.argv.index('--json') + 1], 'w').write({json.dumps(res)!r})\n")
    blobs = {}; old = Q.SHARE, Q.HOLD, Q.HELD, M.ROOT, M.PAUSE, S.share, I.ROOT, db.put_blob, db.get_blob, os.getcwd()
    Q.SHARE, Q.HOLD, Q.HELD, M.ROOT, M.PAUSE, S.share, I.ROOT, db.put_blob, db.get_blob = share, f"{desk}/HOLD", f"{desk}/held", mac, f"{mac}/PAUSE", (lambda: share), desk, blobs.__setitem__, blobs.get
    os.chdir(desk)
    try:
        open(Q.HOLD, "w").write("new inputs")
        K.queue("data/full/exabU", "38", "Jaina", "n/old.pt", "n/new.pt", "n/main.pt"); assert not Q.queued(share), "kept back while the Mac's build is old"
        try:
            K.queue("data/full/exabU", "38", "Jaina", "n/old.pt", "n/new.pt", "n/main.pt"); assert False, "twice"
        except SystemExit:
            pass
        Q.release(Q.HELD, share, Q.HOLD); assert not os.path.exists(Q.HOLD) and not Q.queued(Q.HELD)
        M.sync(mac, share); job, = M.waiting(mac); assert job["name"] == "look-u38-jaina" and M.sound(job) and not M.sound(dict(job, kind="shell")) and M.fetch(job, mac, share)
        net = torch.load(f"{mac}/{K.CUT}/look-u38-jaina/new.pt"); assert net["body.0.weight"].shape == (2, Y.INPUTS) and net["body.0.weight"][0, 0] == 1
        assert M.run_job(job, 3, "fp32", time.time() + 60, argparse.Namespace(poll=0.2, on_battery=True, profile=False, profile_minutes=1), None)
        Q.collect(share)
    finally:
        Q.SHARE, Q.HOLD, Q.HELD, M.ROOT, M.PAUSE, S.share, I.ROOT, db.put_blob, db.get_blob = old[:-1]; os.chdir(old[-1])
    r = blobs[K.blob("look-u38-jaina")]; assert r["nets"]["new"] == "n/new.pt" and "looked" in r["log"] and not Q.queued(share) and not os.path.exists(f"{desk}/{K.CUT}/look-u38-jaina")
    t = K.lines("look-u38-jaina", r); assert len(t) == 3 and "0.500, this one 0.600" in t[0] and "dodge: 0.20" in t[1] and "turn from 11" in t[2], t


def test_groups_come_by_moved_odds_and_small_ones_are_left_out():
    from same_spot import by_group
    d = np.tile([1.0, 0.0], (7, 1)); x = d.copy(); x[:3] = [0.9, 0.1]; x[3:6] = [0.5, 0.5]; g = np.array([0, 0, 0, 1, 1, 1, 2])
    r = by_group(x, d, g, ["A", "B", "C"], least=3)
    assert [z[0] for z in r] == ["B", "A"] and abs(r[0][2] - 0.5) < 1e-9 and np.allclose(r[1][3], [-0.1, 0.1])


def test_grave_and_midori_are_put_right_and_others_still_caught():
    from same_spot import known
    row = np.array([0, 2, 0, 5])
    assert known(row, 0).tolist() == [0, 0, 0, 5] and known(row, 2).tolist() == [2, 2, 2, 5], "row 3 is not the character dealt: positions() stops there"
    assert known(row, 5).tolist() == [0, 2, 0, 5] and row.tolist() == [0, 2, 0, 5]
