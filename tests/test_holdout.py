"""The rolling hold-out of exploiter snapshots (registry.holdout_snapshots): every 3rd snapshot from round 9 on is in no pool."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import registry as R


def _island(tmp, rounds, snap_rounds):
    d = R.F + "/zz-holdout"   # a made-up league folder: the pools answer from the fixture, nothing is read from disk
    nets, stages = [], []
    for r in rounds:
        nets.append(f"{d}/r{r:02d}-m1-main/best.pt"); stages += [f"{d}/r{r:02d}-m1-main", f"{d}/r{r:02d}-m1-exploiter"]
        if r in snap_rounds:
            nets.append(f"{d}/r{r:02d}-m1-exploiter/snapshot.pt")
    R.use_fixture(nets, stages, state={"zz-holdout/m1-exploiter": 1})   # the pools answer from the database; the test gives them its own nets and stages
    return d


def test_every_third_snapshot_from_round_9_is_held_out_and_left_out_of_pools(tmp_path):
    d = _island(tmp_path, range(1, 16), snap_rounds=set(range(5, 16)))   # snapshots in rounds 5..15; those before round 9 are not counted
    held = R.holdout_snapshots(d)
    # snapshots of rounds 9..15 in order: the 3rd, 6th are held out (rounds 11 and 14)
    assert held == [f"{d}/r11-m1-exploiter/snapshot.pt", f"{d}/r14-m1-exploiter/snapshot.pt"]
    pool = R.finished_rounds(d, 15)
    assert not set(held) & set(pool)
    assert f"{d}/r10-m1-exploiter/snapshot.pt" in pool and f"{d}/r08-m1-exploiter/snapshot.pt" in pool
    # a round's pool does not change with how many rounds exist: the early ones are still held out the same way
    assert R.holdout_snapshots(d)[0] == f"{d}/r11-m1-exploiter/snapshot.pt"
    assert f"{d}/r11-m1-exploiter/snapshot.pt" not in R.finished_rounds(d, 12)
    R._cache["t"] = 0.0   # back to the database
