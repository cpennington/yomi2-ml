"""python/combat_gap.py on small made-up combats: rock, paper, scissors with one kind of hand."""
import json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from combat_gap import load, measure, replies, solve, solved_replies

RPS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)


def table(m, n=8):
    legal = np.ones((n, 3), bool)
    return dict(u=np.broadcast_to(m, (n, n, 3, 3)).copy(), legal=[legal, legal])


def same(x, n=8):
    return [np.tile(np.array(x, float), (n, 1))] * 2


def test_solve_finds_the_even_mix():
    d = table(RPS)
    for s in solve(d["u"], d["legal"]):
        assert np.abs(s - 1 / 3).max() < 0.02, s


def test_solve_with_a_strong_card():
    m = np.array([[0, -1, 2], [1, 0, -1], [-2, 1, 0]], float)   # beating scissors with rock counts double: 1/4, 1/2, 1/4
    s = solve(table(m)["u"], table(m)["legal"], 3000)[0][0]
    assert np.abs(s - [0.25, 0.5, 0.25]).max() < 0.03, s


def test_best_reply_against_known_mixes():
    d = table(RPS)
    assert abs(np.mean(replies(d, same([1 / 3] * 3)))) < 1e-9
    assert abs(np.mean(replies(d, same([1, 0, 0]))) - 0.5) < 1e-9            # paper always wins: one half above one half
    assert abs(np.mean(replies(d, same([0.5, 0.25, 0.25]))) - 0.125) < 1e-9
    a, b, own = solved_replies(d, same([1, 0, 0]))
    assert max(abs(a), abs(b), abs(own)) < 0.02, (a, b, own)


def test_seat_advantage_cancels_and_missing_cards_stay_out():
    d = table(RPS * 0.5 + 0.3)   # the first seat is ahead whatever is played
    assert abs(np.mean(replies(d, same([1 / 3] * 3)))) < 1e-9
    d = table(RPS); d["legal"] = [np.ones((8, 3), bool), np.tile([True, False, True], (8, 1))]; d["u"][:, :, :, 1] = np.nan   # the second seat has no paper
    q = [np.tile([1 / 3] * 3, (8, 1)), np.tile([0.5, 0, 0.5], (8, 1))]
    assert replies(d, q)[0] < 0.01    # paper would not beat an even mix anyway
    assert solve(d["u"], d["legal"])[1][:, 1].max() == 0


def test_measure_names_every_net():
    d = table(RPS); d.update(nets=["x", "y"], p=[same([1 / 3] * 3), same([0, 1, 0])])
    r = measure(d); assert set(r) == {"x", "y", "even", "favorite", "solved"}; assert abs(np.mean(r["y"][:2]) - 0.5) < 1e-9 and abs(r["y"][2]) < 1e-9


def test_nets_added_to_a_table_that_exists():
    base = dict(game=7, nets=["x"], moves=[[["a", "b"]] * 2] * 2, odds=[[[[0.5, 0.5]] * 2]] * 2, value=[[[[0, 1], [1, 0]]] * 2] * 2)
    add = dict(base, nets=["x", "y"], odds=[[[[0.5, 0.5]] * 2, [[1, 0]] * 2]] * 2, value=None)
    with tempfile.TemporaryDirectory() as t:
        for n, d in (("t", base), ("m", add)):
            with open(f"{t}/{n}.jsonl", "w") as f: f.write(json.dumps(d) + "\n")
        d, = load(f"{t}/t.jsonl", [f"{t}/m.jsonl"])
    assert d["nets"] == ["x", "y"] and len(d["p"]) == 2 and d["p"][1][0].tolist() == [[1, 0]] * 2 and d["u"].shape == (2, 2, 2, 2)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
