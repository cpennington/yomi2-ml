"""The option probe's computed chances and its "adds" measure (python/option_probe.py)."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import option_probe as O
from ledger_log import NR, OPP_REVEALED, OFF_PROPS

ORC = 2515


def test_chance_is_the_exact_draw():
    c = O.chance(np.array([1., 2, 0, 0]), np.array([0., 0, 0, 1]), np.array([10., 4, 10, 10]), np.array([3., 2, 3, 0]))
    assert np.allclose(c, [0.3, 1 - 2 / 4 * 1 / 3, 0, 1])


def test_answers_read_the_encoder_columns():
    x = np.zeros((1, ORC + 4 * NR + 46), np.float32)
    x[0, 72] = 0.4; x[0, O.OFF_UNSEEN] = 9 * 0.25; x[0, O.OFF_UNSEEN + 12] = 0.25       # four cards in hand, ten unseen, one of them a dodge
    x[0, OFF_PROPS + 138 + 32] = 0.25; x[0, ORC + 4 * NR + 32] = 0.25                    # that dodge by type, and it is in the hand
    x[0, OPP_REVEALED + 9] = 0.25; x[0, OFF_PROPS + 92 + 34] = 0.25; x[0, ORC + 4 * NR + 34] = 0.25   # a revealed high block
    r = O.answers(x, ORC)
    assert abs(r["dodge"][0][0] - 0.3) < 1e-9 and r["dodge"][1][0] == 1   # three hidden cards out of ten
    assert r["any block"][0][0] == 1 and r["any block"][1][0] == 1 and r["full block"][0][0] == 0 and r["burst"][1][0] == 0


def test_adds_tells_a_layer_that_knows_from_one_that_does_not():
    rng = np.random.default_rng(0); n = 256 * 40; p = rng.random(n); have = (rng.random(n) < p).astype(np.int64)
    old = O.answers; O.answers = lambda x, orc: {"dodge": (p, have)}
    try:
        lp = np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
        knows = torch.tensor(np.stack([lp, p, rng.random(n)], 1), dtype=torch.float32); blind = torch.tensor(rng.random((n, 3)), dtype=torch.float32)
        a = O.probe([knows], blind, np.zeros((n, 1)), 0, np.arange(n) % 2 == 0, torch.device("cpu"))[0]; b = O.probe([blind], blind, np.zeros((n, 1)), 0, np.arange(n) % 2 == 0, torch.device("cpu"))[0]
    finally:
        O.answers = old
    assert abs(a["adds"]) < 0.01 and a["enc_layer"] > 0.99 and b["adds"] > 0.15 and b["enc_layer"] < 0.05 and b["adds"] > 5 * b["se"] and "adds_open" in b
