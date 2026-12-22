"""The resource ledger counts cards by type (Cale 2026-12-22): python/ledger_log.py quantities, python/ledger_cond.py design."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import ledger_log as L
import ledger_cond as C


def row(**cards):
    """One encoder row with these counts at offsets into the card properties of a group."""
    x = np.zeros((1, 2521), np.float32)
    for k, n in cards.items():
        g, j = k.split("_"); x[0, L.OFF_PROPS + (0 if g == "my" else 138) + int(j)] = n * 0.25
    return L.quantities(x[:, L.COLS])[0]


def test_attacks_and_throws_by_speed():
    q = dict(zip(C.NAMES, row(my_0=1, my_5=1, my_6=2, my_10=1, my_11=1, my_16=1, my_26=2, my_27=1, their_4=1, their_9=3, their_20=1, their_12=1)))
    assert len(C.NAMES) == L.NQ == len(q)
    assert (q["my slow attacks"], q["my medium attacks"], q["my throws (type)"]) == (2, 3, 3)
    assert q["my reversals in hand"] == 2 and q["their unseen reversals"] == 1
    assert (q["their unseen slow attacks"], q["their unseen medium attacks"], q["their unseen throws"]) == (1, 3, 1)


def test_copy_terms_and_their_prices():
    Q = np.zeros((1, L.NQ), np.float32); Q[0, 31] = 1; Q[0, 32] = 2; Q[0, 30] = 1
    assert C.copies(Q)[0].tolist() == [1, 1, 0, 0, 1, 0] + [0] * 8   # three blocks, one dodge
    rows = [(0, 0, np.random.default_rng(i).random(L.NQ).astype(np.float32), 0, 1, 0.0, 0.0, 1.0) for i in range(3)]
    k = L.NQ; D = C.design(rows, "situ"); assert D.shape[1] == 2 * k + 1 + len(C.SITU) + 2 * len(C.COPIES)
    w = np.zeros(D.shape[1]); w[0] = 0.5; w[2] = 1.0; w[30] = 0.5; o = 2 * k + 1 + len(C.SITU); w[o + 4] = 1.0
    p = C.type_prices(w, k); assert p["dodge"] == (5.0, 3.0) and p["throw"] == (2.0, 2.0)
