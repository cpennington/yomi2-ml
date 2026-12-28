"""python/char_states.py: a character's lasting states in the encoder's columns."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def fnv(s):
    h = 2166136261
    for c in s:
        h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
    return h % 128


def test_the_columns_are_the_encoders():
    import char_states as C, swap_test as W, ledger_log as L
    assert [fnv(x) for x in ("FS", "HS", "HY", "LR")] == [C.FINESSE, C.HYPER, C.HUMAN_CARDS, C.LONG_RANGE] and C.EFFECTS == W.TURN + 12 + 6   # FullEncoder.Hash; the global block
    assert (C.NR, C.ZONES) == (L.NR, L.OFF_ZONES)


def test_one_state_at_a_time_and_the_arms_agree():
    from char_states import states, state_arms, columns, masks
    ph = ["12", "25", "26", "31", "32"]
    for char in ("River", "Midori", "BalBasBeta"):
        for side in (0, 1):
            C = columns(char, side); rows = np.array([[float(i >> j & 1) for j in range(len(C))] for i in range(1 << len(C))]); M = masks(char, side, rows); A = state_arms(ph, char, side)
            for r, x in enumerate(rows):
                if char == "River" and x.sum() == 2:
                    continue   # never both stances
                on = [k for k, m in M.items() if m[r]]; hit = [k for k, v in A.items() if ", its hand" not in k and all(lo <= x[C.index(c)] <= hi for c, lo, hi in v[2])]
                assert len(on) == 1 and hit == [f"card, {char}: {on[0]}"], (char, x, on, hit)
    assert not states("Rook", 0) and not state_arms(ph, "Rook", 1) and not columns("Rook", 0)


def test_lums_items_can_be_there_together():
    from char_states import columns, masks
    X = np.zeros((3, len(columns("Lum", 1)))); X[1, 0] = X[2, 0] = X[2, 4] = 0.25; M = masks("Lum", 1, X)
    assert M["no item"].tolist() == [True, False, False] and M["any item"].tolist() == [False, True, True] and M["Bamboo"].tolist() == [False, True, True] and M["Fireworks"].tolist() == [False, False, True]


def test_the_mixes_by_state():
    from same_spot import by_state
    S = np.array([[1], [1], [0], [0]], float); old = np.tile([1.0, 0.0], (4, 1)); new = old.copy(); new[2:] = [0.5, 0.5]
    r = by_state("Midori", 1, S, {"old": old, "new": new}, "new", "old", np.arange(4), ["dodge", "low block"])
    assert [(z["state"], z["share"], z["tv"]) for z in r] == [("human form", 0.5, 0.0), ("Dragon Form", 0.5, 0.5)] and r[1]["mix"]["new"] == [0.5, 0.5]


def test_the_dragons_cards_by_kind():
    import char_states as C
    from card_habits import KINDS
    if not os.path.exists(C.DRAGON_CARDS):
        return
    K = np.full((C.NC, 6, C.NR), 11); K[C.MIDORI, :, 24] = 3; D = C.dragon_kinds(K, KINDS); name = lambda r: KINDS[D[0, C.RANKS[r]]]
    assert name("A") == "fast attack (7-10)" and name("Y") == "reversal attack (11+)" and name("Z") == name("Throw") == "fast throw (7+)" and name("Super 1") == "other" and D[3, 24] == 3
