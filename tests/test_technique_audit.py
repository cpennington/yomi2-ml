"""python/technique_audit.py: Setsuki's draw-4 trigger read from the change in deck and hand between two turns."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def row(turn, active, hand, deck):
    x = np.zeros(25, np.float32)
    x[0], x[8], x[9], x[22], x[23] = 1, hand / 10, deck / 40, turn / 30, active
    return x


def test_starts_take_the_draws_off_the_hand():
    from technique_audit import starts
    x = np.stack([row(1, 1, 4, 23), row(2, 0, 8, 19),    # the other turn starts with 4 cards: draws 4
                  row(3, 1, 7, 17),                       # her own turn starts with 5: only the normal 2
                  row(4, 0, 6, 17)])                      # the other turn starts with 6: nothing
    st = starts(x, np.zeros(4, np.int64), np.zeros(4), False)
    assert [(s[1], s[2], bool(s[3]), bool(s[4])) for s in st] == [(False, 4, True, True), (True, 5, False, True), (False, 6, False, True)]
