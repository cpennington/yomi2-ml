"""python/card_habits.py: cards pooled by kind, and errors over games."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_kinds_by_type_and_speed():
    from card_habits import kind_table, KINDS
    T = np.zeros((1, 1, 6, 71)); T[0, 0, :5, 0] = 1
    T[0, 0, 0, [1, 8 + 2]] = 1; T[0, 0, 1, [1, 8 + 12]] = 1; T[0, 0, 2, [2, 24 + 8]] = 1; T[0, 0, 3, 3] = 1; T[0, 0, 4, 7] = 1
    assert [KINDS[i] for i in kind_table(T)[0, 0]] == ["fast attack (0-3)", "attack above 10", "slow throw (7+)", "dodge", "ability", "other"]


def test_pool_keeps_the_odds():
    from card_habits import pool
    q = pool(np.array([[0.2, 0.3, 0.5]]), np.array([[1, 1, 6]]))
    assert abs(q[0, 1] - 0.5) < 1e-9 and abs(q[0, 6] - 0.5) < 1e-9 and abs(q.sum() - 1) < 1e-9


def test_errors_count_games_not_rows():
    from card_habits import by_game
    v = np.repeat([[0.0], [1.0]], 50, 0); m, se = by_game(v, np.repeat([7, 9], 50))
    assert abs(m[0] - 0.5) < 1e-9 and abs(se[0] - 0.5) < 1e-9
