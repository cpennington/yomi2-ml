"""python/card_habits.py: cards pooled by kind, and errors over games."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_kinds_by_type_and_speed():
    from card_habits import kind_table, KINDS
    T = np.zeros((1, 1, 6, 71)); T[0, 0, :5, 0] = 1
    T[0, 0, 0, [1, 8 + 2]] = 1; T[0, 0, 1, [1, 8 + 12]] = 1; T[0, 0, 2, [2, 24 + 8]] = 1; T[0, 0, 3, 3] = 1; T[0, 0, 4, 7] = 1
    assert [KINDS[i] for i in kind_table(T)[0, 0]] == ["slowest attack (0-3)", "reversal attack (11+)", "fast throw (7+)", "dodge", "ability", "other"]


def test_pool_keeps_the_odds():
    from card_habits import pool
    q = pool(np.array([[0.2, 0.3, 0.5]]), np.array([[1, 1, 6]]))
    assert abs(q[0, 1] - 0.5) < 1e-9 and abs(q[0, 6] - 0.5) < 1e-9 and abs(q.sum() - 1) < 1e-9


def test_errors_count_games_not_rows():
    from card_habits import by_game
    v = np.repeat([[0.0], [1.0]], 50, 0); m, se = by_game(v, np.repeat([7, 9], 50))
    assert abs(m[0] - 0.5) < 1e-9 and abs(se[0] - 0.5) < 1e-9


def test_tree_finds_the_situation():
    from card_habits import grow, words, SITUATION, situations, KINDS
    rng = np.random.default_rng(3); n = 6000; S = np.zeros((n, len(SITUATION))); j, k = 5, 9   # its hand, its knocked down
    S[:, 0] = rng.integers(1, 90, n); S[:, j] = rng.integers(0, 12, n); S[:, k] = rng.random(n) < 0.3
    hot = (S[:, j] <= 3) & (S[:, k] > 0); y = 0.1 + 0.5 * hot + rng.normal(0, 0.05, n); game = np.arange(n) // 12
    leaves = grow(S, y, game % 2 == 0); c, m = max(leaves, key=lambda z: y[z[1]].mean())
    assert (m == hot).mean() > 0.999 and "its hand at most 3" in words(c) and "its knocked down above 0" in words(c)
    assert sum(z[1].sum() for z in leaves) == n
    d = np.zeros((n, len(KINDS))); d[:, 0] = 1; x = d.copy(); x[hot, 0] = 0.4; x[hot, 6] = 0.6
    top = situations(S, x, d, game, "X", "D")["leaves"][0]
    assert abs(top["tv"] - 0.6) < 1e-6 and abs(top["share"] - hot.mean()) < 0.02
