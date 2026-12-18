"""Opponent choice by character (python/charskill.py, full_stream plan): the blocks cover the league games, every block forces the opponent's seat, and
stronger nets with a character are drawn more often for it."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


def test_blocks_cover_games_force_the_opponent_and_favor_the_skilled():
    import charskill
    chars, gems = list(range(22)), list(range(6))
    league = ["builtin"] + [f"n{i}" for i in range(30)]
    tab = {f"n{i}": (0.6, np.full(22, 0.6), np.full(6, 0.6)) for i in range(30)}
    tab["n7"] = (0.6, np.where(np.arange(22) == 3, 0.95, 0.6), np.full(6, 0.6))   # n7 is a character-3 specialist
    sk = charskill.Skill(league, tab, chars, gems)
    w = np.full(len(league), 1 / len(league)); rng = np.random.default_rng(1)
    hits = {True: 0, False: 0}; total = 0
    for _ in range(300):
        blk = charskill.blocks(league, w, sk, 2.0, 1331, 2, rng, chars, gems)
        total += sum(b[3] for b in blk)
        assert all(b[3] >= 2 and b[3] % 2 == 0 for b in blk)
        for seat, c, g, n, oi in blk:
            if league[oi] == "n7":
                hits[c == 3] += n
    assert abs(total / 300 - 1331) < 120, total / 300
    assert hits[True] / 1 > hits[False] / 21 * 3, hits   # n7 gets far more of the character-3 games than of any other character's
