"""net_compare.py's pure parts."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import net_compare


def test_moves_are_pooled_by_kind():
    assert [net_compare.group(n) for n in ("play 3", "click 7", "c_powerup", "c_done", "c_heal", "opp_play 2")] == ["play or pick a card", "play or pick a card", "power up", "end the phase", "other", "other"]


def test_cells_compare_on_the_same_deals():
    c = net_compare.cells(np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0]), ["Grave", "Jaina"])
    assert c["Grave"][:4] == (2, 1.0, 0.5, 0.5) and c["Jaina"][3] == 0.0
