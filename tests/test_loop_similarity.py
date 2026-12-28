import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import loop_similarity as L


def test_odds_moved_and_favorite():
    p, q = np.array([[0.5, 0.5, 0], [0.9, 0.1, 0]]), np.array([[0.5, 0.5, 0], [0.1, 0.2, 0.7]])
    tv, same = L.compare(p, q); assert np.allclose(tv, [0, 0.8]) and same.tolist() == [True, False]


def test_table_by_group():
    t = L.table({"moved": np.array([0.1, 0.3, 0.8, 0.8])}, np.array([0, 0, 1, 1]), {"all": np.ones(4, bool), "card": np.array([1, 1, 0, 0], bool), "none": np.zeros(4, bool)})
    assert abs(t["all"]["moved"][0] - 0.5) < 1e-9 and abs(t["card"]["moved"][0] - 0.2) < 1e-9 and "none" not in t


def test_exploiter_argument():
    assert L.exploiter("Ux=a/b.pt:U30=c.pt") == ("Ux", "a/b.pt", "U30", "c.pt", None)
    assert L.exploiter("Ux=a.pt:U43=c.pt:Argagarg")[4] == "Argagarg"
