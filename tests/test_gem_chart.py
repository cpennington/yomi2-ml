import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import numpy as np
import gem_chart as G


def test_matching_pennies_value_and_mix():
    V = np.array([[1.0, 0.0], [0.0, 1.0]])
    lo, hi, x, y = G.solve(V)
    assert abs((lo + hi) / 2 - 0.5) < 0.01 and abs(x[0] - 0.5) < 0.02 and abs(y[0] - 0.5) < 0.02


def test_dominated_gem_is_never_picked():
    V = np.array([[0.6, 0.7], [0.4, 0.5]])   # row 0 dominates
    lo, hi, x, y = G.solve(V)
    assert x[0] > 0.95 and abs((lo + hi) / 2 - 0.6) < 0.01


def test_chart_pools_both_seats():
    blob = dict(chars=["A", "B"], gems=["r", "g"], net="n", games=2, done=["A", "B"], cells={
        "A|r|B|r": [10, 8, 2, 0], "B|r|A|r": [10, 3, 7, 0],   # A wins 8 of 10 as seat 0, and 7 of 10 as seat 1: 15 of 20
    })
    V, N = G.tables(blob)["A|B"]
    assert abs(V[0, 0] - 0.75) < 1e-9 and N[0, 0] == 20 and np.isnan(V[1, 1])
    c = G.chart(blob)["pairs"]["A|B"]
    assert c["thin"] == 4
