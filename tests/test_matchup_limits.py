"""python/matchup_limits.py: the limits an exploiter sets on a matchup's value."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import matchup_limits as M

near = lambda x, y: all(abs(a - b) < 1e-9 for a, b in zip(x, y))


def test_limits_come_from_the_strongest_exploiter_and_mirror():
    weak = {"A vs B": [100, 0.6, 0.0, 0.05], "B vs A": [100, 0.4, 0.1, 0.05], "A vs A": [100, 0.5, 0.1, 0.05]}
    strong = {"A vs B": [100, 0.6, 0.1, 0.05], "B vs A": [100, 0.4, 0.05, 0.05], "A vs A": [100, 0.5, 0.2, 0.05]}
    lim = M.net_limits([weak, strong])
    assert near(lim["A", "B"], (0.6, 0.5, 0.7)) and near(lim["B", "A"], (0.4, 0.3, 0.5)) and near(lim["A", "A"], (0.5, 0.3, 0.7))


def test_several_nets_take_the_tightest_limit():
    c = M.combine({"x": {("A", "B"): (0.6, 0.4, 0.8)}, "y": {("A", "B"): (0.5, 0.3, 0.6)}})
    assert near(c["A", "B"], (0.55, 0.4, 0.6))


def test_the_gem_model_finds_gem_effects_from_few_deals_a_cell():
    import numpy as np
    rng = np.random.default_rng(3); n, k = 6, 4; eff = rng.normal(0, 0.4, n); fits = rng.normal(0, 0.5, (n, k))   # a gem suits some characters
    cells = np.array([(c, o, g, h) for c in range(n) for o in range(n) for g in range(k) for h in range(k)]); c, o, g, h = cells.T
    true = 1 / (1 + np.exp(-(0.3 + eff[c] - eff[o] + fits[c, g] - fits[o, h]))); d = rng.poisson(20, len(c)) + 1; w = rng.binomial(d, true)
    X, group = M.design(cells, n, k); pull = M.choose_pull(X, group, d.astype(float), w.astype(float), grid=(3.0, 30.0))
    low, high = M.gem_limits([[[*x, a, 0, b] for x, a, b in zip(cells.tolist(), d, w)]], pull, n, k)
    err = np.sqrt(np.mean((high.reshape(-1) - true) ** 2)); assert err < 0.06 < np.sqrt(np.mean((w / d - true) ** 2)), err
    assert np.allclose(low[1, 2, 0, 3], 1 - high[2, 1, 3, 0])
    a, b = M.gem_values(np.stack([low[0, 1], high[0, 1]])); assert np.isclose(a, 1 - M.gem_values(high[1:2, 0])[0], atol=2e-3); assert high[0, 1].min() <= b <= high[0, 1].max() and low[0, 1].min() <= a <= low[0, 1].max()


def test_deal_cells_sum_scores_by_characters_and_gems():
    import swap_test as S
    r = [dict(c=1, o=2, g=0, h=3, base=1.0, x=0.5), dict(c=1, o=2, g=0, h=3, base=0.0, x=1.0), dict(c=0, o=2, g=0, h=3, base=0.0, x=1.0)]
    assert S.deal_cells(r) == [[0, 2, 0, 3, 1, 0.0, 1.0], [1, 2, 0, 3, 2, 1.0, 1.5]]
