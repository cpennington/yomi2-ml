"""python/opener_train.py: the GPU gap is combat_gap.py's number, and the training loss goes down along its gradient."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import combat_gap
from opener_train import Tables


def position(rng, nh=6):
    A, B = 5, 4; legal = [rng.random((nh, k)) < 0.7 for k in (A, B)]
    for l in legal: l[:, 0] = True
    u = rng.uniform(-1, 1, (nh, nh, A, B)) * legal[0][:, None, :, None] * legal[1][None, :, None, :]
    return dict(u=u.astype(np.float32), legal=legal, acts=[[3, 5, 6, 8, 9], [0, 2, 4, 7]], x=[[[[h], [1.0]] for h in range(nh)] for _ in (0, 1)])


def odds(rng, p):
    q = [rng.random(l.shape) * l for l in p["legal"]]; return [x / x.sum(1, keepdims=True) for x in q]


def test_the_gap_is_combat_gaps():
    rng = np.random.default_rng(1); pos = [position(rng) for _ in range(5)]; q = [odds(rng, p) for p in pos]; t = Tables(pos, 10, 12, torch.device("cpu"), q)
    got = t.gap(lambda ks: t.mix[ks].clamp_min(1e-12).log(), step=2)
    for g, p, x in zip(got, pos, q):
        u = np.where(p["legal"][0][:, None, :, None] & p["legal"][1][None, :, None, :], p["u"], np.nan)
        assert abs(g - 100 * np.mean(combat_gap.replies(dict(u=u, legal=p["legal"]), x))) < 1e-3


def test_the_loss_leads_to_a_mix_that_is_harder_to_beat():
    rng = np.random.default_rng(2); pos = [position(rng) for _ in range(3)]; t = Tables(pos, 10, 12, torch.device("cpu")); ks = torch.arange(3); z = torch.zeros(3, 2, 6, t.w, requires_grad=True); opt = torch.optim.Adam([z], 0.03)
    lp = lambda: torch.log_softmax(z.masked_fill(~t.legal, -1e9), 3); first = float(t.reply(ks, lp()).mean())
    for _ in range(400):
        opt.zero_grad(); t.reply(ks, lp()).mean().backward(); opt.step()
    from opener_train import solved
    s = Tables(pos, 10, 12, torch.device("cpu"), [solved(p) for p in pos]); eq = float(t.reply(ks, s.mix.clamp_min(1e-12).log()).mean()); last = float(t.reply(ks, lp()).mean())
    assert last < first and last - eq < 0.3 * (first - eq) and eq < 0.02


def test_two_prices():
    import json
    from opener_train import read
    d = dict(game=1, moves=[[["a", "b"]], [["c"]]], acts=[[[4, 2]], [[7]]], x=[[[[0], [1]]], [[[0], [1]]]], characters=["X", "Y"], nets=[], odds=[[], []], value=[[[[0.2], [None]]]], value2=[[[[0.6], [None]]]])
    for judge, v in (("", 0.4), ("1", 0.2), ("2", 0.6)):
        assert np.allclose(read(json.dumps(d), None, judge)["u"][0, 0], [[0], [v]])   # cards in the order of their numbers
    assert np.allclose(read(json.dumps({**d, "value2": None}))["u"][0, 0], [[0], [0.2]])
