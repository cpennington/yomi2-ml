"""ReDo on a LayerNorm net (plasticity.redo): units that never fire come back, and the policy hardly changes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import torch
import plasticity
from nets import Net


def test_redo_ln_revives_units_and_keeps_the_policy():
    torch.manual_seed(0)
    NF, NA, H = 200, 20, 128
    net = Net(NF, NA, hidden=H, layers=3, ln=True)
    with torch.no_grad():
        for m in net.body:
            if isinstance(m, torch.nn.LayerNorm):
                m.bias[: H // 3] = -3.0   # a third of each layer's units pushed to never fire, as the drift does
    x = (torch.rand(2048, NF) < 0.1).float() * torch.rand(2048, NF)
    mask = torch.ones(2048, NA, dtype=torch.bool)
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    d = plasticity.Dormancy(net); net(x, mask); before_stats = d.result()
    assert before_stats["dormant_l2"] > 0.2
    with torch.no_grad():
        before = net.pi(net.body(x)).clone()
    counts = plasticity.redo(net, opt, d.scores, 0.025, xs=d.last_xs)
    assert counts[2] > 0.2 * H
    with torch.no_grad():
        change = (net.pi(net.body(x)) - before).abs().mean() / before.abs().mean()
    assert change < 0.05, change
    d2 = plasticity.Dormancy(net); net(x, mask); after = d2.result()
    assert after["dormant_l2"] < 0.5 * before_stats["dormant_l2"], (before_stats, after)
