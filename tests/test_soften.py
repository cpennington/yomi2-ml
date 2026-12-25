"""python/soften.py: the same net at another temperature."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_the_odds_are_those_at_the_temperature():
    import torch
    from soften import soften
    sd = {"body.0.weight": torch.randn(4, 3), "pi.weight": torch.randn(5, 4), "pi.bias": torch.randn(5), "v.weight": torch.randn(1, 4)}
    s = soften(sd, 1.5); h = torch.randn(4)
    a, b = sd["pi.weight"] @ h + sd["pi.bias"], s["pi.weight"] @ h + s["pi.bias"]
    assert torch.allclose(torch.softmax(b, 0), torch.softmax(a / 1.5, 0), atol=1e-6) and s["v.weight"] is sd["v.weight"] and s["body.0.weight"] is sd["body.0.weight"]
