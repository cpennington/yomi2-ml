"""python/attr_transfer.py: the arms start alike, and the attribute head can carry a card's worth over to a character it never saw."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
NF, NR = 80, 6


def table():
    """22 characters whose one attack sits in another slot each, marked by one attribute."""
    import torch
    t = torch.zeros(22, 6, NR, 3); t[..., 0] = 1
    for c in range(22):
        t[c, :, c % NR, 1] = 1
    return t


def test_the_arms_start_alike():
    import torch
    import attr_transfer as A
    a, b, c = (A.make(k, 1, NF, 4 * NR + 2, [3], "cpu", hidden=16, table=table()) for k in ("plain", "attr", "all")); x = torch.rand(5, NF); m = torch.ones(5, 4 * NR + 2, dtype=torch.bool)
    assert torch.equal(a(x, m)[0], b(x, m)[0]) and torch.equal(a(x, m)[0], c(x, m)[0])
    assert float(a.body[0].weight[:, [3, 25]].abs().sum()) == 0


def test_attributes_carry_over_to_an_unseen_character():
    import torch
    import attr_transfer as A
    torch.manual_seed(0); na = 4 * NR + 2; held = [3]; out = {}
    def rows(chars, n=256):
        me = torch.tensor(chars)[torch.randint(len(chars), (n,))]; x = torch.zeros(n, NF); x[torch.arange(n), me] = 1; x[torch.arange(n), 22] = 1; x[:, 44] = 1; x[:, 50] = 1
        m = torch.zeros(n, na, dtype=torch.bool); m[:, :NR] = True; p = torch.full((n, na), 0.02); p[:, NR:] = 0; p[torch.arange(n), me % NR] = 0.9
        return x, m, p
    for arm in ("plain", "attr"):
        net = A.make(arm, 1, NF, na, held, "cpu", hidden=32, table=table()); opt = torch.optim.Adam(net.parameters(), 3e-3)
        for _ in range(300):
            A.step(net, opt, *rows([c for c in range(22) if c not in held]))
        x, m, p = rows(held); out[arm] = float(A.kl(p, net(x, m)[0], m).mean().detach())
    assert out["attr"] < 0.5 * out["plain"], out
