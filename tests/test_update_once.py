"""ppo_update(once=...): the magnet's log-probabilities and the hand guesser's targets worked out once for all rows. Each minibatch must get its own rows'
values (rows are shuffled, the last batches are smaller): a mix-up would train on wrong targets without an error."""
import copy, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import torch, torch.nn as nn
from aux_losses import AuxSum, BeliefAux
from belief import NR, OFF_UNSEEN, OPP_REVEALED
from nets import Net
from ppo_update import autocast, ppo_update

ORC = max(OFF_UNSEEN, OPP_REVEALED) + 2 * NR + 8
NF, NA, COLS, N = ORC + 2 * NR, 40, (3, 4), 1003   # 1003 rows: neither batch size below divides it


class TableMagnet(nn.Module):
    """Log-probabilities that depend on a row's own contents only, to the last bit, whatever the batch: a table looked up by the row's number (features 0 and 1)."""
    def __init__(self):
        super().__init__()
        self.table = torch.randn(N, NA, generator=torch.Generator().manual_seed(5))

    def forward(self, x, m):
        assert (x[:, ORC:] == 0).all(), "the magnet must not see the hidden columns"
        return self.table[(x[:, 0] * 32 + x[:, 1]).long()].masked_fill(~m, -1e9), None


def rows():
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(N, NF, generator=g) < 0.1).float()
    k = torch.arange(N); x[:, 0] = k // 32; x[:, 1] = k % 32
    x[:, 3] = (torch.rand(N, generator=g) < 0.3).float(); x[:, 4] = (torch.rand(N, generator=g) < 0.3).float()
    x[:, OPP_REVEALED:OPP_REVEALED + NR] = 0; x[:, OFF_UNSEEN + NR:OFF_UNSEEN + 2 * NR] = torch.randint(1, 5, (N, NR), generator=g).float() / 4
    x[:, ORC:ORC + NR] = (torch.rand(N, NR, generator=g) < 0.05).float() / 4; x[:, ORC + NR:] = 0
    m = torch.rand(N, NA, generator=g) < 0.3; m[:, 0] = True
    return x, m, torch.multinomial(m.float(), 1, generator=g).squeeze(1), -torch.rand(N, generator=g), torch.rand(N, generator=g) * 2 - 1


def update(once, aux=True, magnet=None, batch=128, wrap=lambda a: a):
    x, m, a, lp, g = rows(); stats = [0.0, 0.0, 0.0]
    torch.manual_seed(2); net = Net(NF, NA, 32, 2); net.bel = nn.Linear(32, NR)
    guesser = wrap(BeliefAux(0.5, ORC, COLS, stats)) if aux else None
    torch.manual_seed(3)
    out = ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), magnet or TableMagnet(), N, lambda i: (x[i], m[i]), a, lp, g, g, clip=0.2, alpha=0.5,
                     epochs=2, batch=batch, dev=torch.device("cpu"), ac=autocast(torch.device("cpu"), "fp32"), hide_from=ORC, aux=guesser, once=once)
    return net.state_dict(), out, stats


def same(p, q):
    return all(torch.equal(p[0][k], q[0][k]) for k in p[0]) and p[1] == q[1] and p[2] == q[2]


def test_the_same_update_to_the_last_bit():
    for batch in (128, 1003, 50):
        base = update(0, batch=batch)
        assert base[2][2] > 50, "the guesser has cards to guess"
        for once in (400, N, 5000, 1):
            assert same(base, update(once, batch=batch)), (batch, once)


def test_without_the_guesser_and_with_an_auxiliary_loss_that_cannot_store():
    assert same(update(0, aux=False), update(400, aux=False))
    assert same(update(0), update(400, wrap=lambda a: AuxSum([a])))


def test_a_wrong_row_would_show():
    """The comparison above can fail: a magnet with two rows swapped, or targets a place off, change the result."""
    base = update(0); swapped = TableMagnet(); swapped.table[[10, 11]] = swapped.table[[11, 10]]
    assert not same(base, update(400, magnet=swapped))

    class Off(BeliefAux):
        def pick(self, i):
            super().pick(i); self.place = (self.place + 1) % len(self.hidden)
    assert not same(base, update(400, wrap=lambda a: Off(a.weight, a.oracle_from, a.cols, a.stats)))


def test_the_guessers_targets_are_the_same_bits():
    x, *_ = rows(); one = BeliefAux(0.5, ORC, COLS, [0.0] * 3); one.store([x[:400], x[400:800], x[800:]])
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(9))
    for b in range(0, N, 128):
        i = perm[b:b + 128]; each = BeliefAux(0.5, ORC, COLS, [0.0] * 3); each.prepare(x[i]); one.pick(i)
        assert torch.equal(each.rows.nonzero().squeeze(1), one.pos)
        assert torch.equal(each.hidden[each.rows], one.hidden[one.place]) and torch.equal(each.redraw(each.unseen[each.rows]), one.prior[one.place])


def test_a_smaller_last_minibatch_runs_the_magnet_itself():
    seen = []

    class Watched(TableMagnet):
        def forward(self, x, m):
            seen.append(len(x)); return super().forward(x, m)
    update(400, magnet=Watched())
    assert seen == [400, 400, 203, N % 128, N % 128], seen


def test_a_real_magnet_differs_by_rounding_only():
    torch.manual_seed(4); magnet = Net(NF, NA, 32, 2).eval()
    p, q = update(0, magnet=magnet), update(400, magnet=magnet)
    assert max((p[0][k] - q[0][k]).abs().max().item() for k in p[0]) < 1e-4 and abs(p[1]["mean_kl"] - q[1]["mean_kl"]) < 1e-5 and p[2][2] == q[2][2]
