"""python/graph_step.py: the step ppo_update can record as one CUDA graph must be ppo_update's own step. Here on the CPU, without a graph (the same function takes each step);
the recorded one is compared on real rows on the GPU by the check in job 1229g."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn
from aux_losses import BeliefAux
from belief import NR
from graph_step import GraphStep
from nets import Net
from ppo_update import autocast, ppo_update
from test_update_once import COLS, N, NA, NF, ORC, TableMagnet, rows

CPU = torch.device("cpu")


def sparse(x):
    at = x.nonzero(); ptr = torch.zeros(len(x) + 1, dtype=torch.long); ptr[1:] = (x != 0).sum(1).cumsum(0)
    return ptr, at[:, 1].int(), x[at[:, 0], at[:, 1]].half()


def update(graph, batch=128, guesser=True, room=None, critic=False, live=False):
    from hub import densify
    x, m, a, lp, g = rows(); fs = sparse(x); stats = [0.0, 0.0, 0.0]; adv = g.flip(0)
    torch.manual_seed(2); net = Net(NF, NA, 32, 2); net.bel = nn.Linear(32, NR); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    c = Net(NF, NA, 32, 2) if critic else None; opt_c = torch.optim.Adam(c.parameters(), lr=2e-3) if critic else None
    ac = autocast(CPU, "fp32"); step = None
    if graph:
        step = GraphStep(net, opt, batch=batch, clip=0.2, alpha=0.5, value_coef=0.5, max_grad_norm=1.0, ac=ac, hide_from=ORC, dev=CPU, critic=c, opt_c=opt_c, live=live, capture=False)
        if room is not None:
            begin = step.start
            def start(*k): begin(*k); step.need = room
            step.start = start
    torch.manual_seed(3); outs = []
    for _ in range(2):   # two updates: the second uses the first one's step again
        aux = BeliefAux(0.5, ORC, COLS, stats) if guesser else None
        if step: step.rows(fs, m, NF)
        outs.append(ppo_update(net, opt, TableMagnet(), N, lambda i: (densify(fs, i, NF), m[i]), a, lp, g, adv, clip=0.2, alpha=0.5, epochs=2, batch=batch, dev=CPU, ac=ac, hide_from=ORC,
                               critic=c, opt_c=opt_c, aux=aux, once=400, graph=step))
    return {**net.state_dict(), **({f"critic.{k}": v for k, v in c.state_dict().items()} if critic else {})}, outs, stats, step


def near(p, q, tol=2e-5):
    for k in p[0]: assert (p[0][k] - q[0][k]).abs().max() < tol, k
    for x, y in zip(p[1], q[1]):
        assert x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-4 for k in x), (x, y)
    assert all(abs(x - y) <= 1e-4 * max(1, abs(x)) for x, y in zip(p[2], q[2])), (p[2], q[2])


def test_the_same_step():
    for guesser in (True, False):
        a, b = update(False, guesser=guesser), update(True, guesser=guesser)
        near(a, b)
        assert b[3].steps == 2 * 2 * (N // 128) - 1, "all full minibatches but the first, which makes the optimizer's state"
        assert not guesser or a[2][2] > 50


def test_the_exploiters_step_with_a_critic():
    for guesser in (True, False):
        a, b = update(False, guesser=guesser, critic=True), update(True, guesser=guesser, critic=True)
        near(a, b)
        assert b[3].steps == 2 * 2 * (N // 128) - 1
        plain = update(False, guesser=guesser)
        assert any((a[0][k] != plain[0][k]).any() for k in plain[0]) is False, "the critic does not touch the policy"
        assert (a[0]["critic.v.weight"] - b[0]["critic.v.weight"]).abs().max() < 2e-5


def test_only_the_used_columns():
    from hub import live_columns
    for critic in (False, True):
        a, b = update(False, critic=critic, live=False), update(True, critic=critic, live=True)
        near(a, b); assert b[3].live and b[3].steps == 2 * 2 * (N // 128) - 1
    y = torch.zeros(5, 40); y[1, 9] = 1; y[2, 30] = 2; p, h = live_columns(sparse(y), 40, 2, 20)
    assert p.tolist() == [0, 1, 9] and h.tolist() == [30]
    step = b[3]; step.nf, step.hide, step.widths, step.columns = 40, 20, [6, 4], None; step._place((p, h))
    assert step.columns.tolist() == [0, 1, 9, 2, 3, 4, 30, 20, 21, 22] and step.place[9] == 2 and step.place[30] == 6 and step.place[25] == 10


def test_minibatches_with_too_many_hands_take_the_usual_step():
    a, b = update(False), update(True, room=3)
    near(a, b); assert b[3].steps < 2 * 2 * (N // 128) - 1


def test_nothing_of_the_step_before_is_alive_when_recording():
    """PyTorch refuses to record a backward pass while a node of an earlier one lives (job 1229g): no tensor with a history may be left when the recording begins."""
    import gc, warnings
    left, record = [], GraphStep._record
    def spy(self):
        self.net.last_h = None   # as _record itself does first
        gc.collect()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            left.append(sum(isinstance(o, torch.Tensor) and o.grad_fn is not None for o in gc.get_objects()))
        record(self)
    GraphStep._record = spy
    try: update(True); update(True, critic=True)
    finally: GraphStep._record = record
    assert left and not any(left), left


def test_a_wrong_step_would_show():
    a, b = update(False), update(True, guesser=False)
    try: near(a, b)
    except AssertionError: return
    raise AssertionError("the comparison misses a step without the guesser's loss")
