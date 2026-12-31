"""python/one_pass.py: the passes before the steps on the used columns only give today's values, and GraphStep's epoch sizes (ahead) take the very same steps."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python")); sys.path.insert(0, os.path.join(ROOT, "tests"))
import torch
import graph_step, one_pass
from aux_losses import BeliefAux
from char_adapter import CharAdapters
from nets import Net
from ppo_update import autocast, before_epochs
from test_graph_step import CPU, near, sparse, update
from test_update_once import COLS, N, NA, NF, ORC, rows


def nets(adapters):
    torch.manual_seed(2); magnet, critic = Net(NF, NA, 32, 2, ln=True), Net(NF, NA, 32, 2)
    if adapters:
        magnet.ad = CharAdapters(32, 2, nc=5, ng=2); torch.nn.init.normal_(magnet.ad.B[0])
    return magnet, critic


def test_the_passes_give_todays_values():
    x, m, *_ = rows(); x[:, 700:900] = 0; fs = sparse(x); x = x.half().float()   # unused columns in the middle
    get, ac = (lambda i: (x[i], m[i])), autocast(CPU, "fp32")
    for adapters in (False, True):
        magnet, critic = nets(adapters)
        for step, critic_rows in ((400, 128), (N, 1000), (5000, 7)):
            old, new = BeliefAux(0.5, ORC, COLS, [0.0] * 3), BeliefAux(0.5, ORC, COLS, [0.0] * 3)
            want, _ = before_epochs(magnet, N, get, step, CPU, ac, ORC, old)
            with torch.no_grad(): value = critic(x, m)[1]
            used = one_pass.used_columns(fs, NF); assert not used[700:900].any() and used.sum() == (x != 0).any(0).sum()
            v, got = one_pass.passes(fs, m, NF, used, magnet=magnet, critic=critic, aux=new, ac=ac, hide=ORC, dtype=torch.float32, critic_rows=critic_rows, rows=step)
            assert (got - want).abs().max() < 2e-5 and (v - value).abs().max() < 2e-6 and len(v) == N
            assert (old.at >= 0).sum() > 20 and all(torch.equal(getattr(old, k), getattr(new, k)) for k in ("at", "hidden", "prior"))
            assert magnet.body[0].live is None and critic.body[0].live is None
            v, alone = one_pass.passes(fs, m, NF, used, magnet=magnet, critic=None, aux=None, ac=ac, hide=ORC, dtype=torch.float32, critic_rows=9, rows=step)
            assert v is None and (alone - want).abs().max() < 2e-5


def test_kept_ranges_stay_whole():
    used = torch.zeros(1000, dtype=torch.bool); used[::7] = True
    columns, public, place = one_pass.layout(used, 600, [(3, 40), (500, 517), (610, 660)])
    assert public % 64 == 0 and (len(columns) - public) % 64 == 0 and len(set(columns.tolist())) == len(columns)
    assert (columns[:public] < 600).all() and (columns[public:] >= 600).all() and set(used.nonzero().squeeze(1).tolist()) <= set(columns.tolist())
    for a, b in ((3, 40), (500, 517), (610, 660)):
        assert columns[place[a]:place[a] + b - a].tolist() == list(range(a, b))


def test_steps_ahead_are_the_same_steps():
    init, asked = graph_step.GraphStep.__init__, []
    def ahead(self, *a, **k): init(self, *a, **{**k, "ahead": True})
    fill = graph_step.densify_into
    def spy(*a, tot=None, **k): asked.append(tot); return fill(*a, tot=tot, **k)
    for critic in (False, True):
        for guesser in (True, False):
            for live in (False, True):
                a = update(True, guesser=guesser, critic=critic, live=live)
                graph_step.GraphStep.__init__, graph_step.densify_into = ahead, spy
                try: b = update(True, guesser=guesser, critic=critic, live=live)
                finally: graph_step.GraphStep.__init__, graph_step.densify_into = init, fill
                assert all(torch.equal(a[0][k], b[0][k]) for k in a[0]) and a[1] == b[1] and a[2] == b[2] and a[3].steps == b[3].steps
    assert asked and None not in asked


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"): f(); print("ok", name)
