"""One training step recorded as a CUDA graph and replayed for every minibatch (YOMI_STEP_GRAPH=1, 2026-12-27, speed).

A step of ppo_update is about 370 GPU operations, each launched from Python or from the backward pass's thread. Beside the next games a launch costs 33-39 us, so the GPU
stood idle about half of the update (job 1229b). A CUDA graph holds the same operations, by the same kernels, and is launched once. (torch.compile, dropped on 2026-12-26, writes new
kernels, which rounded differently.)

Only the plain update of the loops is recorded: the policy with --belief-aux, targets and the magnet worked out once (YOMI_UPDATE_ONCE), no gradient hook, no noise scale; and, for the
exploiters, the separate critic's step before it (2026-12-28).
ppo_update runs everything else as before: other set-ups, an epoch's last smaller minibatch, and a minibatch with more hands to guess than there is room for.

The guesser's rows differ in number from minibatch to minibatch, and a graph has fixed shapes, so they are padded with rows without hidden cards, whose loss and gradient are zero. That is
the only difference in the arithmetic, and it changes no more than rounding.

live (YOMI_LIVE_COLUMNS=1, 2026-12-30): an update's rows use about 1,500 of the 2,795 input columns; the rest are zero in every row, so they add nothing to the first layer and get no
gradient. The step then works on the used columns only: their weights are taken out, and their gradient goes back to its place in the full matrix, which the optimizer steps as before."""
import collections

import torch
import torch.nn.functional as F

import capture_lock
from hub import densify_into, live_columns


class GraphStep:
    """run(i) takes one step on rows i (True), or returns False if the caller must take it. start(...) once an update, finish() after it."""

    def __init__(self, net, opt, *, batch, clip, alpha, value_coef, max_grad_norm, ac, hide_from, dev, critic=None, opt_c=None, live=False, capture=True, ahead=False, cap=0, xtype=torch.float32):
        self.critic, self.opts = critic, [opt] if critic is None else [opt_c, opt]
        self.net, self.opt, self.batch, self.ac, self.dev, self.hide = net, opt, batch, ac, dev, hide_from
        self.clip, self.alpha, self.value_coef, self.max_norm = clip, alpha, value_coef, max_grad_norm
        self.live = live and type(net.body[0]).__name__ == "PadLinear" and not hasattr(net, "act") and hide_from > 0   # the move head reads x's columns by number
        self.widths = None       # live: how many public and hidden columns the recording has room for
        self.capture = capture   # False: runs the same step without a graph (the CPU tests)
        self.graph, self.room, self.lrs, self.hidden = None, 0, None, None
        self.recorded = self.steps = 0
        self.ahead = ahead       # an epoch's sizes are read back once (epoch) and not in every step, so that Python never waits for the GPU between steps
        self.cap, self.sent = cap if capture and dev.type == "cuda" else 0, collections.deque()   # cap: the most steps handed to the GPU and not done yet (0: no limit); see _hold
        self.sizes, self.xtype = None, xtype   # xtype: the inputs' precision; bfloat16 saves autocast a copy a step, to the same bits
        self.used = None         # rows(): one_pass.used_columns, if known already

    def rows(self, features, legal, nf, used=None):
        """This update's rows, before ppo_update: hub.decode_rows' sparse features, the legal moves, the input width."""
        self.features, self.legal, self.nf, self.used = features, legal, nf, used

    def start(self, A, LPo, G, ADV, magnet_logps, aux):
        """The rest of them, from ppo_update. aux: the BeliefAux with its targets stored, or None."""
        self.src = dict(m=self.legal, a=A, lpo=LPo, g=G, adv=ADV, mlogp=magnet_logps)
        self.aux = aux
        need = 0
        if aux is not None:
            share = float((aux.at >= 0).float().mean())
            need = min(self.batch, (int(share * self.batch + 6 * (share * self.batch) ** 0.5) + 256) // 256 * 256)   # six standard deviations of a random minibatch's count
        if self.graph is not None and (need > self.room or (aux is None) != (self.hidden is None) or self.lrs != self._lrs()):
            with capture_lock.held(): self.graph = None   # recorded again; dropping the old one gives its memory back
        if self.live:
            ad = getattr(self.net, "ad", None)   # the adapters read who plays whom from the first columns
            parts = live_columns(self.features, self.nf, 2 * ad.nc + 2 * ad.ng if ad is not None else 0, self.hide, self.used)
            limits = (self.hide, self.nf - self.hide)
            if self.critic is None: parts, limits = parts[:1], limits[:1]   # the policy never sees the hidden ones
            if self.graph is not None and any(len(p) > w for p, w in zip(parts, self.widths)):
                with capture_lock.held(): self.graph = None
            if self.graph is None:
                self.widths = [min(n, (len(p) + 127) // 64 * 64) for p, n in zip(parts, limits)]
                self.columns = None
            self._place(parts)
        self.need = need
        if self.graph is not None:
            self.sums.zero_(); self.guess_sums.zero_()

    def _place(self, parts):
        """Fills the recording's column list: each part's used columns, then unused ones of the same part up to its width."""
        used = torch.zeros(self.nf, dtype=torch.bool, device=self.dev)
        for p in parts: used[p] = True
        free = (~used).nonzero().squeeze(1); out = []
        for k, (p, w) in enumerate(zip(parts, self.widths)):
            spare = free[free < self.hide] if k == 0 else free[free >= self.hide]
            out += [p, spare[:w - len(p)]]
        columns = torch.cat(out); k = len(columns)
        if self.columns is None: self.columns = columns
        else: self.columns.copy_(columns)
        self.place = torch.full((self.nf,), k, dtype=torch.long, device=self.dev)   # the others: a column past the end, which nothing reads
        self.place[columns] = torch.arange(k, device=self.dev)

    def epoch(self, perm):
        """The next epoch's row order: how many values and hands to guess each full minibatch has, for run(i, k)."""
        self.sizes = None; full = len(perm) // self.batch
        if not self.ahead or not full: return
        i = perm[:full * self.batch]; rowptr = self.features[0]
        tot = (rowptr[i + 1] - rowptr[i]).view(full, -1).sum(1)
        if self.aux is None:
            self.sizes = tot.tolist(), None, None, None; return
        at = self.aux.at[i]; pos = (at >= 0).nonzero().squeeze(1); hands = (at >= 0).view(full, -1).sum(1)
        tot, hands = torch.stack((tot, hands)).tolist(); ends = [0]
        for h in hands: ends.append(ends[-1] + h)
        self.sizes = tot, ends, pos % self.batch, at[pos]

    def _lrs(self):
        return [g["lr"] for o in self.opts for g in o.param_groups]

    def _ready(self):
        """Whether the optimizers have their state: they make it in their first step, which must not be part of the recording."""
        if self.critic is not None:   # its policy head never gets a gradient, so never a state
            state = self.opts[0].state
            if not state or not all(p.grad is None or "step" in state.get(p, ()) for p in self.critic.parameters()): return False
        return all("step" in self.opt.state.get(p, ()) for name, p in self.net.named_parameters() if p.requires_grad and (self.aux is not None or not name.startswith("bel.")))

    def _record(self):
        n, nf, dev, s = self.batch, self.nf, self.dev, self.src
        self.room = self.need
        self.x = torch.zeros(n, sum(self.widths) + 64 if self.live else nf, device=dev, dtype=self.xtype)
        self.into = {k: torch.zeros((n, *t.shape[1:]), dtype=t.dtype, device=dev) for k, t in s.items()}
        self.hidden = None
        if self.aux is not None:
            nr = self.aux.hidden.shape[1]
            self.pos = torch.zeros(self.room, dtype=torch.long, device=dev)
            self.hidden, self.prior = torch.zeros(self.room, nr, device=dev), torch.zeros(self.room, nr, device=dev)
        self.sums, self.guess_sums = torch.zeros(4, device=dev), torch.zeros(3, device=dev, dtype=torch.float64 if dev.type != "mps" else torch.float32)
        self.last = torch.zeros(2, device=dev)
        self.lrs = self._lrs()
        self.net.last_h = None   # the step before's: PyTorch refuses to record while its autograd graph lives (ppo_update lets go of the rest)
        if self.critic is not None: self.critic.last_h = None
        for o in self.opts: o.zero_grad(set_to_none=True)   # the gradients then live in the graph's own memory
        if not self.capture:
            self.graph = self._step; return
        groups = [g for o in self.opts for g in o.param_groups]; old = [g["capturable"] for g in groups]
        for g in groups: g["capturable"] = True   # while recording only; the fused step's counters are on the GPU either way
        graph = torch.cuda.CUDAGraph()
        try:
            with capture_lock.held(), torch.cuda.graph(graph, capture_error_mode="thread_local"):   # the hub launches meanwhile, but neither records nor allocates
                self._step()
        finally:
            for g, c in zip(groups, old): g["capturable"] = c
        self.net.last_h = None   # the recording's
        if self.critic is not None: self.critic.last_h = None
        self.graph = graph.replay; self.recorded += 1

    def _step(self):
        if not self.live:
            return self._take(self.x, self.x)
        first = [self.net.body[0]] + ([self.critic.body[0]] if self.critic is not None else []); w = self.widths[0]
        try:
            first[0].live = self.columns[:w]
            if self.critic is not None: first[1].live = self.columns
            self._take(self.x[:, :w], self.x[:, :len(self.columns)])
        finally:
            for f in first: f.live = None

    def _take(self, x, x_critic):
        """ppo_update's step on the fixed inputs, term by term in the same order."""
        t = self.into
        if not self.capture:
            for o in self.opts: o.zero_grad()
        if self.critic is not None:   # it sees the hidden columns, the policy after it does not
            with self.ac(critic=True):
                value = self.critic(x_critic, t["m"])[1]; lc = F.mse_loss(value.float(), t["g"])
            lc.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_norm)
            self.opts[0].step()
            if self.hide and not self.live:
                with torch.no_grad(): self.x[:, self.hide:] = 0
        with self.ac():
            logits, v = self.net(x, t["m"])
            lb = 0.0
            if self.hidden is not None:
                z = self.net.bel(self.net.last_h[self.pos]).float()
                loss = -(self.hidden * torch.log_softmax(z + self.prior, -1)).sum()
                cards = self.hidden.sum()
                with torch.no_grad():
                    self.guess_sums += torch.stack((loss, -(self.hidden * torch.log_softmax(self.prior, -1)).sum(), cards))
                lb = self.aux.weight * loss / cards.clamp_min(1)
            logp = F.log_softmax(logits, -1)
            lp = logp.gather(1, t["a"][:, None]).squeeze(1)
            ratio = (lp - t["lpo"]).exp()
            pg = -torch.min(ratio * t["adv"], ratio.clamp(1 - self.clip, 1 + self.clip) * t["adv"]).mean()
            pi = logp.exp()
            kl = (pi * (logp - t["mlogp"]) * t["m"]).sum(-1).mean()
            ent = -(pi * logp * t["m"]).sum(-1).mean()
            vl = F.mse_loss(v, t["g"])
            loss = pg + self.alpha * kl + self.value_coef * vl + lb
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_norm)
        self.opt.step()
        with torch.no_grad():
            self.sums += torch.stack((pg, kl, ent, vl)); self.last.copy_(torch.stack((kl, ent)))

    def run(self, i, b=None):
        if len(i) != self.batch or (self.graph is None and not self._ready()):
            return False   # the optimizer makes its state in its first step, which must not be part of the recording
        aux = self.aux; known = self.sizes if b is not None else None
        if aux is not None:
            if known:
                lo, hi = known[1][b], known[1][b + 1]; pos, place, k = known[2][lo:hi], known[3][lo:hi], hi - lo
            else:
                at = aux.at[i]; pos = (at >= 0).nonzero().squeeze(1); k = len(pos); place = at[pos]
            if k > (self.need if self.graph is None else self.room): return False
        if self.graph is None: self._record()
        densify_into(self.features, i, self.x, *((0, self.place) if self.live else (self.hide if self.critic is None else 0,)), tot=known[0][b] if known else None)
        for name, t in self.src.items(): torch.index_select(t, 0, i, out=self.into[name])
        if aux is not None:
            self.pos.zero_(); self.hidden.zero_(); self.prior.zero_()
            self.pos[:k] = pos; self.hidden[:k] = aux.hidden[place]; self.prior[:k] = aux.prior[place]
        self.graph(); self.steps += 1
        if self.cap: self._hold()
        return True

    def _hold(self):
        """Waits until at most cap - 1 steps are left on the GPU. With ahead nothing else holds Python back, and beside a full queue of steps the hub's launches took about six times as long (job 1296a)."""
        e = torch.cuda.Event(blocking=True); e.record(); self.sent.append(e)
        while len(self.sent) >= self.cap: self.sent.popleft().synchronize()

    def finish(self, sums):
        """Adds this update's sums (pg, kl, entropy, value_loss) to the caller's and the guesser's to its own."""
        self.sent.clear()
        if self.graph is None: self.src = self.features = self.legal = self.aux = self.sizes = self.used = None; return   # no step was recorded
        for k, v in zip(("pg", "kl", "entropy", "value_loss"), self.sums): sums[k] = sums[k] + v
        if self.aux is not None:
            for k, v in enumerate(self.guess_sums.tolist()): self.aux.stats[k] += v
        self.src = self.features = self.legal = self.aux = self.sizes = self.used = None   # this update's rows go
