"""The PPO + magnet update shared by the full-game trainer (python/full_stream.py) and the mini-game trainer
(python/mini_selfplay.py), so a result on the mini-game is a result about the update the league runs.

One update, given a buffer of decisions played by the current policy (recorded log-probabilities and, for GAE,
values), is `epochs` passes over random minibatches of:

    loss = PPO clipped policy gradient + alpha * KL(pi || magnet) + value_coef * MSE(value head, target) [+ aux]

with gradient-norm clipping (max_grad_norm) and the given autocast precision. Optionally a separate critic
network (the full game's oracle critic, which sees hidden information) takes its own step on each minibatch
first; the policy then sees the minibatch with the hidden columns zeroed (hide_from).

Advantages: either target - value head (the default, gae_lambda 1) or GAE(lambda) over each player's decisions
in a game (`gae`), bootstrapped from values recorded at play time (the policy's value head or the critic).

Also here: the precision settings (`set_precision`, `autocast`), the weight EMA (`Ema`) and the magnet refresh
(`refresh_magnet`). The network is any module whose forward(x, mask) returns (masked logits, value).
"""
import contextlib, os
import numpy as np
import torch
import torch.nn.functional as F

import capture_lock


PRECISIONS = ["fp32", "tf32", "bf16", "bf16-critic"]


def pick_device():
    """The device the trainers use: an NVIDIA GPU, else a Mac's GPU (Metal, "mps"), else the CPU. YOMI_DEVICE names one."""
    env = os.environ.get("YOMI_DEVICE")
    if env:
        return torch.device(env)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    """Wait until the device has finished what it was given (for timing)."""
    if dev.type == "cuda":
        with capture_lock.held():   # not while the hub in this process records a graph
            torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def free_cache(dev):
    """Hand cached, unused device memory back."""
    if dev.type == "cuda":
        with capture_lock.held():
            torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def set_precision(precision):
    """Global matmul settings for a precision: anything but fp32 allows TF32 tensor-core matmuls."""
    if precision != "fp32":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def autocast(dev, precision):
    """The update's autocast factory ac(critic=False): bf16 everywhere for 'bf16'; for 'bf16-critic' only the critic's
    passes; otherwise off."""
    def ac(critic=False):
        return torch.autocast(dev.type, dtype=torch.bfloat16,
                              enabled=precision == "bf16" or (critic and precision == "bf16-critic"))
    return ac


class GaeRows:
    """gae on the device, to the same bytes (2026-12-30, speed): on the CPU it took 0.02 s of an update with the GPU waiting. Made before the critic's pass, since it reads one number back (the
    longest sequence), and called after it, when nothing has to be read back any more."""

    def __init__(self, key, actor, dev):
        k = torch.from_numpy(np.asarray(key, np.int64)).to(dev) * 4 + torch.from_numpy(np.asarray(actor, np.int64)).to(dev)   # actor is 0 or 1, key under 2^40
        k, self.order = torch.sort(k, stable=True); n = len(k); at = torch.arange(n, device=dev)   # by game, then player, then row
        new = torch.ones(n, dtype=torch.bool, device=dev); new[1:] = k[1:] != k[:-1]               # first decision of a sequence
        self.last = torch.ones(n, dtype=torch.bool, device=dev); self.last[:-1] = new[1:]          # last decision of a sequence
        self.sid = new.cumsum(0) - 1
        end = torch.where(self.last, at, n).flip(0).cummin(0).values.flip(0)                       # the row of a sequence's last decision
        self.back = end - at                                                                       # steps back from it
        self.n, self.sequences, self.longest = n, *(int(x) + 1 for x in torch.stack([self.sid[-1], self.back.max()]).tolist())

    def __call__(self, ret, v, lam):
        """(advantages, value targets) as tensors, from results and values as float32 tensors."""
        vs, rs = v[self.order], ret[self.order]
        nxt = torch.cat([vs[1:], vs.new_zeros(1)])
        D = vs.new_zeros((self.longest, self.sequences)); D[self.back, self.sid] = torch.where(self.last, rs - vs, nxt - vs)
        lam32 = float(np.float32(lam)); g = vs.new_zeros(self.sequences)
        for row in D.unbind(0):
            g = row + g * lam32   # two steps, as NumPy takes them: one fused step would round differently
            row.copy_(g)
        adv = torch.empty_like(vs); adv[self.order] = D[self.back, self.sid]
        return adv, adv + v


def gae(key, actor, ret, v, lam):
    """GAE(lambda), gamma 1, over each (game, player) sequence of decisions in play order. The only reward is the
    result at the end. Returns (advantages, value targets). Rows of one (key, actor) must be in play order by index.
    Every sequence is stepped back from its last decision at once (a loop over the longest sequence's length, not over
    all rows), in float32 with the same operations as gae_loop, so the results are bit-identical to it."""
    n = len(ret)
    adv = np.zeros(n, np.float32)
    if n == 0:
        return adv, adv + v
    order = np.lexsort((np.arange(n), actor, key))
    ks, as_ = key[order], actor[order]
    new = np.ones(n, bool); new[1:] = (ks[1:] != ks[:-1]) | (as_[1:] != as_[:-1])      # first decision of a sequence
    last = np.ones(n, bool); last[:-1] = new[1:]                                        # last decision of a sequence
    first_idx = np.flatnonzero(new); sid = np.cumsum(new) - 1
    length = np.diff(np.append(first_idx, n))
    pos = np.arange(n) - first_idx[sid]
    vs = np.asarray(v, np.float32)[order]; rs = np.asarray(ret, np.float32)[order]
    nxt = np.empty(n, np.float32); nxt[:-1] = vs[1:]; nxt[-1] = 0
    delta = np.where(last, rs - vs, nxt - vs).astype(np.float32)                        # a sequence's last row: result - value
    j = length[sid] - 1 - pos                                                           # steps back from the last decision
    D = np.zeros((len(first_idx), int(length.max())), np.float32); D[sid, j] = delta
    lam32 = np.float32(lam); g = np.zeros(len(first_idx), np.float32)
    for jj in range(D.shape[1]):
        g = D[:, jj] + lam32 * g
        D[:, jj] = g
    adv[order] = D[sid, j]
    return adv, adv + v


def gae_loop(key, actor, ret, v, lam):
    """The row-by-row reference of gae (kept for python/ppo_update_check.py)."""
    n = len(ret)
    order = np.lexsort((np.arange(n), actor, key))
    adv = np.zeros(n, np.float32)
    nxt_k = nxt_a = None; g = 0.0; v_next = 0.0
    for t in order[::-1]:
        if key[t] != nxt_k or actor[t] != nxt_a:     # last decision of a sequence
            delta = ret[t] - v[t]; g = delta
        else:
            delta = v_next - v[t]; g = delta + lam * g
        adv[t] = g; v_next = v[t]; nxt_k, nxt_a = key[t], actor[t]
    return adv, adv + v


class Ema:
    """Exponential moving average of a network's weights (float32 copies), updated once per iteration."""
    def __init__(self, net, decay):
        self.decay = decay
        self.sd = {k: v.detach().clone().float() for k, v in net.state_dict().items()}

    def update(self, net):
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if k not in self.sd:   # a head added after the EMA was made (--cf-aux)
                    continue
                if v.dtype.is_floating_point:
                    self.sd[k].mul_(self.decay).add_(v.float(), alpha=1 - self.decay)
                else:
                    self.sd[k].copy_(v)

    def state_dict(self):
        return {k: v.clone() for k, v in self.sd.items()}


def refresh_magnet(magnet, net):
    """Magnet := current weights (an auxiliary hand-guesser head, bel.*, is not part of the magnet)."""
    magnet.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith(("bel.", "cf."))})


class GradNoise:
    """Gradient noise scale B_simple = tr(Sigma) / |G|^2 (McCandlish et al. 2018, "An Empirical Model of Large-Batch
    Training"), measured on the first epoch of each update: the small batch is one minibatch, the big batch is the mean of
    that epoch's minibatches. B_simple is roughly the batch size past which bigger batches stop paying off; at a fixed
    batch, a larger B_simple means noisier steps and a lower best learning rate. "pg" is the policy-gradient term alone
    (an extra backward pass), "all" the whole loss (policy + KL + value + aux). ppo_update(gns=...) adds gns_* keys."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.s = {}; self.q = {}; self.k = {}; self.rows = {}

    def add(self, name, grads, rows):
        g = torch.cat([x.detach().float().flatten() for x in grads if x is not None])
        self.s[name] = g.clone() if name not in self.s else self.s[name].add_(g)
        self.q[name] = self.q.get(name, 0.0) + float(g.square().sum())
        self.k[name] = self.k.get(name, 0) + 1; self.rows[name] = self.rows.get(name, 0) + rows

    def result(self):
        out = {}
        for name, k in self.k.items():
            if k < 2:
                continue
            B = self.rows[name]; b = B / k
            gb2 = self.q[name] / k; gB2 = float((self.s[name] / k).square().sum())
            G2 = (B * gB2 - b * gb2) / (B - b); trS = (gb2 - gB2) / (1 / b - 1 / B)
            out.update({f"gns_{name}_B": trS / G2 if G2 > 0 else float("inf"), f"gns_{name}_G2": G2,
                        f"gns_{name}_trS": trS, f"gns_{name}_minibatch": b, f"gns_{name}_k": k})
        self.reset()
        return out


@torch.no_grad()
def before_epochs(magnet, n, get_batch, rows, dev, ac, hide_from, aux):
    """ppo_update(once=rows): the magnet's log-probabilities of all n rows, in row order, and whether aux (None: no) has stored its targets."""
    logps = []

    def batches():
        for b in range(0, n, rows):
            x, m = get_batch(torch.arange(b, min(b + rows, n), device=dev))
            yield x
            if hide_from:
                x = x.clone(); x[:, hide_from:] = 0
            with ac():
                logps.append(F.log_softmax(magnet(x, m)[0], -1))
    if aux is not None:
        aux.store(batches())
    else:
        for _ in batches():
            pass
    return torch.cat(logps), aux is not None


def ppo_update(net, opt, magnet, n, get_batch, A, LPo, G, ADV=None, *, clip, alpha, epochs, batch, dev,
               ac=None, value_coef=0.5, max_grad_norm=1.0, critic=None, opt_c=None, hide_from=0, aux=None,
               grad_hook=None, QA=None, PO=None, gns=None, once=0, graph=None, magnet_logps=None):
    """One PPO update over n recorded decisions.

    get_batch(i) -> (x, m): features and legal mask of rows i (a device index tensor).
    A, LPo: chosen action and its log-probability under the playing policy; G: value targets (the result, or the
    GAE targets); ADV: advantages, or None for G - value head.
    critic/opt_c: a separate critic stepped on each minibatch (MSE to G) before the policy; then aux.prepare(x) is
    called and columns from hide_from on are zeroed for the policy. aux.loss(net) is added inside the autocast after
    the policy's forward pass. grad_hook(net) runs after backward, before clipping. gns: a GradNoise, fed on the
    first epoch (adds gns_* keys to the result; None changes nothing).
    QA, PO (all-actions variant): advantages of every action [n, actions] and the playing policy's probabilities
    [n, actions]; the policy term is then the PPO surrogate in expectation over the playing policy,
    -sum_a PO(a) min(r_a QA_a, clip(r_a) QA_a) with r_a = pi(a) / PO(a), instead of its one-sample estimate.
    once (rows a batch, 0: off): the magnet's log-probabilities and the hand guesser's targets, which stay the same all
    update, are worked out for all rows before the first epoch and looked up by each minibatch, instead of again in every
    epoch. The targets are the same bits; the magnet's may round differently, as with any other batch size (2026-12-27, speed).
    An epoch's last, smaller minibatch still runs the magnet itself: bf16 products of about 1,000 rows come out differently from
    those of 2,000 and more (job 1229d), which cancels in the KL only when the net and the magnet have the same batch size.
    graph (with once): a graph_step.GraphStep that has this update's rows; it takes the full minibatches' steps as one recorded piece of GPU work.
    magnet_logps (with once): the magnet's log-probabilities of all rows, where one_pass.passes has worked them out; aux has stored its targets then.
    Returns the last minibatch's {"kl", "entropy"} (as floats) plus means over all minibatches.
    """
    ac = ac or (lambda critic=False: contextlib.nullcontext())
    sums = {"pg": 0.0, "kl": 0.0, "entropy": 0.0, "value_loss": 0.0}; nb = 0
    stored = aux is not None if magnet_logps is not None else None
    if once:
        if magnet_logps is None: magnet_logps, stored = before_epochs(magnet, n, get_batch, once, dev, ac, hide_from, aux if hasattr(aux, "store") else None)
        if graph is not None:
            graph.start(A, LPo, G, ADV, magnet_logps, aux)
    else:
        graph = None
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        if graph is not None:
            graph.epoch(perm)
        for b in range(0, n, batch):
            i = perm[b:b + batch]
            if graph is not None and graph.run(i, b // batch):
                kl, ent = graph.last; nb += 1; continue
            x, m = get_batch(i)
            if critic is not None:
                with ac(critic=True):
                    vc = critic(x, m)[1]; lc = F.mse_loss(vc.float(), G[i])
                opt_c.zero_grad(); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm); opt_c.step()
            if stored:
                aux.pick(i)
            elif aux is not None:
                aux.prepare(x)
            if hide_from:
                x = x.clone(); x[:, hide_from:] = 0   # the policy sees public inputs only
            with ac():
                logits, v = net(x, m)
                lb = aux.loss(net) if aux is not None else 0.0
                logp = F.log_softmax(logits, -1)
                lp = logp.gather(1, A[i][:, None]).squeeze(1)
                adv = G[i] - v.detach() if ADV is None else ADV[i]
                if QA is None:
                    ratio = (lp - LPo[i]).exp()
                    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                else:   # all actions: expected surrogate under the playing policy
                    po, qa = PO[i], QA[i]
                    r = torch.where(po > 0, (logp - torch.log(po.clamp_min(1e-30))).exp(), torch.zeros_like(po))
                    pg = -(po * torch.min(r * qa, r.clamp(1 - clip, 1 + clip) * qa) * m).sum(-1).mean()
                with torch.no_grad():
                    mlogp = magnet_logps[i] if once and len(i) == batch else F.log_softmax(magnet(x, m)[0], -1)   # an epoch's last, smaller minibatch: as the net's own pass, see once
                pi = logp.exp()
                kl = (pi * (logp - mlogp) * m).sum(-1).mean()
                ent = -(pi * logp * m).sum(-1).mean()
                vl = F.mse_loss(v, G[i])
                loss = pg + alpha * kl + value_coef * vl + lb
            probe = gns is not None and ep == 0
            if probe:
                params = [p_ for p_ in net.parameters() if p_.requires_grad]
                gns.add("pg", torch.autograd.grad(pg, params, retain_graph=True, allow_unused=True), len(i))
            opt.zero_grad(); loss.backward()
            if probe:
                gns.add("all", [p_.grad for p_ in params], len(i))
            if grad_hook is not None:
                grad_hook(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            opt.step()
            with torch.no_grad():
                sums["pg"] += pg.detach(); sums["kl"] += kl.detach(); sums["entropy"] += ent.detach(); sums["value_loss"] += vl.detach()
            nb += 1
            if graph is not None:   # nothing of this step's autograd graph may live on: a recording would meet its nodes, which belong to another stream (job 1229g)
                kl, ent = kl.detach(), ent.detach()
                logits = v = lb = logp = lp = ratio = pg = pi = vl = loss = net.last_h = None
                if critic is not None: vc = lc = critic.last_h = None
    if graph is not None:
        graph.finish(sums)
    out = {"kl": kl.item(), "entropy": ent.item()} if nb else {}
    out.update({f"mean_{k}": float(v) / nb for k, v in sums.items()} if nb else {})
    if gns is not None:
        out.update(gns.result())
    return out
