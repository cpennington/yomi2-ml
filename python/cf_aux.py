"""--cf-aux: auxiliary heads trained on counterfactual rollouts (2026-12-20; src/Yomi.Headless/Counterfactual.cs).

A data file (selfplay-serve --cf-data, YOMI_CF_DATA with the hub) holds branched in-between decisions: per line game, phase, chosen action, "action:score ..." and the
sparse features of the decision. The score of an option is the mean (over rollout repeats, builtin-AI continuation) damage balance dealt minus taken over the next three combats.
Heads on the policy's last hidden layer predict, for each legal option, its score relative to the decision's average option (/10): "main" on phase 12 (the main phase:
done, exchange, power-up, gem storm, ability, ...) and "combo" on phase 31 (card play after a combat result). Each policy minibatch is accompanied by a minibatch of these rows
through the same trunk; the loss is the squared error over the options. Not part of the saved checkpoint (nets.py and ppo_update.refresh_magnet leave `cf.*` out).
"""
import numpy as np
import torch
import torch.nn as nn

HEADS = {"main": ("12",), "combo": ("31",)}
SCALE = 10.0


def make_heads(net, which):
    """net.cf: a zero-initialised linear head per kind in `which` (e.g. ["main"] or ["main", "combo"])."""
    net.cf = nn.ModuleDict({k: nn.Linear(net.pi.in_features, net.pi.out_features) for k in which})
    for h in net.cf.values():
        nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)


def load(paths, NA, held_games=0.1):
    """Rows of the data files: (phase, game id, rowptr/col/val of the features, Y [n, NA] option scores / SCALE relative to the mean option, V [n, NA] bool legal-and-measured, chosen)."""
    ph, game, cols, vals, ptr, Y, V, chosen = [], [], [], [], [0], [], [], []
    for fi, path in enumerate(paths):
        for line in open(path):
            f = line.rstrip("\n").split("\t")
            if len(f) < 5 or f[1] not in ("12", "31"): continue
            opts = [(int(a), float(v)) for a, v in (t.split(":") for t in f[3].split())]
            if len(opts) < 2: continue
            y = np.zeros(NA, np.float32); v = np.zeros(NA, bool)
            mean = np.mean([s for _, s in opts])
            for a, s in opts:
                if a < NA: y[a] = (s - mean) / SCALE; v[a] = True
            if v.sum() < 2: continue
            ij = [t.split(":") for t in f[4].split()]
            cols.append(np.array([int(i) for i, _ in ij], np.int32)); vals.append(np.array([float(x) for _, x in ij], np.float32))
            ptr.append(ptr[-1] + len(ij)); Y.append(y); V.append(v); ph.append(f[1]); game.append(f"{fi}/{f[0]}"); chosen.append(int(f[2]))
    return ph, game, np.array(ptr), np.concatenate(cols), np.concatenate(vals), np.array(Y), np.array(V), np.array(chosen)


class CFAux:
    """Same interface as BeliefAux (prepare(x) / loss(net) inside ppo_update) plus report(net): held-out quality of each head."""
    def __init__(self, paths, which, weight, NF, NA, dev, batch=512, held=0.1, distill=0.0, tau=3.0):
        ph, game, ptr, col, val, Y, V, chosen = load(paths, NA)
        n = len(ph); self.NF, self.NA, self.dev, self.w, self.batch, self.which = NF, NA, dev, weight, batch, list(which)
        games = sorted(set(game)); rng = np.random.default_rng(0); rng.shuffle(games)
        hg = set(games[:int(len(games) * held)])
        is_held = np.array([g in hg for g in game])
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        self.FS = (t(ptr).long(), t(col).int(), t(val).half())
        self.Y, self.V, self.chosen = t(Y), t(V), t(chosen).long()
        self.head_of = {}
        for k, phases in HEADS.items():   # all kinds, so policy_report works for a net with no heads
            if True:
                self.head_of[k] = torch.tensor([p in phases for p in ph], device=dev)
        held_t = torch.from_numpy(is_held).to(dev)
        self.train_idx = torch.nonzero(~held_t).squeeze(1); self.held_idx = torch.nonzero(held_t).squeeze(1)
        self.stats = {k: [0.0, 0] for k in which}
        self.distill, self.tau = distill, tau   # distill > 0: weight of the policy's own loss toward softmax(score / tau) over the measured options (tau in life points)
        print(f"cf-aux: {n:,} branched decisions ({int((~held_t).sum()):,} train, {int(held_t.sum()):,} held out by game); "
              + ", ".join(f"{k} {int((self.head_of[k] & ~held_t).sum()):,}" for k in which), flush=True)

    def prepare(self, x):
        pass

    def _forward(self, net, idx, mask_to_options=False):
        from hub import densify
        x = densify(self.FS, idx, self.NF)
        mask = self.V[idx] if mask_to_options else torch.ones(len(idx), self.NA, dtype=torch.bool, device=self.dev)
        self.logits = net(x, mask)[0]
        return net.last_h

    def _head_loss(self, net, idx, h, k):
        sel = self.head_of[k][idx]
        if not sel.any():
            return None, 0
        q = net.cf[k](h[sel]).float(); y = self.Y[idx][sel]; v = self.V[idx][sel]
        q = q - (q * v).sum(1, keepdim=True) / v.sum(1, keepdim=True)
        return (((q - y) ** 2) * v).sum() / v.sum(), int(sel.sum())

    def loss(self, net):
        idx = self.train_idx[torch.randint(len(self.train_idx), (self.batch,), device=self.dev)]
        h = self._forward(net, idx, self.distill > 0)
        total = 0.0
        if self.distill > 0:   # cross-entropy of the policy (restricted to the measured options) to the soft best option, on the main-phase and combo rows
            v = self.V[idx]; rows = self.head_of["main"][idx] | self.head_of["combo"][idx]
            if rows.any():
                lg = self.logits[rows].float().masked_fill(~v[rows], -1e9)
                tgt = torch.softmax((self.Y[idx][rows] * SCALE / self.tau).masked_fill(~v[rows], -1e9), 1)
                total = total + self.distill * (-(tgt * torch.log_softmax(lg, 1)).sum(1).mean())
        for k in self.which:
            l, n = self._head_loss(net, idx, h, k)
            if l is not None:
                total = total + self.w * l
                self.stats[k][0] += float(l.detach()) * n; self.stats[k][1] += n
        return total

    @torch.no_grad()
    def report(self, net):
        """Held-out per head: squared error against predicting 0 (the average option), how often the head's best option is the measured best, and how often the policy's own best option among the measured ones is."""
        out = {}
        for k in self.which:
            idx = self.held_idx[self.head_of[k][self.held_idx]]
            if len(idx) == 0: continue
            se = se0 = n = hit = chose = tot = 0
            for b in range(0, len(idx), 1024):
                i = idx[b:b + 1024]
                h = self._forward(net, i, True)
                q = net.cf[k](h).float(); y = self.Y[i]; v = self.V[i]
                q = q - (q * v).sum(1, keepdim=True) / v.sum(1, keepdim=True)
                se += float((((q - y) ** 2) * v).sum()); se0 += float(((y ** 2) * v).sum()); n += int(v.sum())
                qm = q.masked_fill(~v, -1e9); ym = y.masked_fill(~v, -1e9)
                hit += int((qm.argmax(1) == ym.argmax(1)).sum()); tot += len(i)
                chose += int((self.logits.argmax(1) == ym.argmax(1)).sum())
            out[k] = dict(r2=1 - se / se0, head_best=hit / tot, pol_best=chose / tot, n=tot)
        return out

    @torch.no_grad()
    def policy_report(self, net):
        """Held-out, per kind of decision: how often the policy's best legal-and-measured option is the measured best (random: share of 1/options)."""
        out = {}
        for k in HEADS:
            idx = self.held_idx[self.head_of[k][self.held_idx]]
            if len(idx) == 0: continue
            hit = rnd = 0.0
            for b in range(0, len(idx), 1024):
                i = idx[b:b + 1024]
                self._forward(net, i, True); v = self.V[i]; ym = self.Y[i].masked_fill(~v, -1e9)
                hit += float((self.logits.argmax(1) == ym.argmax(1)).sum()); rnd += float((1.0 / v.sum(1)).sum())
            out[k] = dict(policy_best=hit / len(idx), random=rnd / len(idx), n=len(idx))
        return out

    def train_stats(self):
        s = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in self.stats.items()}
        self.stats = {k: [0.0, 0] for k in self.which}
        return s
