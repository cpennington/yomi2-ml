"""Keeping a long-trained policy able to learn: measuring its dormant units (Dormancy), bringing them back (redo), and
shrinking and perturbing all its weights (shrink_perturb). None of them runs unless its flag is given
(--dormant-every, --redo-every, --sp-every).

Sokar et al. 2023, "The Dormant Neuron Phenomenon in Deep RL"; Ash & Adams 2020 (shrink and perturb).
"""
import torch
import torch.nn as nn


def shrink_perturb(net, shrink, noise):
    """Every weight := shrink * weight + noise * a fresh initialization of it (the periodic form of D'Oro et al. 2023).
    Done in place per leaf module with reset_parameters (no deepcopy: the net holds non-leaf tensors such as last_h).
    Parameters of other modules (e.g. zero-initialized adapters) are left as they are."""
    with torch.no_grad():
        for module in net.modules():
            is_leaf = module is not net and not any(True for _ in module.children())
            if not is_leaf or not hasattr(module, "reset_parameters"):
                continue
            params = [p for p in module.parameters(recurse=False) if p.requires_grad]
            if not params:
                continue
            old = [p.detach().clone() for p in params]
            module.reset_parameters()
            for p, before in zip(params, old):
                p.mul_(noise).add_(before, alpha=shrink)


class HiddenLayers:
    """A policy body layer by layer: Linear, plus the character adapters if the net has them, [LayerNorm,] ReLU
    (the same function as char_adapter.forward_body)."""

    def __init__(self, net):
        self.linears = [m for m in net.body if isinstance(m, nn.Linear)]
        self.norms = [m for m in net.body if isinstance(m, nn.LayerNorm)]
        self.adapters = getattr(net, "ad", None)

    def mask(self, x):
        """The adapter slots each input row uses (None without adapters)."""
        return None if self.adapters is None else self.adapters.mask(x)

    def adapted(self, j):
        return self.adapters is not None and j >= self.adapters.first

    def add_adapter(self, j, z, h, mask):
        return z + self.adapters.delta(j - self.adapters.first, h, mask) if self.adapted(j) else z

    def output(self, j, h, mask):
        """Layer j's output for its input h."""
        z = self.add_adapter(j, self.linears[j](h), h, mask)
        return torch.relu(self.norms[j](z) if self.norms else z)

    def normalized(self, j, units, h, mask):
        """The units' values in layer j after LayerNorm's mean and std, before its gain and shift."""
        linear = self.linears[j]
        z = self.add_adapter(j, h @ linear.weight.float().t() + linear.bias.float(), h, mask)
        return (z[:, units] - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, unbiased=False, keepdim=True) + self.norms[j].eps)


class Dormancy:
    """Dormant units of the policy body: a pre-hook on the net keeps the inputs of the next forward passes (up to
    `rows`), then result() recomputes each hidden layer's ReLU output on them. A unit's score is its mean activation
    divided by the layer's mean; dormant = score <= 0.025, dead = never active. Also the policy's weight norm.

    After result(): scores (one tensor per layer) and last_xs (the inputs), which redo() uses."""

    def __init__(self, net, rows=16384):
        self.net, self.rows = net, rows
        self.xs, self.n = [], 0
        self.scores = []
        self.hook = net.register_forward_pre_hook(self._keep_input)

    def _keep_input(self, module, args):
        if self.n < self.rows:
            x = args[0].detach()[: self.rows - self.n]
            self.xs.append(x)
            self.n += x.shape[0]

    def activations(self, x):
        """Every hidden layer's ReLU output."""
        out, h = [], x
        if getattr(self.net, "ad", None) is None:   # a plain body, of any layout
            for module in self.net.body:
                h = module(h)
                if isinstance(module, nn.ReLU):
                    out.append(h)
            return out
        layers = HiddenLayers(self.net)
        mask = layers.mask(x)
        for j in range(len(layers.linears)):
            h = layers.output(j, h, mask)
            out.append(h)
        return out

    def result(self):
        self.hook.remove()
        out = {"weight_norm": float(torch.sqrt(sum(p.detach().float().square().sum() for p in self.net.parameters())))}
        if not self.xs:
            return out
        sums = None
        with torch.no_grad():
            for x in self.xs:
                batch = [h.float().sum(0) for h in self.activations(x.float())]
                sums = batch if sums is None else [s + b for s, b in zip(sums, batch)]
        for j, s in enumerate(sums):
            mean = s / self.n
            score = mean / mean.mean().clamp_min(1e-12)
            out[f"dormant_l{j}"] = float((score <= 0.025).float().mean())
            out[f"dead_l{j}"] = float((mean == 0).float().mean())
            self.scores.append(score)
        self.last_xs, self.xs = self.xs, []
        return out


def redo(net, opt, scores, tau, xs=None, max_frac=1.0):
    """ReDo: every hidden unit whose dormancy score (Dormancy.scores) is <= tau starts afresh, with its outgoing weights
    at zero, so the policy is unchanged at the moment of reset. Returns the number of units reset per layer.

    xs: inputs of the Dormancy pass (--redo-init active), or None (--redo-init random).
    max_frac: at most this share of a layer is reset at once, the lowest scores first.

    Plain layers: a unit gets fresh incoming weights. With xs its bias then makes it active on half of those positions
    (the median of its pre-activation becomes 0); a random unit fed non-negative ReLU outputs is otherwise often
    negative everywhere, i.e. born dead.

    LayerNorm layers (2026-12-13): a unit's output is relu(gain * (z - mean) / std + shift), the mean and std taken over
    the layer, so rewiring a unit moves those statistics for every other unit (a measured reset of 51 of 1,024 units
    changed the logits by about 28%). A unit is therefore repaired the way it died: gain 1, and a shift that makes it
    fire on half of the positions, with its incoming weights kept (measured change 0.000). Only a unit whose normalized
    value hardly varies with the input (std < 0.05) is also rewired.

    The Adam moments of everything touched are reset too (_reset_adam)."""
    layers = HiddenLayers(net)
    counts = []
    with torch.no_grad():
        h = torch.cat(xs).float() if xs else None   # the input of layer j, with the layers before it as reset
        mask = layers.mask(h) if h is not None else None
        for j, score in enumerate(scores):
            units = _units_to_reset(score, tau, max_frac)
            counts.append(int(units.numel()))
            if units.numel():
                revive = _revive_normalized if layers.norms else _revive_plain
                touched = revive(layers, j, units, h, mask) + _silence_outputs(net, layers, j, units)
                _reset_adam(opt, touched, keep_scale=h is not None)
            if h is not None:
                h = layers.output(j, h, mask)
    return counts


def _units_to_reset(score, tau, max_frac):
    units = (score <= tau).nonzero().flatten()
    if units.numel() > max_frac * score.numel():
        units = units[score[units].argsort()[: max(1, int(max_frac * score.numel()))]]
    return units


# The steps of a reset. Each returns what it touched as (parameter, index) pairs, for _reset_adam.

def _rewire(linear, units, fresh):
    linear.weight[units] = fresh.weight[units].to(linear.weight.dtype)
    linear.bias[units] = fresh.bias[units].to(linear.bias.dtype)
    return [(linear.weight, (units,)), (linear.bias, (units,))]


def _fresh_like(linear):
    return nn.Linear(linear.in_features, linear.out_features, device=linear.weight.device)


def _revive_plain(layers, j, units, h, mask):
    linear = layers.linears[j]
    touched = _rewire(linear, units, _fresh_like(linear))
    if h is not None:
        z = h @ linear.weight[units].float().t()
        linear.bias[units] = (-z.median(0).values).to(linear.bias.dtype)
    return touched


def _revive_normalized(layers, j, units, h, mask):
    linear, norm = layers.linears[j], layers.norms[j]
    fresh = _fresh_like(linear)
    insensitive = units if h is None else units[layers.normalized(j, units, h, mask).std(0) < 0.05]
    norm.weight[units] = 1.0
    norm.bias[units] = 0.0
    touched = _rewire(linear, insensitive, fresh) if insensitive.numel() else []
    if h is not None:
        norm.bias[units] = (-layers.normalized(j, units, h, mask).median(0).values).to(norm.bias.dtype)
    return touched + [(norm.weight, (units,)), (norm.bias, (units,))]


def _silence_outputs(net, layers, j, units):
    """Zeroes the units' adapter rows and every weight that reads them: the next layer and its adapter, or the heads."""
    touched = []
    ad = layers.adapters
    if layers.adapted(j):
        touched.append((ad.B[j - ad.first], (units,)))
    column = (slice(None), units)
    if j + 1 < len(layers.linears):
        touched.append((layers.linears[j + 1].weight, column))
        if layers.adapted(j + 1):
            touched.append((ad.A[j + 1 - ad.first], column))
    else:
        heads = (net.pi, net.v, getattr(net, "bel", None), getattr(getattr(net, "act", None), "u", None))
        touched += [(head.weight, column) for head in heads if head is not None]
    for param, index in touched:
        param[index] = 0
    return touched


def _reset_adam(opt, touched, keep_scale):
    """Zero first moments for the touched entries. Their second moments go to the parameter's mean (keep_scale) or to
    zero, which makes the first steps of a reset unit about 3x the normal size."""
    for param, index in touched:
        state = opt.state.get(param, {})
        if "exp_avg" in state:
            state["exp_avg"][index] = 0
        if "exp_avg_sq" in state:
            state["exp_avg_sq"][index] = state["exp_avg_sq"].mean() if keep_scale else 0
