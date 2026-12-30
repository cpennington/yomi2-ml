"""The policy/value network, in one place: the class the trainers train (Net), loading checkpoints (load_sd,
load_net) and writing weights in the GPU hub's format (save_weights). The hub runs the same network in C#
(src/Yomi.Headless/Gpu.cs, GpuMlp); python/nets_check.py checks that the two give the same outputs.

  from nets import Net, load_net, load_sd, save_weights
"""
import os, struct, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class GroupLayerNorm(nn.LayerNorm):
    """LayerNorm over each of several consecutive groups of units separately (one scale and shift per unit, as
    nn.LayerNorm). With a single group it is nn.LayerNorm(width). A net widened from a narrower one keeps the old units
    as group 0, so their statistics (and with zero outgoing weights from the new units, the whole function) stay as
    they were; the new units are a group of their own. See widen_ln."""
    def __init__(self, widths, eps=1e-5):
        super().__init__(sum(int(w) for w in widths), eps=eps)   # a LayerNorm (isinstance checks hold) with the weight and bias of the whole width
        self.widths = tuple(int(w) for w in widths)

    def forward(self, z):
        out, o = [], 0
        for w in self.widths:
            out.append(F.layer_norm(z[..., o:o + w], (w,), self.weight[o:o + w], self.bias[o:o + w], self.eps)); o += w
        return torch.cat(out, -1) if len(out) > 1 else out[0]


class PadLinear(nn.Linear):
    """nn.Linear whose matmul runs with the input width padded with zeros to a multiple of 8. The same parameters and
    state dict; only the GEMM changes: cuBLAS has no fast bf16/TF32 kernel for an odd K (the encoder's 2,789 features
    fall back to 2-byte-aligned kernels), and K = 2,792 runs the first layer's forward and backward about 1.7x faster
    (2026-12-15). The products are the same; the sums may round differently in the last bit.
    live (graph_step.GraphStep): column numbers; x then holds only those columns, in that order, the others being zero in every row."""
    live = None

    def forward(self, x):
        if self.live is not None:
            return F.linear(x, self.weight.index_select(1, self.live), self.bias)
        p = -self.in_features % 8
        if p == 0 or os.environ.get("YOMI_NO_PAD") == "1":
            return super().forward(x)
        return F.linear(F.pad(x, (0, p)), F.pad(self.weight, (0, p)), self.bias)


class Net(nn.Module):
    """Linear+ReLU layers, then policy logits (masked) and a tanh value. act: the move-feature head
    (python/act_head.py); ad: the character and gem adapters (python/char_adapter.py); ln: a LayerNorm between each
    Linear and its ReLU (body is then Linear, LayerNorm, ReLU, ...: Linear at 3i, its LayerNorm at 3i + 1; without it
    Linear at 2i). A checkpoint says which it is by body.1.weight being a vector (a LayerNorm's), see is_ln.
    groups: widths of the LayerNorm groups of a widened net (sum = hidden; only with ln; saved as the buffer ln_groups,
    see widen_ln). ad: True, or a dict of CharAdapters options (rc, rg, first)."""
    def __init__(self, nf, na, hidden=512, layers=3, act=False, ad=False, ln=False, groups=None):
        super().__init__()
        mods, w = [], nf
        if groups is not None:
            assert ln and sum(groups) == hidden, "groups need ln and must add up to hidden"
            self.register_buffer("ln_groups", torch.tensor(list(groups), dtype=torch.float32))
        for _ in range(layers):
            mods += [(PadLinear if w == nf else nn.Linear)(w, hidden)] + ([GroupLayerNorm(groups) if groups is not None else nn.LayerNorm(hidden)] if ln else []) + [nn.ReLU()]; w = hidden
        self.body = nn.Sequential(*mods)
        self.pi = nn.Linear(hidden, na)
        self.v = nn.Linear(hidden, 1)
        if act:
            from act_head import ActHead
            self.act = ActHead(hidden)
        if ad:
            from char_adapter import CharAdapters
            self.ad = CharAdapters(hidden, layers, **(ad if isinstance(ad, dict) else {}))

    def hidden(self, x):
        if hasattr(self, "ad"):
            from char_adapter import forward_body
            return forward_body(self, x)
        return self.body(x)

    def forward(self, x, mask):
        h = self.hidden(x)
        self.last_h = h   # for auxiliary heads (full_stream --belief-aux)
        logits = self.pi(h)
        if hasattr(self, "act"):
            t = self.act(h, x)
            logits = torch.cat([logits[:, :t.shape[1]] + t.to(logits.dtype), logits[:, t.shape[1]:]], 1)
        logits = logits.masked_fill(~mask, -1e9)
        return logits, torch.tanh(self.v(h)).squeeze(-1)


GEM_NET = 2521   # public inputs of a net with the Orange and Diamond inputs (2515 without)


def load_sd(path, nf, device):
    """A checkpoint's weights, widened to nf input features if the encoder has grown since it was saved: the new
    features are appended at the end and get zero weights, so the network plays exactly as before."""
    sd = torch.load(path, map_location=device)
    w = sd["body.0.weight"]
    if w.shape[1] == GEM_NET and os.environ.get("YOMI_GEM_INPUTS") != "1":   # 2026-12-25: its last six inputs are Orange's and Diamond's; an encoder without them has something else (the hidden hands) there
        w = sd["body.0.weight"] = w[:, :GEM_NET - 6].clone()
    if w.shape[1] < nf:
        sd["body.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], nf - w.shape[1])], 1)
    elif w.shape[1] > nf:   # a net with the eight-gem inputs (island N) read by an encoder without them: they are the last public columns, so it plays as a six-gem net
        sd["body.0.weight"] = w[:, :nf].clone()
    return sd


def is_ln(sd):
    """Whether a state dict is of a net with LayerNorm (Net(ln=True)): body.1 is then a LayerNorm, not a ReLU."""
    w = sd.get("body.1.weight")
    return w is not None and w.dim() == 1


def shape_of(sd):
    """(hidden, layers, act, ad) of a state dict; is_ln(sd) says whether it has LayerNorm."""
    layers = sum(1 for k in sd if k.startswith("body.") and k.endswith(".weight") and sd[k].dim() == 2)
    return sd["pi.weight"].shape[1], layers, "act.T" in sd, "ad.dims" in sd


def net_kwargs(sd):
    """The Net(...) arguments (after nf, na) that rebuild a state dict's net: hidden, layers, act, ad (False, or the
    CharAdapters options its ad.dims buffer records), ln and groups (the LayerNorm groups of a widened net, or None)."""
    hidden, layers, act, ad = shape_of(sd)
    if ad:
        d = [int(round(float(v))) for v in sd["ad.dims"].flatten()]
        ad = {"nc": d[0], "ng": d[1], "rc": d[2], "rg": d[3], "first": d[4]}
    groups = [int(round(float(v))) for v in sd["ln_groups"]] if "ln_groups" in sd else None
    return dict(hidden=hidden, layers=layers, act=act, ad=ad, ln=is_ln(sd), groups=groups)


def load_net(path, nf, na, device):
    """A frozen network from a checkpoint, whatever its width, depth and heads (read from the weights). A hand
    guesser head (bel.*, full_stream --belief-aux) is not part of Net and is left out."""
    sd = {k: v for k, v in load_sd(path, nf, device).items() if not k.startswith(("bel.", "cf."))}
    m = Net(nf, na, **net_kwargs(sd)).to(device)
    m.load_state_dict(sd)
    return m.eval()


def widen_ln(sd, new_hidden, seed=0):
    """A LayerNorm net's state dict widened to new_hidden units per layer so that it computes exactly the same function.
    The old units stay as LayerNorm group 0 of every layer (a LayerNorm over all the units would change their statistics),
    the new units are a group of their own. Old units read only old units (their weights from the new ones are zero), and
    the policy, value, hand-guesser and adapter-input weights from the new units are zero too, so the new units do not
    yet influence anything; they read everything (random weights as a fresh nn.Linear) and the zero weights leaving
    them get gradients at once. Adapters keep their rank; their output rows for the new units start at zero. A net
    that is already widened gets another group."""
    assert is_ln(sd), "widen_ln needs a LayerNorm net"
    assert "act.T" not in sd, "widen_ln does not handle the move-feature head"
    hidden, layers, _, _ = shape_of(sd)
    groups = [int(round(float(v))) for v in sd["ln_groups"]] if "ln_groups" in sd else [hidden]
    E = new_hidden - hidden
    assert E > 0, "new_hidden must exceed the current width"
    g = torch.Generator().manual_seed(seed)
    out = {k: v.clone() for k, v in sd.items()}

    def fresh(rows, cols, fan_in):   # nn.Linear's default init: uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
        b = 1.0 / fan_in ** 0.5
        return (torch.rand(rows, cols, generator=g) * 2 - 1).mul(b)
    for i in range(layers):
        W, b = sd[f"body.{3 * i}.weight"], sd[f"body.{3 * i}.bias"]
        dev, dt = W.device, W.dtype
        fan_in = W.shape[1] if i == 0 else hidden + E
        new_rows = fresh(E, W.shape[1] if i == 0 else hidden + E, fan_in).to(dev, dt)
        if i == 0:
            Wn = torch.cat([W, new_rows], 0)
        else:
            top = torch.cat([W, W.new_zeros(hidden, E)], 1)            # old units read old units only
            Wn = torch.cat([top, new_rows], 0)
        out[f"body.{3 * i}.weight"] = Wn
        out[f"body.{3 * i}.bias"] = torch.cat([b, fresh(1, E, fan_in).flatten().to(dev, dt)])
        out[f"body.{3 * i + 1}.weight"] = torch.cat([sd[f"body.{3 * i + 1}.weight"], torch.ones(E, device=dev, dtype=dt)])
        out[f"body.{3 * i + 1}.bias"] = torch.cat([sd[f"body.{3 * i + 1}.bias"], torch.zeros(E, device=dev, dtype=dt)])
    for head in ("pi", "v", "bel"):
        if f"{head}.weight" in sd:
            w = sd[f"{head}.weight"]; out[f"{head}.weight"] = torch.cat([w, w.new_zeros(w.shape[0], E)], 1)
    if "ad.dims" in sd:
        k = 0
        while f"ad.A.{k}" in sd:
            A, B = sd[f"ad.A.{k}"], sd[f"ad.B.{k}"]
            out[f"ad.A.{k}"] = torch.cat([A, A.new_zeros(A.shape[0], E)], 1)
            out[f"ad.B.{k}"] = torch.cat([B, B.new_zeros(E, B.shape[1])], 0)
            k += 1
    out["ln_groups"] = torch.tensor(groups + [E], dtype=torch.float32, device=sd["pi.weight"].device)
    return out


def save_weights(sd, path):
    """A state dict (name -> tensor) in the hub's format: int32 count, then per tensor the name, shape, float32 data.
    A move-feature head is written precomputed (act_head.hub_entries)."""
    from act_head import hub_entries
    sd = hub_entries(sd)
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<i", len(sd)))
        for name, t in sd.items():
            a = t.detach().float().cpu().numpy()
            b = name.encode()
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<i", a.ndim) + struct.pack(f"<{a.ndim}i", *a.shape))
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    os.replace(path + ".tmp", path)
