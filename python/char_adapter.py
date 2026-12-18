"""Character and gem adapters: room in the shared net for knowledge specific to who is playing whom.

Every hidden->hidden layer gets a low-rank correction chosen by four keys: my character, the opponent's character,
my gem and the opponent's gem (rank rc for each character key, rg for each gem key). With the keys' one-hot inputs
(the encoder's first 2 nc + 2 ng columns) as a mask, all slots stack into one matrix per layer:

    z = W x + b + B ((A x) * mask(x)),    A: [S, in], B: [out, S], S = 2 nc rc + 2 ng rg

so a row only uses its own 4 slots, "playing Gwen" learns only from Gwen positions, and every character and gem
matchup is covered by composition. B starts at zero (A small random, as in LoRA), so a net given adapters plays
exactly as before. The hub (Gpu.cs GpuMlp) runs the same two GEMMs and a mask kernel.
"""
import torch
import torch.nn as nn


def keys():
    from act_head import read_table
    T = read_table()
    return T.shape[0], T.shape[1]


class CharAdapters(nn.Module):
    def __init__(self, hidden, layers, rc=16, rg=4, nc=None, ng=None, first=1):
        super().__init__()
        if nc is None:
            nc, ng = keys()
        self.nc, self.ng, self.rc, self.rg = nc, ng, rc, rg
        self.first = first                                        # adapted layers: first .. layers-1 (hidden -> hidden; default 1)
        S = 2 * nc * rc + 2 * ng * rg
        self.register_buffer("dims", torch.tensor([nc, ng, rc, rg, self.first], dtype=torch.float32))
        self.A = nn.ParameterList([nn.Parameter(torch.randn(S, hidden) / hidden ** 0.5) for _ in range(layers - first)])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(hidden, S)) for _ in range(layers - first)])

    def mask(self, x):
        nc, ng = self.nc, self.ng
        c = x[:, :2 * nc].repeat_interleave(self.rc, 1)          # my character's slots, then the opponent's
        g = x[:, 2 * nc:2 * nc + 2 * ng].repeat_interleave(self.rg, 1)
        return torch.cat([c, g], 1)

    def delta(self, k, h, m):
        """Correction to layer (first + k)'s pre-activation, for its input h and mask m."""
        A, B = self.A[k], self.B[k]
        return ((h @ A.t().to(h.dtype)) * m.to(h.dtype)) @ B.t().to(h.dtype)


def forward_body(net, x):
    """net.body (Linear, [LayerNorm,] ReLU, ...) with the adapters added to each adapted layer's pre-activation (before
    its LayerNorm, if it has one, and its ReLU)."""
    ad = net.ad
    m = ad.mask(x)
    h = x
    lins = [mod for mod in net.body if isinstance(mod, nn.Linear)]
    lns = [mod for mod in net.body if isinstance(mod, nn.LayerNorm)]
    for i, lin in enumerate(lins):
        z = lin(h)
        if i >= ad.first:
            z = z + ad.delta(i - ad.first, h, m)
        h = torch.relu(lns[i](z) if lns else z)
    return h
