"""Move-feature head (DouZero-style): a "play X" is scored partly by what card X is for that character, so what the
net learns about, say, a fast low attack carries over to every character's fast low attacks.

The table T (data/full/action_table.bin, from `Yomi.Headless action-table`) holds static card features per
(character, gem, rank). The head adds to each verb x rank logit  u_verb(h) . g(T[side's character, gem, rank]),
where g is a small MLP and the side is mine for play/click and the opponent's for opp_play/opp_click. u starts at
zero, so a net widened with this head plays exactly as before. The hub (Gpu.cs GpuMlp) gets G = g(T) precomputed
(hub.save_weights) and adds the same term on the GPU.
"""
import os
import numpy as np
import torch
import torch.nn as nn

TABLE = os.path.join(os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "full", "action_table.bin")
VERBS = 4


def read_table(path=TABLE):
    raw = open(path, "rb").read()
    nc, ng, nr, k = np.frombuffer(raw[:16], "<i4")
    return torch.from_numpy(np.frombuffer(raw[16:], "<f4").reshape(nc, ng, nr, k).copy())


class ActHead(nn.Module):
    def __init__(self, hidden, k_out=32, g_hidden=64, table=None):
        super().__init__()
        T = read_table() if table is None else table
        self.register_buffer("T", T)
        self.nc, self.ng, self.nr, k = T.shape
        self.g = nn.Sequential(nn.Linear(k, g_hidden), nn.ReLU(), nn.Linear(g_hidden, k_out))
        self.u = nn.Linear(hidden, VERBS * k_out)
        nn.init.zeros_(self.u.weight); nn.init.zeros_(self.u.bias)
        self.k = k_out

    def G(self):
        return self.g(self.T)                                    # [nc, ng, nr, k]

    def forward(self, h, x):
        """The term to add to logits[:, :VERBS * nr]."""
        nc, ng = self.nc, self.ng
        c0 = x[:, :nc].argmax(1); c1 = x[:, nc:2 * nc].argmax(1)          # as the kernel: one-hot, else index 0
        g0 = x[:, 2 * nc:2 * nc + ng].argmax(1); g1 = x[:, 2 * nc + ng:2 * nc + 2 * ng].argmax(1)
        G = self.G()
        mine, theirs = G[c0, g0], G[c1, g1]                     # [B, nr, k]
        u = self.u(h).view(-1, VERBS, self.k).to(G.dtype)
        out = torch.cat([torch.einsum("bk,brk->br", u[:, v], mine if v < 2 else theirs) for v in range(VERBS)], 1)
        return out


def hub_entries(sd):
    """State dict entries the hub needs for a net with this head: act.G (precomputed) and act.u.*; others dropped."""
    if "act.T" not in sd:
        return sd
    T = sd["act.T"].float().cpu()
    g = nn.Sequential(nn.Linear(T.shape[-1], sd["act.g.0.weight"].shape[0]), nn.ReLU(),
                      nn.Linear(sd["act.g.0.weight"].shape[0], sd["act.g.2.weight"].shape[0]))
    g.load_state_dict({kk[len("act.g."):]: v.float().cpu() for kk, v in sd.items() if kk.startswith("act.g.")})
    with torch.no_grad():
        G = g(T)
    out = {kk: v for kk, v in sd.items() if not kk.startswith("act.")}
    out["act.G"] = G; out["act.u.weight"] = sd["act.u.weight"]; out["act.u.bias"] = sd["act.u.bias"]
    return out
