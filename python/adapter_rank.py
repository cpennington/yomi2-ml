"""How much of their rank do a net's character/gem adapters use? Per adapted layer and per slot (my char, opp char,
my gem, opp gem; one per key), the singular values of that slot's correction B_k A_k (rank rc or rg). Reports the
effective rank (exp of the entropy of the normalized squared singular values) and the share of energy in the top 4,
plus the correction's size relative to the base layer's weight.

  python python/adapter_rank.py data/full/exp/cap-ad-s1/ema.pt [more.pt ...]
"""
import sys
import numpy as np
import torch

for path in sys.argv[1:]:
    sd = torch.load(path, map_location="cpu")
    nc, ng, rc, rg, first = [int(x) for x in sd["ad.dims"].tolist()]
    print(f"{path}: nc {nc} ng {ng} rc {rc} rg {rg} first {first}")
    k = 0
    while f"ad.A.{k}" in sd:
        A, B = sd[f"ad.A.{k}"].float(), sd[f"ad.B.{k}"].float()
        lin = [n for n in sd if n.startswith("body.") and n.endswith(".weight") and sd[n].dim() == 2][first + k]
        wn = sd[lin].float().norm().item()
        groups = {"my char": (0, nc, rc), "opp char": (nc * rc, nc, rc), "my gem": (2 * nc * rc, ng, rg), "opp gem": (2 * nc * rc + ng * rg, ng, rg)}
        for name, (off, n, r) in groups.items():
            if r == 0:
                continue
            er, top, rel = [], [], []
            for i in range(n):
                s = slice(off + i * r, off + (i + 1) * r)
                M = B[:, s] @ A[s, :]
                sv = torch.linalg.svdvals(M) ** 2
                if sv.sum() <= 0:
                    continue
                p = sv / sv.sum(); p = p[p > 0]
                er.append(float(torch.exp(-(p * p.log()).sum()))); top.append(float(sv[:4].sum() / sv.sum()))
                rel.append(float(M.norm()) / wn)
            if er:
                print(f"  layer {first + k} {name:<8} rank {r}: effective rank median {np.median(er):.1f} (max {max(er):.1f}), "
                      f"top-4 energy {np.median(top):.0%}, |BA|/|W| median {np.median(rel):.3f} (max {max(rel):.3f})")
        k += 1
