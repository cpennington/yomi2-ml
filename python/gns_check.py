"""Check ppo_update.GradNoise against the exact noise scale of a linear regression, where per-example gradients are known.

  python python/gns_check.py      (CPU, a few seconds; prints both numbers, exits 1 if they differ by more than 25%)
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppo_update import GradNoise

torch.manual_seed(0)
d, N, b, K = 50, 65536, 512, 64
X = torch.randn(N, d); w_true = torch.randn(d); y = X @ w_true + 3 * torch.randn(N)
w = (w_true + 0.05 * torch.randn(d)).requires_grad_()
with torch.no_grad():   # exact: per-example gradients (x.w - y) x over all N rows
    pe = (X @ w - y)[:, None] * X
    G = pe.mean(0); exact = float(((pe - G) ** 2).sum(1).mean() / G.square().sum())
ests = []
for trial in range(5):
    gn = GradNoise(); perm = torch.randperm(N)
    for k in range(K):
        i = perm[k * b:(k + 1) * b]
        loss = 0.5 * (X[i] @ w - y[i]).square().mean()
        gn.add("all", torch.autograd.grad(loss, [w]), len(i))
    ests.append(gn.result()["gns_all_B"])
est = sum(ests) / len(ests)
print(f"exact B_simple {exact:,.0f}; GradNoise {est:,.0f} (trials {', '.join(f'{e:,.0f}' for e in ests)})")
sys.exit(0 if abs(est / exact - 1) < 0.25 else 1)
