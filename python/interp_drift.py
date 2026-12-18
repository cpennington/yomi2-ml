"""Did D's weights / policy cycle during the plateau? Post-hoc over saved round checkpoints (Cale, 2026-12-10).

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 python python/interp_drift.py --rounds 4-22 --out data/full/exp/interp/drift.txt

For each round's main EMA (data/full/fresh/rNN-reader-main/ema.pt):
 1. Weight space: distance between every pair of rounds, per hidden layer and the policy head (relative Frobenius
    distance |Wi - Wj| / mean |W|). LayerNorm makes a layer's output blind to the scale of its incoming weights, so
    per-row-normalized weights are compared too. 2-D PCA of the flattened nets shows the path (a loop = cycling).
 2. Function space: on a fixed set of positions (games of the last round vs Hard and itself), the mean KL between
    every pair of rounds' policies, and the share of positions where their top move differs.
Cycling shows up as round k being closer to some earlier round k-m than to k-1 (distance not growing with the gap),
or as a PCA path that turns back. Steady drift: distance grows with the gap. Stalling: all distances small.
"""
import argparse, os, sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import load_net
from interp_probes import collect


def rows_norm(W):
    return W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="4-22")
    ap.add_argument("--pattern", default="data/full/fresh/r{r:02d}-reader-main/ema.pt")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--rows", type=int, default=20_000)
    ap.add_argument("--out", default="data/full/exp/interp/drift.txt")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.rounds.split("-")]
    rounds = [r for r in range(lo, hi + 1) if os.path.exists(a.pattern.format(r=r))]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    sds = {r: torch.load(a.pattern.format(r=r), map_location="cpu") for r in rounds}
    keys = [k for k in sds[rounds[-1]] if k.endswith(".weight") and sds[rounds[-1]][k].dim() == 2 and (k.startswith("body.") or k == "pi.weight")]
    n = len(rounds); out = [f"rounds {rounds}", ""]

    def mat_print(title, M, fmt="{:5.2f}"):
        out.append(title)
        out.append("      " + " ".join(f"{'r%02d' % r:>5}" for r in rounds))
        for i, r in enumerate(rounds):
            out.append(f"r{r:02d}  " + " ".join(fmt.format(M[i, j]) for j in range(n)))
        out.append("")

    def gap_profile(M, name):
        """Mean distance by round gap, and how often round k is closer to an older round than to k-1."""
        g = {d: np.mean([M[i, i - d] for i in range(d, n)]) for d in range(1, n)}
        closer = sum(1 for i in range(2, n) if min(M[i, :i - 1]) < M[i, i - 1])
        out.append(f"{name}: mean distance by gap " + ", ".join(f"{d}:{v:.3f}" for d, v in list(g.items())[:8])
                   + f"; rounds closer to an older round than to the previous one: {closer} of {n - 2}")

    for k in keys:
        Ws = [sds[r][k].float() for r in rounds]
        scale = np.mean([float(W.norm()) for W in Ws])
        D = np.array([[float((Ws[i] - Ws[j]).norm()) / scale for j in range(n)] for i in range(n)])
        Wn = [rows_norm(W) for W in Ws]
        Dn = np.array([[float((Wn[i] - Wn[j]).norm()) / float(Wn[0].norm()) for j in range(n)] for i in range(n)])
        gap_profile(D, f"{k} (raw)"); gap_profile(Dn, f"{k} (row-normalized)")
    out.append("")
    # PCA path of the whole net (row-normalized body weights + head)
    X = torch.stack([torch.cat([rows_norm(sds[r][k].float()).flatten() for k in keys]) for r in rounds])
    Xc = X - X.mean(0)
    U, S, V = torch.linalg.svd(Xc, full_matrices=False)
    ev = (S ** 2 / (S ** 2).sum()).tolist()
    out.append(f"PCA of the path: variance explained PC1 {ev[0]:.0%}, PC2 {ev[1]:.0%}, PC3 {ev[2]:.0%}")
    for i, r in enumerate(rounds):
        out.append(f"  r{r:02d}  PC1 {float(U[i, 0] * S[0]):+8.2f}  PC2 {float(U[i, 1] * S[1]):+8.2f}  PC3 {float(U[i, 2] * S[2]):+8.2f}")
    out.append("")
    # function space
    c = SimpleNamespace(games=a.games, self_games=a.games, rows=a.rows, workers=16, seed=7_600_000)
    net, orc, Xf, M, act, n_all = collect(a.pattern.format(r=rounds[-1]), c, dev)
    x = Xf[:, :orc].float(); del Xf
    lps = []
    with torch.no_grad():
        for r in rounds:
            m = load_net(a.pattern.format(r=r), orc, M.shape[1], dev).eval()
            lp = torch.cat([m(x[i:i + 8192], M[i:i + 8192])[0].float().log_softmax(-1) for i in range(0, len(x), 8192)])
            lps.append(lp.cpu())
    K = np.zeros((n, n)); T = np.zeros((n, n)); Mc = M.cpu()
    for i in range(n):
        for j in range(n):
            p, q = lps[i], lps[j]
            K[i, j] = float((p.exp() * (p - q)).masked_fill(~Mc, 0).sum(1).mean())
            T[i, j] = float((p.argmax(1) != q.argmax(1)).float().mean())
    Ks = (K + K.T) / 2
    mat_print(f"policy KL (symmetrized) on {len(x):,} positions from r{rounds[-1]:02d}'s games", Ks, "{:5.3f}")
    mat_print("share of positions with a different top move", T, "{:5.2f}")
    gap_profile(Ks, "policy KL"); gap_profile(T, "top-move change")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
