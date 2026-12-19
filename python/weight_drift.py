"""Do the weights cycle or drift on an island's plateau? Weight-space part of interp_drift.py (Cale, 2026-12-10), run over every island (2026-12-19).

  python python/weight_drift.py --window 20 --out data/full/exp/interp/weight_drift.txt

For each island's finished mains (rNN-reader-main/ema.pt), over the last --window rounds (and the whole history):
  * the row-normalized body and head weights of each round as one vector x_r (as interp_drift.py);
  * step size |x_{r+1} - x_r| by round, relative to the mean step (is the island stalling or still moving?);
  * straightness = |x_last - x_first| / path length (1 = a straight line, near 0 = going round in circles);
  * cosine between consecutive steps (+ = keeps going the same way, 0 = random walk, - = turns back);
  * mean distance by round gap (steady drift: grows with the gap; cycling: flattens or falls) and how often a round is closer to an older round than to the previous one;
  * PC1 share of the path.
Reads checkpoints only, on the CPU: nothing else touches the training.
"""
import argparse, glob, os, re, sys
import numpy as np
import torch

ISL = {"D": "fresh", "E": "seedE", "F": "zero", "G": "forkG", "H": "forkH", "I": "adapt", "J": "lm1", "K": "lm2", "M": "lm3", "N": "gems8"}


def rows_norm(W):
    return W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)


def vec(path):
    sd = torch.load(path, map_location="cpu")
    ks = [k for k in sd if k.endswith(".weight") and sd[k].dim() == 2 and (k.startswith("body.") or k == "pi.weight")]
    return torch.cat([rows_norm(sd[k].float()).flatten() for k in ks]).numpy()


def analyse(rounds, X):
    n = len(rounds)
    if n < 4:
        return None
    steps = np.diff(X, axis=0)
    sn = np.linalg.norm(steps, axis=1)
    disp = float(np.linalg.norm(X[-1] - X[0]))
    cos = [float(steps[i] @ steps[i + 1] / (sn[i] * sn[i + 1] + 1e-12)) for i in range(n - 2)]
    G = (X.astype(np.float64) @ X.T.astype(np.float64)); q = np.diag(G)
    D = np.sqrt(np.maximum(q[:, None] + q[None, :] - 2 * G, 0))
    gaps = {d: float(np.mean([D[i, i - d] for i in range(d, n)])) for d in (1, 2, 4, 8) if d < n}
    closer = sum(1 for i in range(2, n) if D[i, :i - 1].min() < D[i, i - 1])
    Xc = X - X.mean(0)
    S = np.linalg.svd(Xc, compute_uv=False)
    ev = S ** 2 / (S ** 2).sum()
    half = max(1, len(sn) // 2)
    return dict(n=n, first=rounds[0], last=rounds[-1], path=float(sn.sum()), disp=disp, straight=disp / float(sn.sum()), cos=float(np.mean(cos)),
                step_early=float(sn[:half].mean()), step_late=float(sn[half:].mean()), gaps=gaps, closer=closer, pc1=float(ev[0]), pc2=float(ev[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--islands", default="DEFGHIJKMN")
    ap.add_argument("--out", default="data/full/exp/interp/weight_drift.txt")
    a = ap.parse_args()
    out = []
    for I in a.islands:
        d = ISL[I]
        ps = sorted(glob.glob(f"data/full/{d}/r*-reader-main/ema.pt"), key=lambda p: int(re.search(r"/r(\d+)-", p.replace("\\", "/")).group(1)))
        rounds = [int(re.search(r"/r(\d+)-", p.replace("\\", "/")).group(1)) for p in ps]
        if len(ps) < 4:
            out.append(f"{I}: {len(ps)} mains, too few"); continue
        X = np.stack([vec(p) for p in ps])
        for label, sl in (("last %d" % a.window, slice(-a.window, None)), ("all", slice(None))):
            r = analyse(rounds[sl], X[sl])
            if not r:
                continue
            if label == "all" and len(rounds) <= a.window:
                continue
            g = " ".join(f"g{k}:{v:.2f}" for k, v in r["gaps"].items())
            out.append(f"{I} {label:8s} r{r['first']:02d}-r{r['last']:02d}  straightness {r['straight']:.2f}  step cos {r['cos']:+.2f}  step early {r['step_early']:.2f} late {r['step_late']:.2f}  "
                       f"gap distance {g}  closer-to-older {r['closer']}/{r['n'] - 2}  PC1 {r['pc1']:.0%} PC2 {r['pc2']:.0%}")
        print(out[-1], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
