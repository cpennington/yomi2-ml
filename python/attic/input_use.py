"""Does a network use its newer inputs? Three checks on a checkpoint:
  1. first-layer weight size per input block (rough: big weights can still cancel);
  2. on positions from its own games vs Hard AI: how much its move distribution changes (KL, and how often its
     top move changes) when one block is replaced by the same block from a random other position;
  3. its win rate vs Hard AI with all newer blocks zeroed, against normal.

  YOMI_EXE=data/bin-summ/Yomi.Headless.exe python python/input_use.py --net data/full/twopop/r01-reader-main/best.pt
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net

BLOCKS = {"original": (0, 1413), "unseen counts": (1413, 1527), "last 6 combats": (1527, 2229),
          "card properties": (2229, 2413), "game summary": (2413, 2503)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--games", type=int, default=512, help="games per seat")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    net = load_net(a.net, NF, NA, dev)
    W = net.body[0].weight.detach()
    print("1. first-layer weight size per input (RMS over the block's columns):")
    for name, (lo, hi) in BLOCKS.items():
        hi = min(hi, NF)
        if hi > lo:
            print(f"   {name:18s} {W[:, lo:hi].pow(2).mean().sqrt().item():.4f}")

    zero_from = [1413]
    store = {"f": [], "m": []}

    def run(zero):
        def pol(f, m, meta):
            x = torch.from_numpy(np.ascontiguousarray(f)).to(dev); mk = torch.from_numpy(m).to(dev)
            if zero:
                x = x.clone(); x[:, zero_from[0]:] = 0
            elif len(store["f"]) < 400:
                store["f"].append(f.copy()); store["m"].append(m.copy())
            with torch.no_grad():
                lg = net(x, mk)[0]
            return (lg - torch.empty_like(lg).exponential_().log()).argmax(-1).cpu().numpy()
        rates = []
        for seat in (0, 1):
            res = fb.run(pol, 16, 32, a.games, seed=7_000_000, agent0="net" if seat == 0 else "builtin",
                         agent1="builtin" if seat == 0 else "net")
            rates.append(np.mean([r["winner"] == seat for r in res]))
        return float(np.mean(rates))

    normal = run(False)
    zeroed = run(True)
    Fx = torch.from_numpy(np.concatenate(store["f"])).to(dev); M = torch.from_numpy(np.concatenate(store["m"])).to(dev)
    Fx, M = Fx[:200_000], M[:200_000]
    with torch.no_grad():
        base = F.log_softmax(net(Fx, M)[0], -1)
        print(f"2. sensitivity on {len(Fx):,} positions from its games vs Hard AI (block swapped with another position's):")
        perm = torch.randperm(len(Fx), device=dev)
        for name, (lo, hi) in BLOCKS.items():
            if name == "original" or hi > NF:
                continue
            X2 = Fx.clone(); X2[:, lo:hi] = Fx[perm, lo:hi]
            lp = F.log_softmax(net(X2, M)[0], -1)
            kl = (base.exp() * (base - lp)).masked_fill(~M, 0).sum(-1)
            flip = (base.argmax(-1) != lp.argmax(-1)).float()
            print(f"   {name:18s} mean KL {kl.mean().item():.4f}, top move changes {flip.mean().item():.3f}")
    se = np.sqrt(0.25 / (2 * a.games))
    print(f"3. win rate vs Hard AI: normal {normal:.3f}, newer inputs zeroed {zeroed:.3f} (+-{se:.3f} each)")


if __name__ == "__main__":
    main()
