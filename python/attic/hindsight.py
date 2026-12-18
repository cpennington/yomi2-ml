"""Is ~75-77% vs Hard AI a ceiling set by the cards? Replay the same deals (same seeds: characters, gems, shuffles)
K times with the net sampling its moves afresh each time, and look at how often each deal is won.

If the cards decided most games, a deal would be won either nearly always or nearly never, whatever the net does.
If outcomes depend on play, most deals are won some of the time, and the share won at least once in K tries
(a hindsight bound: what a player who always found a winning line here would score) is far above the average.

  python python/hindsight.py --net R.pt --games 1024 --k 16
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--games", type=int, default=1024, help="deals per seat")
    ap.add_argument("--k", type=int, default=16, help="replays of each deal")
    ap.add_argument("--seed", type=int, default=11_000_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    net = load_net(a.net, NF, NA, dev)

    def pol(f, m, meta, *_):
        x = torch.from_numpy(np.ascontiguousarray(f)).to(dev)
        with torch.no_grad():
            p = F.softmax(net(x, torch.from_numpy(m).to(dev))[0], -1)
        return torch.multinomial(p.clamp_min(0) + 1e-12, 1).squeeze(1).cpu().numpy()

    wins = np.zeros((a.k, 2, a.games), np.int8)
    t0 = time.time()
    for r in range(a.k):
        torch.manual_seed(1000 + r)
        for seat in (0, 1):
            res = fb.run(pol, 16, 32, a.games, seed=a.seed, agent0="net" if seat == 0 else "builtin",
                         agent1="builtin" if seat == 0 else "net")
            for row in res:
                wins[r, seat, row["seed"] - a.seed] = row["winner"] == seat
        print(f"replay {r + 1}/{a.k}: win rate {wins[r].mean():.3f}  [{time.time() - t0:.0f}s]", flush=True)
    per_deal = wins.reshape(a.k, -1).mean(0)                     # each deal's win rate over the replays
    k = a.k
    print(f"\n{per_deal.size} deals x {k} replays; average win rate {per_deal.mean():.3f}")
    print(f"won at least once in {k} (hindsight bound): {(per_deal > 0).mean():.3f}")
    print(f"never won: {(per_deal == 0).mean():.3f}   always won: {(per_deal == 1).mean():.3f}")
    # if the cards decided everything, each deal's rate would be 0 or 1: variance between deals = p(1-p)
    p = per_deal.mean(); between = per_deal.var(); within = (per_deal * (1 - per_deal)).mean() * k / (k - 1)
    print(f"share of outcome variance explained by the deal: {between / (p * (1 - p)):.2f} "
          f"(1.0 = the cards decide; within-deal variance {within:.3f})")
    hist = np.bincount(np.rint(per_deal * k).astype(int), minlength=k + 1)
    print("deals by number of wins out of", k, ":", " ".join(f"{i}:{c}" for i, c in enumerate(hist)))
    if a.out:
        json.dump({"per_deal": per_deal.tolist(), "k": k}, open(a.out, "w"))


if __name__ == "__main__":
    main()
