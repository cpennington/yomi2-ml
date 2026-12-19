"""Grade a full-game checkpoint against the built-in Hard AI, with and without opener search.

  python python/full_eval.py --net data/full/sp1/net-00100.pt --games 256 --search 0 8
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net
from value_train import load_value_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--games", type=int, default=256, help="games per seat")
    ap.add_argument("--search", type=int, nargs="+", default=[0, 8], help="samples per searched opener (0 = policy only)")
    ap.add_argument("--opponent", default="builtin")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=5_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--value-net", default="", help="standalone value network (value_train.py) for the search")
    ap.add_argument("--value-life", type=float, default=0,
                    help="search with health alone: value = tanh(k * (my life - their life) / 100); 0 = off")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    net = load_net(a.net, NF, NA, dev)
    vnet = load_value_net(a.value_net, dev) if a.value_net else None

    def policy(f, m, meta):
        with torch.no_grad():
            logits, _ = net(torch.from_numpy(np.ascontiguousarray(f)).to(dev), torch.from_numpy(m).to(dev))
            return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

    def values(f, m):
        if a.value_life:   # FullEncoder: life / 100 at column 56 (me) and 66 (opponent)
            return np.tanh(a.value_life * (f[:, 56] - f[:, 66])).astype(np.float32)
        out = []
        with torch.no_grad():
            for b in range(0, len(f), 8192):
                x = torch.from_numpy(np.ascontiguousarray(f[b:b + 8192])).to(dev)
                if vnet is not None:
                    out.append(vnet(x).float().cpu().numpy()); continue
                _, v = net(torch.from_numpy(np.ascontiguousarray(f[b:b + 8192])).to(dev), torch.from_numpy(m[b:b + 8192]).to(dev))
                out.append(v.float().cpu().numpy())
        return np.concatenate(out)

    for n in a.search:
        t = time.time(); rates = []
        for seat in (0, 1):
            res = fb.run(policy, a.workers, a.k, a.games, seed=a.seed, value_fn=values,
                         agent0="net" if seat == 0 else a.opponent, agent1=a.opponent if seat == 0 else "net",
                         search0=n if seat == 0 else 0, search1=n if seat == 1 else 0)
            w = np.array([r["winner"] for r in res])
            rates.append(np.mean(w == seat))
        r = np.mean(rates); se = np.sqrt(r * (1 - r) / (2 * a.games))
        print(f"search {n}: win rate vs {a.opponent} {r:.3f} +- {se:.3f} (P0 {rates[0]:.3f}, P1 {rates[1]:.3f})  [{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
