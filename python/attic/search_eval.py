"""Does opener search make a net stronger in general, not just against Hard AI? The searching net plays Hard AI and
another net (no search) on fixed seeds, with health as the value (tanh(k * life difference)).

  python python/search_eval.py --net R.pt --opp S.pt:1413 --search 0 4 16 --games 1024
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net


def spec(s):
    p, _, lim = s.rpartition(":")
    return (p, int(lim)) if lim.isdigit() and p else (s, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True, help="path[:feature_limit]")
    ap.add_argument("--opp", default="", help="opponent net path[:feature_limit] (besides Hard AI)")
    ap.add_argument("--search", type=int, nargs="+", default=[0, 4, 16])
    ap.add_argument("--value-life", type=float, default=2.0)
    ap.add_argument("--value-net", default="", help="value_train.py net instead of health")
    ap.add_argument("--margin", nargs="+", default=["none"],
                    help="policy-anchored search: override the policy's opener only when the search values its best "
                         "opener this much higher (\"none\": play the search's own mix)")
    ap.add_argument("--games", type=int, default=1024, help="games per seat")
    ap.add_argument("--seed", type=int, default=13_000_000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    (np_, nl), (op, ol) = spec(a.net), spec(a.opp) if a.opp else ("", 0)
    net = load_net(np_, NF, NA, dev); opp = load_net(op, NF, NA, dev) if op else None

    def act(m_, lim, x, mk):
        if lim:
            x = x.clone(); x[:, lim:] = 0
        with torch.no_grad():
            p = F.softmax(m_(x, mk)[0], -1)
        return torch.multinomial(p.clamp_min(0) + 1e-12, 1).squeeze(1)

    vnet = None
    if a.value_net:
        from value_train import load_value_net
        vnet = load_value_net(a.value_net, dev)

    def values(f, m):
        if vnet is None:
            return np.tanh(a.value_life * (f[:, 56] - f[:, 66])).astype(np.float32)
        out = []
        with torch.no_grad():
            for b in range(0, len(f), 8192):
                out.append(vnet(torch.from_numpy(np.ascontiguousarray(f[b:b + 8192])).to(dev)).float().cpu().numpy())
        return np.concatenate(out)

    se = np.sqrt(0.25 / (2 * a.games))
    print(f"{'search':>6s} {'margin':>6s} {'vs Hard AI':>11s} {'vs opp':>8s}   (+-{se:.3f})", flush=True)
    configs = [(n, None if mg == "none" else float(mg)) for n in a.search for mg in (a.margin if n else ["none"])]
    for n, mg in configs:
        t = time.time(); out = []
        for vs in (["hard"] + (["opp"] if opp else [])):
            rates = []
            for seat in (0, 1):
                def pol(f, m, meta):
                    x = torch.from_numpy(np.ascontiguousarray(f)).to(dev); mk = torch.from_numpy(m).to(dev)
                    if vs == "hard":
                        return act(net, nl, x, mk).cpu().numpy()
                    mine = torch.from_numpy(meta[:, 2] == seat).to(dev)
                    acts = torch.zeros(len(f), dtype=torch.long, device=dev)
                    if mine.any():
                        acts[mine] = act(net, nl, x[mine], mk[mine])
                    if (~mine).any():
                        acts[~mine] = act(opp, ol, x[~mine], mk[~mine])
                    return acts.cpu().numpy()
                other = "builtin" if vs == "hard" else "net"
                res = fb.run(pol, 16, 32, a.games, seed=a.seed, value_fn=values,
                             agent0="net" if seat == 0 else other, agent1=other if seat == 0 else "net",
                             search0=n if seat == 0 else 0, search1=n if seat == 1 else 0, search_margin=mg)
                rates.append(np.mean([r["winner"] == seat for r in res]))
            out.append(float(np.mean(rates)))
        print(f"{n:6d} {'-' if mg is None else mg:>6} {out[0]:11.3f} " + (f"{out[1]:8.3f}" if len(out) > 1 else "") + f"   [{time.time() - t:.0f}s]",
              flush=True)


if __name__ == "__main__":
    main()
