"""Safe-exploitation test without training: play a blend of a steady net (no trend inputs) and a reader net,
    p = (1 - g) * p_steady + g * p_reader,
with a gate g that grows with how many combats have been seen this game (evidence about the opponent).
Scores each gate against Hard AI and head to head against the steady net itself.

  YOMI_EXE=data/bin-summ/Yomi.Headless.exe python python/mix_eval.py --steady S.pt --reader R.pt
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net

STEADY_LIMIT = 1413
SUMMARY = 2413          # per-player summary block; the opponent's starts 45 columns later
SITS, OPEN = 5, 6


def combats_seen(x):
    """Combats so far this game, from the summary block (each situation's count / 10)."""
    cols = [SUMMARY + s * (OPEN + 1) + OPEN for s in range(SITS)]
    return x[:, cols].sum(1) * 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steady", required=True)
    ap.add_argument("--reader", required=True)
    ap.add_argument("--games", type=int, default=512, help="games per seat per matchup")
    ap.add_argument("--gates", nargs="+", default=["0", "1", "0.5", "ramp3-8", "ramp6-12"],
                    help="constant g, or rampA-B: 0 until A combats, 1 from B on")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    S = load_net(a.steady, NF, NA, dev); R = load_net(a.reader, NF, NA, dev)

    def gate(spec, x):
        if spec.startswith("ramp"):
            lo, hi = map(float, spec[4:].split("-"))
            return ((combats_seen(x) - lo) / (hi - lo)).clamp(0, 1)
        return torch.full((len(x),), float(spec), device=dev)

    def probs(net, x, m, limit=0):
        if limit:
            x = x.clone(); x[:, limit:] = 0
        return F.softmax(net(x, m)[0], -1)

    def sample(p):
        return torch.multinomial(p.clamp_min(0) + 1e-12, 1).squeeze(1)

    se = np.sqrt(0.25 / (2 * a.games))
    print(f"{'gate':10s} {'vs Hard AI':>11s} {'vs steady':>10s}   (+-{se:.3f})")
    for spec in a.gates:
        out = []
        for opp in ("builtin", "steady"):
            rates = []
            for seat in (0, 1):
                def pol(f, m, meta):
                    x = torch.from_numpy(np.ascontiguousarray(f)).to(dev); mk = torch.from_numpy(m).to(dev)
                    acts = torch.zeros(len(f), dtype=torch.long, device=dev)
                    mine = torch.from_numpy(meta[:, 2] == seat).to(dev) if opp == "steady" else torch.ones(len(f), dtype=torch.bool, device=dev)
                    with torch.no_grad():
                        if mine.any():
                            xm, mm = x[mine], mk[mine]
                            g = gate(spec, xm)[:, None]
                            p = (1 - g) * probs(S, xm, mm, STEADY_LIMIT) + g * probs(R, xm, mm)
                            acts[mine] = sample(p)
                        if (~mine).any():
                            acts[~mine] = sample(probs(S, x[~mine], mk[~mine], STEADY_LIMIT))
                    return acts.cpu().numpy()
                if opp == "builtin":
                    res = fb.run(pol, 16, 32, a.games, seed=8_000_000, agent0="net" if seat == 0 else "builtin",
                                 agent1="builtin" if seat == 0 else "net")
                else:
                    res = fb.run(pol, 16, 32, a.games, seed=8_500_000)
                rates.append(np.mean([r["winner"] == seat for r in res]))
            out.append(float(np.mean(rates)))
        print(f"{spec:10s} {out[0]:11.3f} {out[1]:10.3f}", flush=True)


if __name__ == "__main__":
    main()
