"""A bank of game positions to compare how differently nets choose moves (2026-12-19, Cale: a way to quantify move-selection diversity to keep distinct players).

  python python/style_bank.py build --out data/full/bank/bank1.pt --nets E=...best.pt D=... J=... --games 6      (plays each net against Hard AI, per own character)
  python python/style_bank.py dist  --bank data/full/bank/bank1.pt --nets a=...pt b=...pt --out data/full/bank/dist.json

The bank is derived data (rebuildable from its seeds and the nets listed in it), not a source of truth: it holds, per own character, positions where the acting net had at
least two legal moves, pooled from several nets' games so that no single net's style dominates, with the legal-move masks and the character of the acting seat.
A net is compared by running it on the bank (no games): the distance of two nets is the mean Jensen-Shannon divergence of their move distributions
(0 identical, ln 2 = 0.693 disjoint), overall (the mean over characters, so every character counts the same) and per character; and how often their top moves agree.
Env as the panel's (see net_similarity.py).
"""
import argparse, itertools, json, os, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NCHAR = 22


def _kl(p, q):
    return (p * (torch.log(p.clamp_min(1e-9)) - torch.log(q.clamp_min(1e-9)))).sum(1)


def probs_on(net, X, M, bs=8192):
    out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            lg, _ = net(X[b:b + bs].float(), M[b:b + bs]); out.append(torch.softmax(lg.float(), 1))
    return torch.cat(out)


def distance(p, q, char, ncar=NCHAR):
    """(overall, {char: js}, top-1 agreement) of two nets' move distributions on the bank; overall = mean over the characters present."""
    m = (p + q) / 2
    js = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    per = {int(c): float(js[char == c].mean()) for c in range(ncar) if int((char == c).sum()) > 0}
    agree = float((p.argmax(1) == q.argmax(1)).float().mean())
    return float(np.mean(list(per.values()))), per, agree


def build(a):
    from hub import Hub, densify
    from hub_eval import plan
    from nets import load_net
    t0 = time.time()
    P = dict(x.split("=", 1) for x in a.nets)
    hub = Hub(workdir=tempfile.mkdtemp(prefix="bank-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, M, C, S = [], [], [], []
    per_net_cap = a.cap_per_char // max(1, len(P))
    for ni, (n, path) in enumerate(P.items()):
        net = load_net(path, hub.F, hub.A, dev)
        for c in range(NCHAR):
            matches = [("builtin", seat, a.games, a.seed + 1000 * ni + 10 * c + seat, f"--c{seat} {c}") for seat in (0, 1)]
            specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
            res, rows = hub.play(net, specs, lseat, opp, k=64, record=True, seed=a.seed + ni * 100 + c, dense=False)
            if rows is None:
                continue
            m = rows["m"]; fs = rows["fs"]
            keep = (m.sum(1) >= 2).nonzero().squeeze(1)
            if len(keep) == 0:
                continue
            pick = keep[torch.randperm(len(keep), device=keep.device)[:per_net_cap]]
            X.append(densify(fs, pick, hub.F).half().cpu()); M.append(m[pick].bool().cpu()); C.append(torch.full((len(pick),), c, dtype=torch.int16)); S.append(torch.full((len(pick),), ni, dtype=torch.int16))
            del rows
        print(f"{n}: {sum(len(x) for x in X):,} positions so far  [{time.time() - t0:.0f}s]", flush=True)
        del net
    X = torch.cat(X); M = torch.cat(M); C = torch.cat(C); S = torch.cat(S)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(dict(X=X, M=M, char=C, src=S, nets=P, games=a.games, seed=a.seed, F=hub.F, A=hub.A), a.out)
    print(f"bank: {len(X):,} positions, {int((C.bincount(minlength=NCHAR) > 0).sum())} characters  [{time.time() - t0:.0f}s]", flush=True)
    hub.close()


def dist(a):
    from nets import load_net
    B = torch.load(a.bank, map_location="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, M, C = B["X"], B["M"], B["char"].long()
    if dev.type == "cuda":
        X, M, C = X.to(dev), M.to(dev), C.to(dev)
    P = dict(x.split("=", 1) for x in a.nets)
    probs = {n: probs_on(load_net(p, B["F"], B["A"], dev).eval(), X, M) for n, p in P.items()}
    out = {}
    for i, j in itertools.combinations(P, 2):
        o, per, ag = distance(probs[i], probs[j], C)
        out[f"{i}-{j}"] = dict(js=o, top1=ag, per_char=per)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out.items():
        print(f"{k:14s} JS {v['js']:.4f}  top-1 agree {v['top1']:.3f}  worst character {max(v['per_char'].values()):.3f}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--nets", nargs="+", required=True); b.add_argument("--games", type=int, default=6, help="games per seat per character per net")
    b.add_argument("--cap-per-char", type=int, default=2800); b.add_argument("--workers", type=int, default=16); b.add_argument("--seed", type=int, default=98_000_000); b.add_argument("--out", required=True)
    d = sub.add_parser("dist"); d.add_argument("--bank", required=True); d.add_argument("--nets", nargs="+", required=True); d.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": build, "dist": dist}[a.cmd](a)


if __name__ == "__main__":
    main()
