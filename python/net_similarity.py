"""How alike do these nets play? (2026-12-17, Cale: are J, K and M similar enough that one could be dropped?)

  python python/net_similarity.py --nets J=...best.pt K=... M=... E=... J23=... --games 128 --h2h 256 --out data/full/similarity/jkm

1. Shared positions: every net plays Hard AI (both seats) and the positions it decides at are pooled (so every net's own style is in the set); each net's move distribution is then
   computed on all of them (only positions with at least two legal moves). Per pair: mean Jensen-Shannon divergence (0 = identical, ln 2 = 0.693 = disjoint) and how often their most
   likely moves agree. Reference rows: the same lineage one round apart (e.g. J r24 against J r23), the usual floor for "the same player".
2. Head to head, 256 games per seat per pair.
3. Character profile: each net's win rate against Hard AI by own character (22), relative to its mean, correlated between pairs (from the games of step 1, same deals for every net).
Env as the panel's: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50.
"""
import argparse, itertools, json, os, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import Hub, densify
from hub_eval import plan
from nets import load_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True, help="name=path")
    ap.add_argument("--games", type=int, default=128, help="games per seat against Hard AI per net (the shared positions, the character profile)")
    ap.add_argument("--h2h", type=int, default=256, help="games per seat per pair")
    ap.add_argument("--pairs", default="", help="head-to-head pairs A-B,C-D (default: all pairs of the first --h2h-nets nets)")
    ap.add_argument("--h2h-nets", type=int, default=3)
    ap.add_argument("--max-positions", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=97_000_000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    P = dict(x.split("=", 1) for x in a.nets); names = list(P)
    hub = Hub(workdir=tempfile.mkdtemp(prefix="sim-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {n: load_net(p, hub.F, hub.A, dev) for n, p in P.items()}
    out = dict(nets=P, games=a.games)
    # 1 + 3: positions and character profiles from each net's games against Hard AI
    X, M, prof = [], [], {}
    for ni, n in enumerate(names):
        matches = [("builtin", seat, a.games, a.seed + 10_000 * seat) for seat in (0, 1)]   # the same seeds (deals) for every net
        specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
        res, rows = hub.play(nets[n], specs, lseat, opp, k=a.k, record=True, seed=a.seed + ni, dense=False)
        seat_of = [m[1] for m in matches]
        byc = {}
        for r in res:
            c = r["c0"] if seat_of[wjob[r["worker"]]] == 0 else r["c1"]
            w = r["winner"] == seat_of[wjob[r["worker"]]]
            byc.setdefault(c, []).append(w)
        prof[n] = {int(c): float(np.mean(v)) for c, v in byc.items() if len(v) >= 8}
        m = rows["m"]; fs = rows["fs"]; n_rows = len(m)
        pick = torch.randperm(n_rows, device=dev)[:a.max_positions // len(names)]
        X.append(densify(fs, pick, hub.F).half()); M.append(m[pick].bool())
        del rows
    X = torch.cat(X); M = torch.cat(M)
    multi = M.sum(1) >= 2; X, M = X[multi], M[multi]
    print(f"{len(X):,} shared positions with at least two legal moves  [{time.time() - t0:.0f}s]", flush=True)
    probs = {}
    with torch.no_grad():
        for n in names:
            ps = []
            for b in range(0, len(X), 8192):
                lg, _ = nets[n](X[b:b + 8192].float(), M[b:b + 8192]); ps.append(torch.softmax(lg.float(), 1))
            probs[n] = torch.cat(ps)
    js, agree, ent = {}, {}, {n: float(-(probs[n] * torch.log(probs[n].clamp_min(1e-9))).sum(1).mean()) for n in names}
    for i, j in itertools.combinations(names, 2):
        p, q = probs[i], probs[j]; mm = (p + q) / 2
        kl = lambda a_, b_: (a_ * (torch.log(a_.clamp_min(1e-9)) - torch.log(b_.clamp_min(1e-9)))).sum(1)
        js[f"{i}-{j}"] = float((0.5 * kl(p, mm) + 0.5 * kl(q, mm)).mean()); agree[f"{i}-{j}"] = float((p.argmax(1) == q.argmax(1)).float().mean())
    out.update(positions=len(X), js=js, top1_agreement=agree, entropy=ent)
    # 3: profile correlation
    corr = {}
    for i, j in itertools.combinations(names, 2):
        cs = sorted(set(prof[i]) & set(prof[j]))
        if len(cs) >= 8:
            ri = np.array([prof[i][c] for c in cs]); rj = np.array([prof[j][c] for c in cs])
            corr[f"{i}-{j}"] = float(np.corrcoef(ri - ri.mean(), rj - rj.mean())[0, 1])
    out["character_profile_corr"] = corr; out["win_vs_hard_by_net"] = {n: float(np.mean([w for c in prof[n] for w in [prof[n][c]]])) for n in names}
    # 2: head to head
    pairs = [tuple(p.split("-")) for p in a.pairs.split(",") if p] or list(itertools.combinations(names[:a.h2h_nets], 2))
    h2h = {}
    for k, (i, j) in enumerate(pairs):
        matches = [(P[j], seat, a.h2h, a.seed + 5_000_000 + 10_000 * (2 * k + seat)) for seat in (0, 1)]
        specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
        res, _ = hub.play(nets[i], specs, lseat, opp, k=a.k, record=False, seed=a.seed + 100 + k)
        w = [r["winner"] == matches[wjob[r["worker"]]][1] for r in res]
        h2h[f"{i}-{j}"] = float(np.mean(w)); print(f"{i} beats {j}: {np.mean(w):.3f} ({len(w)} games)  [{time.time() - t0:.0f}s]", flush=True)
    out["head_to_head"] = h2h; hub.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print("pair        JS divergence   top-1 agreement   profile corr   head to head")
    for k in js:
        print(f"{k:10s}  {js[k]:.4f}          {agree[k]:.3f}             {corr.get(k, float('nan')):+.2f}           {h2h.get(k, float('nan')):.3f}")


if __name__ == "__main__":
    main()
