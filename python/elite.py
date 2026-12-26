"""The elite set: a few strong nets from every island that play differently from each other (2026-12-19, Cale: keep a diverse set of high-quality nets as the main pool).

  python python/elite.py select --out data/full/elite/R.json [--size 12] [--cutoff 0.05] [--band 0.02] [--bank data/full/bank/bank1.pt]
  python python/elite.py show data/full/elite/R.json

Quality of a net = its sealed score (python/panel.py: the mean win rate against the sealed panel mains; 2026-12-21, before it the old panel's held-out mean). Style distance of two nets = the mean Jensen-Shannon
divergence of their move distributions over the position bank (python/style_bank.py: 0 identical, 0.693 disjoint; 0.003 for one island's consecutive rounds, 0.04 for ten rounds
apart, 0.14 to 0.31 between islands). Every finished main of every island with a panel row is a candidate (best.pt, the file the pools use; nets of a "nobody's
pool" island are included; the sealed panel members never are: a net that trains against its yardstick has no yardstick).

Selection, strongest first: a candidate within BAND of the best net's quality joins when its distance to every member is at least CUTOFF; if it is closer than CUTOFF to a member and
is stronger than it, it replaces that member (and may then displace others it is close to); otherwise it is skipped. At most SIZE members; a full set keeps the SIZE strongest.

--per-island N (2026-12-26, Cale: "Strong nets are strong nets"): the candidates are the N strongest nets of every island and there is no band. Without it the set shrinks as the league goes on: the 40
strongest nets come to be one family's near-copies, and an old net falls out of the band because the best one got better, not because it got worse (T's and U's sets were down to two nets).
"""
import argparse, json, os, sys
import numpy as np

SIZE, CUTOFF, BAND = 12, 0.05, 0.04


def select(cands, dist, size=SIZE, cutoff=CUTOFF, band=BAND):
    """cands: [(path, quality)]; dist(a, b) -> style distance. Returns the member paths, strongest first. (Pure: tested without nets.)"""
    cands = sorted(cands, key=lambda c: -c[1])
    if not cands:
        return []
    top = cands[0][1]
    members = []   # [(path, quality)]
    for path, q in cands:
        if q < top - band:
            break
        close = [m for m in members if dist(path, m[0]) < cutoff]
        if not close:
            members.append((path, q))
        elif q > max(m[1] for m in close):   # stronger than every net it copies: it replaces them
            members = [m for m in members if m not in close] + [(path, q)]
        if len(members) > size:
            members = sorted(members, key=lambda m: -m[1])[:size]
    return [m[0] for m in sorted(members, key=lambda m: -m[1])]


def shortlist(quality, top=40, per_island=0):
    """[(path, quality)], strongest first: the `top` strongest nets, or the per_island strongest of each island's folder. (Pure.)"""
    out, n = [], {}
    for p, q in sorted(quality.items(), key=lambda kv: -kv[1]):
        d = os.path.dirname(os.path.dirname(p.replace("\\", "/"))); n[d] = n.get(d, 0) + 1
        if not per_island or n[d] <= per_island:
            out.append((p, q))
    return out if per_island else out[:top]


def panel_candidates(db):
    """{best.pt path: sealed score} of every main scored in the current panel generation, the sealed members left out (the newest row of a net wins)."""
    from yomi.db import current_gen, sealed_members, sealed_rows
    gen, sealed = str(current_gen()), {os.path.normcase(os.path.abspath(m["path"])) for m in sealed_members()}
    out = {}
    for _, _, _, path, q, g in sealed_rows(db, "path LIKE '%-main/best.pt'"):
        if g == gen and os.path.exists(path) and os.path.normcase(os.path.abspath(path)) not in sealed:
            out[path] = q
    return out


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--out", required=True); s.add_argument("--size", type=int, default=SIZE); s.add_argument("--cutoff", type=float, default=CUTOFF)
    s.add_argument("--band", type=float, default=BAND); s.add_argument("--bank", default="data/full/bank/bank1.pt"); s.add_argument("--top", type=int, default=40, help="only the strongest N candidates are compared")
    s.add_argument("--skip", nargs="*", default=[], help="folders whose nets are left out (an island this one is compared with)")
    s.add_argument("--per-island", type=int, default=0, help="the candidates are this many of the strongest nets of every island, whatever the distance to the best one (0: the --top strongest within --band)")
    h = sub.add_parser("show"); h.add_argument("file")
    a = ap.parse_args()
    if a.cmd == "show":
        d = json.load(open(a.file))
        for m in d["members"]:
            print(f"{m['quality']:.3f}  {m['path']}")
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    from yomi import db as yomidb
    from nets import load_net
    from style_bank import probs_on, distance
    db = yomidb.connect()
    skip = tuple(d.replace("\\", "/").rstrip("/") + "/" for d in a.skip)
    cand = shortlist({p: q for p, q in panel_candidates(db).items() if not p.replace("\\", "/").startswith(skip or ("\0",))}, a.top, a.per_island)
    B = torch.load(a.bank, map_location="cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, M, C = B["X"].to(dev), B["M"].to(dev), B["char"].long().to(dev)
    probs = {}
    for p, _ in cand:
        probs[p] = probs_on(load_net(p, B["F"], B["A"], dev).eval(), X, M)
    cache = {}
    def dist(x, y):
        k = (x, y) if x < y else (y, x)
        if k not in cache:
            cache[k] = distance(probs[x], probs[y], C)[0]
        return cache[k]
    chosen = select(cand, dist, a.size, a.cutoff, 1.0 if a.per_island else a.band)
    q = dict(cand)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(size=a.size, cutoff=a.cutoff, band=a.band, candidates=len(cand), members=[dict(path=p, quality=q[p]) for p in chosen]), open(a.out, "w"), indent=1)
    print(f"{len(chosen)} members of {len(cand)} candidates")
    for p in chosen:
        print(f"  {q[p]:.3f}  {p}")


if __name__ == "__main__":
    main()
