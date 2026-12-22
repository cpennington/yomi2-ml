"""How much of a game between two strong nets is decided by the deal? (2026-12-22, Cale: the volatility of a match, for the sealed panel's swap threshold)

  python python/luck.py [--deals 512] [--reps 16] [a=path b=path ...]      consecutive pairs of nets; stored as blob data/full/exp/luck.json

A game seed fixes the characters, gems, decks and draws; the moves are sampled apart from it. Every deal is played REPS times with net A in each seat, so
  - deal sd: the spread over deals of A's true win chance (the binomial noise of REPS games taken out): the part the deal decides before anybody moves;
  - deal share: that variance over a single game's variance p(1-p); the rest is the guessing within the game and the skill gap;
  - seat pull: the correlation of A's results on the two sides of the same deal, noise taken out; -1 = the same side of the deal wins whoever plays it.
This measures luck. It is not a ceiling on the win rate: that needs the strongest known opponent of a net (exploiters: exploit_results, docs/results).
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SEED, BLOB = 17_000_000, "data/full/exp/luck.json"
PAIRS = ["D-r43=data/full/fresh/r43-reader-main/best.pt", "E-r25=data/full/seedE/r25-reader-main/best.pt",
         "R-r10=data/full/exabR/r10-reader-main/best.pt", "E-r25=data/full/seedE/r25-reader-main/best.pt",
         "R-r10=data/full/exabR/r10-reader-main/best.pt", "H-r8=data/full/forkH/r08-reader-main/best.pt"]


def summary(W):
    """W[seat, deal, rep]: 1 when A won. Pure (tested without nets)."""
    n = W.shape[2]; p = W.mean(2); m = float(W.mean())
    within = (p * (1 - p)).mean(1) * n / (n - 1)                     # per seat: the variance of one game at a fixed deal
    between = np.maximum(0.0, p.var(1, ddof=1) - within / n)         # per seat: the variance of the true win chance over deals
    cov = float(np.cov(p[0], p[1])[0, 1]); sd = float(np.sqrt(between.mean()))
    return dict(rate=m, se=float(np.sqrt(p.mean(0).var(ddof=1) / p.shape[1])), deal_sd=sd, deal_share=float(between.mean() / (m * (1 - m))),
                seat_pull=cov / float(np.sqrt(between[0] * between[1])) if between.min() > 0 else None,
                lopsided=float(((p <= 0.125) | (p >= 0.875)).mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="*", default=PAIRS); ap.add_argument("--deals", type=int, default=512); ap.add_argument("--reps", type=int, default=16)
    a = ap.parse_args(); import hub_eval
    from yomi.db import put_blob
    nets = [x.split("=", 1) for x in a.nets]; ev = hub_eval.HubEval(); out = []
    try:
        for (na, pa), (nb, pb) in zip(nets[::2], nets[1::2]):
            W = np.zeros((2, a.deals, a.reps))
            for k in range(a.reps):
                for s, rows in enumerate(ev.play((pa, 0), [((pb, 0), s, a.deals, SEED) for s in (0, 1)], seed=SEED + 1 + k)):
                    if sorted(r["seed"] for r in rows) != list(range(SEED, SEED + a.deals)):
                        raise SystemExit("the hub did not play the same deals: seeds " + str(sorted(r["seed"] for r in rows)[:3]))
                    for r in rows:
                        W[s, r["seed"] - SEED, k] = r["winner"] == s
            out.append(dict(a=na, b=nb, deals=a.deals, reps=a.reps, **summary(W))); print(out[-1], flush=True)
    finally:
        ev.close()
    put_blob(BLOB, out)


if __name__ == "__main__":
    main()
