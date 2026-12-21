"""Resource ledger (rules-review idea 2, 2026-12-20): what are hand cards, meter and position worth in life points?

  python python/ledger_fit.py data/full/exp/ledger/E-hard.pt [more .pt from combat_credit.py collect] [--gameend data/full/exp/ledger/end]

At each combat boundary (the learner's first decision after a combat, as in combat_credit_analyse.segments) take a small set of public
quantities from the learner's side, and fit a logistic model of the game result on them, on 70% of the games:
  life difference, my life, hand sizes, meter, edge, knockdown, gem storm used, deck sizes, reshuffles, and in my hand: blocks (high, low,
  full), dodges, throws, the burst; the opponent's revealed blocks and dodges.
Prints held-out log-loss and accuracy for life alone and for the ledger, each quantity's coefficient as life points (coefficient / the
life-difference coefficient), and the doc's test: correlation with the game result of the ledger's change over one combat, against the
damage balance over one and three combats.
--gameend: per-pid files written by the engine with YOMI_GAMEEND_OUT (seed winner turn moves life0 life1 reshuffles0 reshuffles1 ...):
the share of games that reached the first reshuffle and that ended on time over (a second reshuffle).
"""
import argparse
import glob
import numpy as np
import torch
from combat_credit_analyse import segments

NR, OFF_ZONES = 57, 76
MY_HAND, OPP_REVEALED = OFF_ZONES, OFF_ZONES + 8 * NR


def quantities(X, r):
    x = X[r].float().numpy()
    hand = lambda rk: x[MY_HAND + rk] * 4
    rev = lambda rk: x[OPP_REVEALED + rk] * 4
    q = {
        "life difference": (x[56] - x[66]) * 100, "my life": x[56] * 100,
        "my hand size": x[62] * 10, "their hand size": x[72] * 10,
        "my meter": x[57] * 10, "their meter": x[67] * 10,
        "my edge": x[58], "their edge": x[68], "me knocked down": x[59], "them knocked down": x[69],
        "my storm used": x[60], "their storm used": x[70],
        "my deck": x[63] * 40, "their deck": x[73] * 40, "my reshuffles": x[61] * 3, "their reshuffles": x[71] * 3,
        "my high blocks": hand(9), "my low blocks": hand(10), "my full blocks": hand(11), "my dodges": hand(12), "my throws": hand(8), "my burst held": hand(24),
        "their revealed blocks": rev(9) + rev(10) + rev(11), "their revealed dodges": rev(12),
    }
    return q


def fit_logistic(Xtr, ytr, l2=1e-3, steps=400):
    Xt = torch.tensor(Xtr, dtype=torch.float64); yt = torch.tensor(ytr, dtype=torch.float64)
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
    w = torch.zeros(Xt.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    Z = (Xt - mu) / sd

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt) + l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    wr = (w / sd).detach(); br = (b - (w * mu / sd).sum()).detach()   # weights on the raw quantities
    return lambda X: (torch.tensor(X, dtype=torch.float64) @ wr + br).numpy(), wr.numpy()


def scores(logit, y):
    p = 1 / (1 + np.exp(-logit))
    ll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    return ll, np.mean((p > 0.5) == (y > 0.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rows", nargs="+"); ap.add_argument("--gameend", default="")
    a = ap.parse_args()
    B = []   # (file, game key, row, won, segment index within the game, damage over this combat)
    names = None
    for fi, path in enumerate(a.rows):
        D = torch.load(path, weights_only=False)
        if "result" not in D:
            print(f"{path}: no per-game results (collected before 2026-12-20's combat_credit change); skipped"); continue
        X, segs = segments(D)
        actor = D["actor"].numpy()
        bygame = {}
        for s in segs:
            bygame.setdefault(s[0], []).append(s)
        for k, ss in bygame.items():
            res = D["result"].get(int(k))
            if res is None or res["winner"] not in (0, 1):
                continue
            for j, s in enumerate(ss):
                won = float(res["winner"] == actor[s[1]])
                q = quantities(X, s[1])
                names = list(q)
                B.append((fi, int(k), j, won, s[5], np.array(list(q.values()), np.float64)))
        print(f"{path}: {len(bygame)} games, {sum(1 for b in B if b[0] == fi)} combat boundaries with a decided result; opponent {D.get('opp', 'builtin')}")
    if not B:
        return
    games = sorted({(b[0], b[1]) for b in B}); rng = np.random.default_rng(0); rng.shuffle(games)
    test = set(games[:int(0.3 * len(games))])
    tr = [b for b in B if (b[0], b[1]) not in test]; te = [b for b in B if (b[0], b[1]) in test]
    Qtr = np.stack([b[5] for b in tr]); Qte = np.stack([b[5] for b in te]); ytr = np.array([b[3] for b in tr]); yte = np.array([b[3] for b in te])
    print(f"\n{len(tr)} training boundaries ({len(games) - len(test)} games), {len(te)} held out ({len(test)} games); the learner won {ytr.mean():.1%}")
    f_life, _ = fit_logistic(Qtr[:, :1], ytr)
    f_all, w = fit_logistic(Qtr, ytr)
    for label, f, Q in (("life difference only", f_life, Qte[:, :1]), ("ledger", f_all, Qte)):
        ll, acc = scores(f(Q), yte)
        print(f"  {label:22s} held-out log-loss {ll:.4f} (coin flip 0.6931), accuracy {acc:.1%}")
    print("\n  quantity                 coefficient   in life points (coefficient / life-difference coefficient)")
    for n_, wi in zip(names, w):
        print(f"  {n_:24s} {wi:+.4f}      {wi / w[0]:+7.2f}")
    # the doc's test: one-combat ledger change against damage over one and three combats, as predictors of the result
    led = {}
    for b in te:
        led[(b[0], b[1], b[2])] = b
    L = f_all(Qte)
    li = {(b[0], b[1], b[2]): L[i] for i, b in enumerate(te)}
    d1, d3, dl, y = [], [], [], []
    for (fi, k, j), b in led.items():
        if (fi, k, j + 1) in li:
            dl.append(li[(fi, k, j + 1)] - li[(fi, k, j)]); d1.append(b[4]); y.append(b[3])
            d3.append(sum(led[(fi, k, j + t)][4] for t in range(3)) if all((fi, k, j + t) in led for t in range(3)) else np.nan)
    d1, d3, dl, y = map(np.array, (d1, d3, dl, y)); ok = ~np.isnan(d3)
    c = lambda u, v: np.corrcoef(u, v)[0, 1]
    print(f"\n  correlation with the game result over {len(y)} held-out combats: one-combat ledger change {c(dl, y):+.3f}, one-combat damage {c(d1, y):+.3f}; "
          f"where three combats follow ({ok.sum()}): ledger change {c(dl[ok], y[ok]):+.3f}, three-combat damage {c(d3[ok], y[ok]):+.3f}")
    if a.gameend:
        rows = []
        for p in glob.glob(a.gameend + "*"):   # per-pid files: <prefix>.<pid>, or <prefix>-<seed>.<pid>
            for line in open(p):
                f = line.split("\t")
                if len(f) >= 8:
                    rows.append((int(f[1]), int(f[2]), int(f[6]), int(f[7])))
        if rows:
            R = np.array(rows)
            first = np.mean(np.maximum(R[:, 2], R[:, 3]) >= 1); over = np.mean(np.maximum(R[:, 2], R[:, 3]) >= 2)
            print(f"\n  game ends ({len(R)} games): reached the first reshuffle {first:.1%}, ended on time over {over:.2%}, no winner {np.mean(R[:, 0] < 0):.2%}, mean turns {R[:, 1].mean():.1f}")


if __name__ == "__main__":
    main()
