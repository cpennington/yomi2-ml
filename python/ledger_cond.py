"""Does the resource ledger's exchange rate depend on the matchup and the game stage? (2026-12-21, Cale: "the value of the various resources
would change depending on the matchup and the game state".)

  python python/ledger_cond.py data/full/exp/ledger/E-*.pt [--out data/full/exp/ledger/cond.npz]
  python python/ledger_cond.py --db 400000      # the newest rows training logged (python/ledger_log.py); the supervisor runs this after each
                                                # island round: a learning curve, then the fitted prices into yomi.db's blobs table ("ledger")

Same boundaries and quantities as ledger_fit.py (the learner's state at each combat boundary, game result as the label, 70/30 split by game).
Compares held-out log-loss of logistic models whose every price may shift with:
  flat      the ledger as in ledger_fit.py
  stage     x late game (either player reshuffled, or either at 30 life or less). No term for the opponent being Hard or a net
            (2026-12-21, Cale): a planner does not know who it plays, and that term mostly absorbed the win-rate difference.
  chars     x my character and x the opponent's character (one-hot each, not the pair: about 50 games per pair is too few)
  both      stage and chars
L2 strength picked on a validation part of the training games. Then prints, from the best model, each character's price of a card in my
hand, a card in theirs, a point of meter and a knockdown, in life points (that character's coefficient / its life-difference coefficient),
and the same early against late.
"""
import argparse
import json
import os
import numpy as np
import torch
from combat_credit_analyse import segments
from ledger_fit import quantities

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARS = json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["characters"]
NC = len(CHARS)


def load(paths):
    rows = []   # (file, game, quantities, my char, their char, late, vs net, won)
    names = None
    for fi, path in enumerate(paths):
        D = torch.load(path, weights_only=False)
        if "result" not in D:
            continue
        X, segs = segments(D)
        actor = D["actor"].numpy()
        vs_net = float(str(D.get("opp", "builtin")).endswith(".pt"))
        for s in segs:
            res = D["result"].get(int(s[0]))
            if res is None or res["winner"] not in (0, 1):
                continue
            q = quantities(X, s[1]); names = list(q)
            x = X[s[1]].float().numpy()
            mc, oc = int(np.argmax(x[:NC])), int(np.argmax(x[NC:2 * NC]))
            late = float(q["my reshuffles"] + q["their reshuffles"] > 0 or min(x[56], x[66]) * 100 <= 30)
            rows.append((fi, int(s[0]), np.array(list(q.values()), np.float32), mc, oc, late, vs_net, float(res["winner"] == actor[s[1]])))
        print(f"{path}: {sum(1 for r in rows if r[0] == fi)} boundaries", flush=True)
        del D, X
    return rows, names


def situation(Q):
    """(2026-12-21, Cale) knockdown and edge priced by what the other side can answer with: the opponent's expected blocks and dodges in hand
    (revealed ones plus unseen ones in the share of their unseen cards that are in hand) and hand size, against my knockdown and their edge my
    blocks, dodges and hand size. Needs the quantities ledger_log logs (full blocks and reversals over speed 10 apart, Cale 2026-12-21)."""
    share = Q[:, 3] / np.maximum(1, Q[:, 3] + Q[:, 13])
    their_blocks = Q[:, 22] + (Q[:, 25] + Q[:, 26]) * share; their_full = Q[:, 27] * share   # (revealed full blocks stay in their_blocks: ranks only)
    their_dodges = Q[:, 23] + Q[:, 24] * share; their_rev = Q[:, 28] * share
    my_blocks = Q[:, 31] + Q[:, 32]; my_full = Q[:, 33]; my_dodges = Q[:, 30]; my_rev = Q[:, 29]   # by card type
    them = np.stack([their_blocks, their_full, their_dodges, their_rev, Q[:, 3]], 1); me = np.stack([my_blocks, my_full, my_dodges, my_rev, Q[:, 2]], 1)
    return np.concatenate([them[:, :4], Q[:, 9:10] * them, Q[:, 6:7] * them, Q[:, 8:9] * me, Q[:, 7:8] * me], 1)


_T = ("their blocks", "their full blocks", "their dodges", "their reversals", "their hand"); _M = ("my blocks", "my full blocks", "my dodges", "my reversals", "my hand")
SITU = ["their expected blocks", "their expected full blocks", "their expected dodges", "their expected reversals"] + [
    f"{a} x {b}" for a, bs in (("them knocked down", _T), ("my edge", _T), ("me knocked down", _M), ("their edge", _M)) for b in bs]


COPIES = (("block", (31, 32)), ("full block", (33,)), ("dodge", (30,)), ("reversal", (29,)), ("medium attack", (35,)), ("slow attack", (34,)), ("throw", (36,)))


def copies(Q):
    """(2026-12-22, Cale: card types) for each type in my hand: is there one, are there two. The straight-line counts are quantities already, so these let a first and a second copy differ from the later ones."""
    out = []
    for _, ix in COPIES:
        n = Q[:, list(ix)].sum(1); out += [np.minimum(n, 1), np.clip(n - 1, 0, 1)]
    return np.stack(out, 1)


def type_prices(w, k):
    """{type: (first copy, second copy)} in life points, early game: hand size, the straight-line count (its mean over the type's columns) and the copy terms. w: a situ or all model's weights."""
    o = 2 * k + 1 + len(SITU)
    return {t: tuple(float((w[2] + np.mean([w[i] for i in ix]) + w[o + 2 * j + c]) / w[0]) for c in (0, 1)) for j, (t, ix) in enumerate(COPIES)}


CHAR_Q = [0, 2, 3, 4, 5, 6, 7, 8, 9]   # life difference, hand sizes, meters, edges, knockdowns


def design(rows, mode):
    Q = np.stack([r[2] for r in rows]); n, k = Q.shape
    blocks = [Q]
    if mode in ("stage", "both", "situ", "all"):
        late = np.array([r[5] for r in rows], np.float32)[:, None]
        blocks += [Q * late, late]
    if mode in ("situ", "all"):
        blocks += [situation(Q), copies(Q)]
    if mode in ("chars", "both", "all"):
        mc = np.zeros((n, NC), np.float32); mc[np.arange(n), [r[3] for r in rows]] = 1
        oc = np.zeros((n, NC), np.float32); oc[np.arange(n), [r[4] for r in rows]] = 1
        Qc = Q if mode != "all" else Q[:, CHAR_Q]   # "all": only the main quantities per character, so 600k rows stay a few GB
        blocks += [(Qc[:, :, None] * mc[:, None, :]).reshape(n, -1), mc, (Qc[:, :, None] * oc[:, None, :]).reshape(n, -1), oc]
    return np.concatenate(blocks, 1)


def fit(X, y, l2, steps=300):
    X = torch.tensor(X); y = torch.tensor(y)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
    Z = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    wr = (w / sd).detach(); br = (b - (w * mu / sd).sum()).detach()
    return wr.numpy(), float(br)


def logloss(X, y, w, b):
    z = X @ w + b; p = 1 / (1 + np.exp(-z))
    return float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))


def from_db(n):
    import ledger_log
    L = ledger_log.load(n)
    if L is None:
        return [], None
    Q, mc, oc, late, won, grp = L
    rows = [(0, g, q, int(m), int(o), float(l), 0.0, float(w)) for q, m, o, l, w, g in zip(Q, mc, oc, late, won, grp)]
    return rows, NAMES


NAMES = ["life difference", "my life", "my hand size", "their hand size", "my meter", "their meter", "my edge", "their edge", "me knocked down",
         "them knocked down", "my storm used", "their storm used", "my deck", "their deck", "my reshuffles", "their reshuffles", "my high blocks",
         "my low blocks", "my full blocks", "my dodges", "my throws", "my burst held", "their revealed blocks", "their revealed dodges",
         "their unseen dodges", "their unseen low blocks", "their unseen high blocks", "their unseen full blocks",
         "their unseen reversals", "my reversals in hand", "my dodges (type)", "my low blocks (type)", "my high blocks (type)", "my full blocks (type)",
         "my slow attacks", "my medium attacks", "my throws (type)", "their unseen slow attacks", "their unseen medium attacks", "their unseen throws"]


def db_main(n):
    """Refit from training's ledger rows: held-out log-loss of flat, stage and both on a quarter, half and all of the training groups
    (does the character fit still gain with data?), then the prices of the best model on all rows into blobs("ledger")."""
    import time
    rows, names = from_db(n)
    if len(rows) < 20_000:
        print(f"ledger: {len(rows)} rows logged so far; waiting for 20,000"); return
    groups = sorted({r[1] for r in rows}); rng = np.random.default_rng(0); rng.shuffle(groups)
    test = set(groups[:int(0.3 * len(groups))]); trg = groups[int(0.3 * len(groups)):]
    te = [r for r in rows if r[1] in test]
    y = lambda rs: np.array([r[7] for r in rs], np.float32)
    curve = {}
    for frac in (0.25, 0.5, 1.0):
        keep = set(trg[:max(1, int(frac * len(trg)))]); tr = [r for r in rows if r[1] in keep]
        for mode in ("flat", "stage", "situ", "all"):
            w, b = fit(design(tr, mode), y(tr), 1e-3, steps=200)
            curve[f"{mode}@{frac}"] = round(logloss(design(te, mode), y(te), w, b), 5)
        print(f"  {frac:.2f} of the training rows ({len(tr)}): " + "  ".join(f"{m} {curve[f'{m}@{frac}']:.4f}" for m in ("flat", "stage", "situ", "all")), flush=True)
    mode = min(("flat", "stage", "situ", "all"), key=lambda m: curve[f"{m}@1.0"])
    w, b = fit(design(rows, mode), y(rows), 1e-3, steps=300)
    from yomi.db import connect
    db = connect()
    db.execute("INSERT OR REPLACE INTO blobs VALUES('ledger', ?, ?)", (time.time(), json.dumps(
        {"mode": mode, "rows": len(rows), "names": names, "chars": CHARS, "w": [float(v) for v in w], "b": b, "curve": curve,
         "note": "design(): quantities, then (stage, situ, all) x late and late, then (situ, all) situation() and copies(), then (chars, all) x my char, my char, x their char, their char"})))
    if mode in ("situ", "all"):   # what a knockdown on them is worth (early game, life points) by their expected blocks and dodges in hand, at 6 cards
        k = len(names); o = 2 * k + 1
        kd = lambda b, f, d, r: (w[9] + w[o + 4] * b + w[o + 5] * f + w[o + 6] * d + w[o + 7] * r + w[o + 8] * 6) / w[0]
        print("  knockdown on them, early, their hand 6 (life points): " + "  ".join(
            f"{lab} {kd(*v):+.1f}" for lab, v in (("no defense", (0, 0, 0, 0)), ("1 block", (1, 0, 0, 0)), ("2 blocks", (2, 0, 0, 0)), ("1 full block", (0, 1, 0, 0)),
                                                  ("1 dodge", (0, 0, 1, 0)), ("1 reversal", (0, 0, 0, 1)), ("block+dodge+reversal", (1, 0, 1, 1)))), flush=True)
        print("  a card in my hand by type, early, first and second copy (life points): " + "  ".join(f"{t} {a:+.1f} {b_:+.1f}" for t, (a, b_) in type_prices(w, k).items()), flush=True)
    db.commit(); db.close()
    print(f"ledger: {mode} fitted on {len(rows)} rows -> blobs('ledger')")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rows", nargs="*"); ap.add_argument("--out", default="")
    ap.add_argument("--db", type=int, default=0, help="refit from the newest N rows training logged instead of .pt files")
    a = ap.parse_args()
    torch.set_num_threads(4)   # leave the CPU to the game workers
    if a.db:
        torch.set_num_threads(2)
        return db_main(a.db)
    rows, names = load(a.rows)
    games = sorted({(r[0], r[1]) for r in rows}); rng = np.random.default_rng(0); rng.shuffle(games)
    test = set(games[:int(0.3 * len(games))]); val = set(games[int(0.3 * len(games)):int(0.4 * len(games))])
    tr = [r for r in rows if (r[0], r[1]) not in test]; te = [r for r in rows if (r[0], r[1]) in test]
    fit_ = [r for r in tr if (r[0], r[1]) not in val]; va = [r for r in tr if (r[0], r[1]) in val]
    y = lambda rs: np.array([r[7] for r in rs], np.float32)
    print(f"\n{len(tr)} training boundaries, {len(te)} held out", flush=True)
    best = None
    for mode in ("flat", "stage", "chars", "both"):
        Xf, Xv = design(fit_, mode), design(va, mode)
        lls = {}
        for l2 in (1e-5, 1e-4, 1e-3):
            w, b = fit(Xf, y(fit_), l2); lls[l2] = logloss(Xv, y(va), w, b)
        l2 = min(lls, key=lls.get)
        Xt, Xe = design(tr, mode), design(te, mode)
        w, b = fit(Xt, y(tr), l2); ll = logloss(Xe, y(te), w, b)
        acc = float(np.mean(((Xe @ w + b) > 0) == (y(te) > 0.5)))
        print(f"  {mode:6s} {Xt.shape[1]:5d} inputs, L2 {l2:g}: held-out log-loss {ll:.4f}, accuracy {acc:.1%}", flush=True)
        if best is None or ll < best[1]:
            best = (mode, ll, w, b)
    mode, ll, w, b = best
    k = len(names); ix = {n: i for i, n in enumerate(names)}
    print(f"\nbest: {mode}")
    keys = ["my hand size", "their hand size", "my meter", "them knocked down", "me knocked down", "my edge", "my burst held"]
    off = k
    if mode in ("stage", "both"):
        wl = w[off:off + k]
        print("\n  price in life points          early     late")
        for n_ in names:
            i = ix[n_]
            pr = lambda late: (w[i] + late * wl[i]) / (w[0] + late * wl[0])
            print(f"  {n_:26s} {pr(0):+8.2f} {pr(1):+8.2f}")
        off += k + 1
    if mode in ("chars", "both"):
        wm = w[off:off + k * NC].reshape(k, NC); wo = w[off + k * NC + NC:off + 2 * k * NC + NC].reshape(k, NC)
        counts = np.bincount([r[3] for r in rows], minlength=NC)
        print("\n  my character   boundaries  card in my hand  card in theirs  meter  knockdown on them   (life points; my character's terms, average opponent)")
        for c in np.argsort(-counts):
            if counts[c] < 2000:
                continue
            pr = lambda n_: (w[ix[n_]] + wm[ix[n_], c]) / (w[0] + wm[0, c])
            print(f"  {CHARS[c]:14s} {counts[c]:10d} {pr('my hand size'):+15.2f} {pr('their hand size'):+15.2f} {pr('my meter'):+6.2f} {pr('them knocked down'):+18.2f}")
    if a.out:
        np.savez(a.out, w=w, b=b, mode=mode, names=np.array(names), chars=np.array(CHARS))
        print(f"\nweights -> {a.out}")


if __name__ == "__main__":
    main()
