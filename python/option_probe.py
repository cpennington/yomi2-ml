"""Do the nets already know what the opponent can still do? (investigation option-inputs, 2026-12-23)

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 python python/option_probe.py --net D-r49=<best.pt> [--net ...] --out data/full/exp/option-probe.txt

For each kind of answer (any block, full block, dodge, throw, reversal = attack or throw above speed 10, gem burst) the chance that the opponent holds at least one is computed from
the public counts: revealed cards, and a hand of h unseen cards drawn from the n unseen ones (what a new input would hold). Two questions, on each net's own games:
  encoded   R² of a linear probe for that chance: from the net's input, and from its best hidden layer. High in a layer = the net has worked it out.
  holds     does the opponent really hold one (hidden cards, used as labels only)? Explained log-loss (1 - loss / loss of the base rate) of the computed chance alone, of the best layer alone, and
            of the best layer with the computed chance beside it. "adds" is the last minus the layer alone, with a standard error over blocks of games: what the new input could tell the net that a
            linear read of its layers does not. Also on the rows where the opening cards are picked (phases 25, 26), where the answers matter most.
Test rows are whole blocks of about two games. The layer and the penalty are chosen on a slice of the training rows.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ledger_log import NR, OFF_ZONES, OPP_REVEALED, OFF_HIST, OFF_PROPS, REVERSAL

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFF_UNSEEN = OFF_HIST - NR   # the opponent's unseen cards by rank (the second half of the encoder's unseen block)
BURST = 24                   # Rank.GemBurst
KINDS = {"any block": [33, 34, 35], "full block": [35], "dodge": [32], "throw": list(range(16, 32)), "reversal": REVERSAL, "burst": None}   # offsets in a card-property block; burst goes by rank
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)


def chance(k, known, n, h):
    """At least one of k among h cards drawn from n, or one already known."""
    none = np.ones(len(k))
    for i in range(int(h.max(initial=0))):
        on = (i < h) & (n - i > 0)
        none = np.where(on, none * np.maximum(0, n - k - i) / np.maximum(1, n - i), none)
    return np.where(known > 0, 1.0, 1 - none)


def answers(x, orc):
    """x: encoder rows with the oracle columns -> kind: (computed chance, whether they hold one)."""
    cnt = lambda o, js: np.rint(x[:, [o + j for j in js]].sum(1) * 4)
    n = np.rint(x[:, OFF_UNSEEN:OFF_UNSEEN + NR].sum(1) * 4)
    h = np.rint(x[:, 72] * 10) - np.rint(x[:, OPP_REVEALED:OPP_REVEALED + NR].sum(1) * 4)   # 72: their hand size
    out = {}
    for name, js in KINDS.items():
        if js is None:
            known, k, have = cnt(OPP_REVEALED, [BURST]), cnt(OFF_UNSEEN, [BURST]), cnt(orc, [BURST])
        else:
            known, k, have = cnt(OFF_PROPS + 2 * 46, js), cnt(OFF_PROPS + 3 * 46, js), cnt(orc + 4 * NR, js)
        out[name] = (chance(k, known, n, np.maximum(h, 0)), (have > 0).astype(np.int64))
    return out


def standard(Z, tr):
    mu, sd = Z[tr].mean(0), Z[tr].std(0); keep = sd > 1e-5
    return (Z[:, keep] - mu[keep]) / sd[keep]


def ridge(Z, y, fit, ev, lam):
    ym, ys = y[fit].mean(), y[fit].std().clamp_min(1e-6)
    A = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1)
    w = torch.linalg.solve(A[fit].T @ A[fit] + lam * len(fit) * torch.eye(A.shape[1], device=Z.device), A[fit].T @ ((y[fit] - ym) / ys))
    return float(1 - ((A[ev] @ w * ys + ym - y[ev]) ** 2).mean() / y[ev].var().clamp_min(1e-9))


def logistic(Z, y, fit, ev, lam, free=0):
    """Log-loss per ev row. The last `free` columns carry no penalty (the computed chance)."""
    d = Z.shape[1]; W = torch.zeros(d + 1, device=Z.device, requires_grad=True); pen = torch.full((d,), lam, device=Z.device)
    if free:
        pen[-free:] = 0
    opt = torch.optim.LBFGS([W], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe"); Zf, yf = Z[fit], y[fit]

    def closure():
        opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(Zf @ W[:-1] + W[-1], yf) + (pen * W[:-1].square()).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return F.binary_cross_entropy_with_logits(Z[ev] @ W[:-1] + W[-1], y[ev], reduction="none")


def probe(acts, Xp, x, orc, opener, dev):
    """The table's rows for one net: a dict per kind."""
    n = len(x); blk = np.arange(n) // 256; nb = blk.max() + 1; test = np.zeros(nb, bool); test[np.random.default_rng(1).permutation(nb)[:max(1, nb // 5)]] = True
    ii = lambda m: torch.as_tensor(np.nonzero(m)[0], device=dev)
    te_m = test[blk]; va_m = ~te_m & (blk % 5 == 0); tr, te, fit, va = ii(~te_m), ii(te_m), ii(~te_m & ~va_m), ii(va_m)
    Zs = {"input": standard(Xp.float(), tr), **{f"L{i}": standard(a.float(), tr) for i, a in enumerate(acts)}}
    layers = [k for k in Zs if k != "input"]; out = []; teb = blk[te_m]; op = opener[te_m]
    for name, (p, have) in answers(x, orc).items():
        P = torch.as_tensor(p, dtype=torch.float32, device=dev); y = torch.as_tensor(have, dtype=torch.float32, device=dev)
        if P.std() < 1e-3 or not 0.002 < float(y.mean()) < 0.998:
            continue
        enc = {k: ridge(Z, P, tr, te, max(LAMS, key=lambda l: ridge(Z, P, fit, va, l))) for k, Z in Zs.items()}
        q = P.clamp(0.005, 0.995); C = torch.stack([torch.log(q / (1 - q)), P, (P >= 1).float(), (P <= 0).float()], 1); C = standard(C, tr)
        base = y[fit].mean().clamp(1e-4, 1 - 1e-4); b0 = lambda ev: F.binary_cross_entropy(base.expand(len(ev)), y[ev], reduction="none")
        lk, lam = min(((k, l) for k in layers for l in LAMS), key=lambda kl: float(logistic(Zs[kl[0]], y, fit, va, kl[1]).mean()))
        ls = {"chance": logistic(C, y, tr, te, 0.0), "layer": logistic(Zs[lk], y, tr, te, lam), "both": logistic(torch.cat([Zs[lk], C], 1), y, tr, te, lam, free=C.shape[1])}
        ls = {k: v.cpu().numpy() for k, v in ls.items()}; b = b0(te).cpu().numpy(); row = dict(kind=name, holds=float(y.mean()), enc_input=enc["input"], enc_layer=max(enc[k] for k in layers), layer=lk)
        for tag, m in (("", np.ones(len(b), bool)), ("_open", op)):
            if m.sum() < 200:
                continue
            row.update({k + tag: 1 - v[m].sum() / b[m].sum() for k, v in ls.items()}, **{"rows" + tag: int(m.sum())})
            bl, dif = teb[m], ls["layer"][m] - ls["both"][m]; per = np.array([dif[bl == u].sum() for u in np.unique(bl)])
            row["adds" + tag] = row["both" + tag] - row["layer" + tag]; row["se" + tag] = float(per.std(ddof=1) * np.sqrt(len(per)) / b[m].sum()) if len(per) > 1 else float("nan")
        out.append(row)
    return out


def table(tag, rows, head):
    f = lambda r, k: f"{r[k]:7.3f}" if k in r else "      -"
    L = [f"{tag}: {head}", "                       encoded (R2)     holds one: all rows                      | rows picking the opening cards",
         "  kind         holds   input   layer    chance   layer    both    adds     se  |  chance   layer    both    adds     se"]
    for r in rows:
        L.append(f"  {r['kind']:<11}{r['holds']:7.3f} {f(r, 'enc_input')} {f(r, 'enc_layer')}   " + " ".join(f(r, k) for k in ("chance", "layer", "both", "adds", "se")) + f"  | "
                 + " ".join(f(r, k + "_open") for k in ("chance", "layer", "both", "adds", "se")) + f"   {r['layer']}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="append", required=True, help="tag=checkpoint (repeat)")
    ap.add_argument("--games", type=int, default=256, help="games per seat vs Hard AI")
    ap.add_argument("--self-games", type=int, default=512)
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7_400_000)
    ap.add_argument("--out", default="data/full/exp/option-probe.txt")
    a = ap.parse_args()
    from interp_probes import collect
    from plasticity import Dormancy
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    ph = json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["phases"]
    names = sorted(ph) if isinstance(ph, dict) else list(ph); off_phase = OFF_ZONES + 15 * NR
    res = {}
    for spec in a.net:
        tag, path = spec.split("=", 1); t0 = time.time()
        net, orc, X, _, _, n_all = collect(path, a, dev)
        Xp = X[:, :orc]; d = Dormancy(net)
        with torch.no_grad():
            acts = [torch.cat(z) for z in zip(*[d.activations(Xp[j:j + 8192]) for j in range(0, len(Xp), 8192)])]
        d.hook.remove(); x = X.cpu().numpy()
        opener = (x[:, off_phase + names.index("25")] + x[:, off_phase + names.index("26")]) > 0
        rows = probe(acts, Xp, x, orc, opener, dev); res[tag] = rows
        txt = table(tag, rows, f"{len(x):,} of {n_all:,} positions, {opener.mean():.1%} at the openers  [{time.time() - t0:.0f}s]")
        print(txt, flush=True)
        with open(a.out, "a" if len(res) > 1 else "w") as f:
            f.write(txt + "\n")
        del X, Xp, acts, net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
