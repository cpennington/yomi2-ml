"""Interpretability, experiments 1 and 2 (plan: https://claude.ai/artifact/39RyD8Xf2QLdEXUCwXtNVe).

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 python python/interp_probes.py --net r08=data/full/fresh/r08-reader-main/best.pt \
      --net r16=data/full/fresh/r16-reader-main/best.pt --out data/full/exp/interp

Each net plays --games per seat vs Hard AI and --self-games against itself on the GPU hub. The net sees the public
features only (feature_limit = oracle start); the recorded rows keep the oracle columns (opponent's hand and face-down
card), which give the hidden-state labels.

1. Linear probes: per label, a probe on the raw public input (baseline) and on each hidden layer's post-ReLU output.
   Fit on the first 80% of rows (rows come grouped by game), scored on the last 20%. Score: R^2 for numbers,
   explained entropy (1 - CE / CE of the class prior) for classes. "gain" = layer score - input score.
2. Direct attribution: each last-layer unit's push on the chosen move's logit, h_u * (W[a,u] - mean over legal moves
   W[l,u]), aggregated by move type: how concentrated it is (share of the top 10 / 50 units), which units lead, and how
   much comes from nearly silent units (dormancy score <= 0.025, as plasticity.Dormancy).
Writes <out>/probes-<tag>.txt, a combined probes.txt table and attrib-<tag>.npz (unit x move-type matrix).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nets import load_net
from plasticity import Dormancy
from hub import Hub, densify
from hub_eval import split

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NR = 57                      # Rank.MAX
NC, NG = 22, 6
P = 2 * NC + 2 * NG          # per-player counts start (10 each: life, meter, edge, knockdown, storm, reshuffles, hand, deck, table, shenanigans)
OFF_ZONES = P + 20
OPP_REVEALED = OFF_ZONES + 8 * NR
OPP_TABLE = OFF_ZONES + 10 * NR
PROPS = 46                   # FullEncoder PropBlock
# Rank enum order (decompiled Rank.cs): A B C D E F G J Throw HighBlock LowBlock FullBlock Dodge X Y Z S1 S2 Ability GemAbility GemSpecial ...
ATTACK = [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 20]
THROW, BLOCKS, DODGE, ABILITY, BURST = [8], [9, 10, 11], [12], [18, 19], [24]
TYPES = {"attack": ATTACK, "throw": THROW, "block": BLOCKS, "dodge": DODGE, "ability": ABILITY, "burst": BURST}
RANKS = ("A B C D E F G J Throw HighBlock LowBlock FullBlock Dodge X Y Z Super1 Super2 Ability GemAbility GemSpecial Any "
         "AnySpecial AnySuper GemBurst GemStorm None AnyNormal Bamboo Bell Bomb Cake Cherries Coin Fireworks Fish ForeignAbility "
         "Finesse1 Finesse2 Finesse3 Finesse4 Finesse5 HyperFinesse1 HyperFinesse2 HyperFinesse3 HyperFinesse4 HyperFinesse5 "
         "QuinceXBottom QuinceYBottom QuinceZBottom YomiCounter YagamiCounter DarkPact ForeignGemAbility ForeignGemSpecial "
         "ForeignGemBurst ForeignGemStorm").split()
# button choices: the vocabulary's c_* / opp_c_* moves in ordinal order (FullEncoder), then other_choice
CHOICES = sorted([m for m in json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["move_templates"]
                  if m.startswith("c_") or m.startswith("opp_c_")]) + ["other_choice"]
VERBS = ["play", "click", "opp", "oppclick"]
CHARS = json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["characters"]
MOVE_GROUPS = [f"{v} {t}" for v in ("play", "click", "opp") for t in list(TYPES) + ["other"]] + ["choice"]


def off_global():
    ph = json.load(open(os.path.join(ROOT, "data", "full", "vocab.json")))["phases"]
    return OFF_ZONES + 15 * NR + 2 * (len(ph) + 1)


def rank_type(r):
    for k, v in TYPES.items():
        if r in v:
            return k
    return "other"


def action_name(a):
    if a < 4 * NR:
        r = a % NR
        return f"{VERBS[a // NR]} {RANKS[r] if r < len(RANKS) else r}"
    i = a - 4 * NR
    return CHOICES[i] if i < len(CHOICES) else f"choice{i}"


def move_group(a):
    """Move-type group of action ids (verb x rank, then button choices)."""
    v, r = a // NR, a % NR
    g = np.full(len(a), "choice", dtype=object)
    for i in range(len(a)):
        if v[i] < 4:
            g[i] = ("play " if v[i] == 0 else "click " if v[i] == 1 else "opp ") + rank_type(int(r[i]))
    return g


def labels(X, orc, act, nc):
    """name -> (kind, target, row mask): 'reg' float targets, 'cls' int classes."""
    t = X.cpu()
    L = {}
    ones = torch.ones(len(t), dtype=torch.bool)
    # visible (sanity: a linear read of the input should already get these)
    L["my life"] = ("reg", t[:, P] * 100, ones)
    L["opp life"] = ("reg", t[:, P + 10] * 100, ones)
    L["life lead"] = ("reg", (t[:, P] - t[:, P + 10]) * 100, ones)
    L["opp hand size"] = ("reg", t[:, P + 16] * 10, ones)
    L["turn"] = ("reg", t[:, off_global()] * 30, ones)
    L["my character"] = ("cls", t[:, :nc].argmax(1), ones)
    # hidden: the opponent's unrevealed hand (oracle columns)
    hand = torch.round(4 * t[:, orc:orc + NR]); rev = torch.round(4 * t[:, OPP_REVEALED:OPP_REVEALED + NR])
    hid = (hand - rev).clamp_min(0)
    L["opp hidden cards"] = ("reg", hid.sum(1), ones)
    for k, v in TYPES.items():
        if k == "burst":
            continue
        L[f"opp holds {k}"] = ("cls", (hid[:, v].sum(1) > 0).long(), ones)
    L["opp holds super"] = ("cls", (hid[:, [16, 17]].sum(1) > 0).long(), ones)
    # hidden: the opponent's face-down card this combat (oracle table where the public table zone is empty)
    table = t[:, orc + NR:orc + 2 * NR]
    fd = (table.sum(1) > 0) & (t[:, OPP_TABLE:OPP_TABLE + NR].sum(1) == 0)
    names = list(TYPES) + ["other"]
    cls = torch.tensor([names.index(rank_type(int(r))) for r in table.argmax(1)])
    L["opp face-down type"] = ("cls", cls, fd)
    # own choice (how linearly the layer already reads as the move)
    g = move_group(act)
    L["own move type"] = ("cls", torch.tensor([MOVE_GROUPS.index(x) for x in g]), ones)
    return L


def fit(Z, y, kind, tr, te, dev, steps=400):
    """Held-out score of a linear probe from Z (standardized on train rows). The L2 strength is picked on a
    validation slice of the train rows (every 5th train block), then the probe is refit on all train rows."""
    Z = Z.to(dev).float(); mu = Z[tr].mean(0); sd = Z[tr].std(0)
    keep = sd > 1e-5; Z = (Z[:, keep] - mu[keep]) / sd[keep]
    y = y.to(dev)
    va_m = (tr // 256) % 5 == 0; fit_r, va = tr[~va_m], tr[va_m]

    def one(rows, ev, lam):
        if kind == "reg":
            yy = y.float(); ym, ys = yy[rows].mean(), yy[rows].std().clamp_min(1e-6); yt = (yy - ym) / ys
            A = torch.cat([Z[rows], torch.ones(len(rows), 1, device=dev)], 1)
            w = torch.linalg.solve(A.T @ A + lam * len(rows) * torch.eye(A.shape[1], device=dev), A.T @ yt[rows])
            p = torch.cat([Z[ev], torch.ones(len(ev), 1, device=dev)], 1) @ w
            return float(1 - ((p - yt[ev]) ** 2).mean() / yt[ev].var().clamp_min(1e-9))
        k = int(y.max()) + 1
        W = torch.zeros(Z.shape[1], k, device=dev, requires_grad=True); b = torch.zeros(k, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")
        Zr, yr = Z[rows], y[rows]

        def closure():
            opt.zero_grad(); loss = F.cross_entropy(Zr @ W + b, yr) + lam * W.square().sum(); loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad():
            ce = F.cross_entropy(Z[ev] @ W + b, y[ev])
            prior = torch.bincount(y[rows], minlength=k).float() + 1; prior = prior / prior.sum()
            ce0 = F.nll_loss(torch.log(prior)[None].expand(len(ev), -1), y[ev])
        return float(1 - ce / ce0.clamp_min(1e-9))
    lams = [1e-4, 1e-3, 1e-2, 1e-1]
    best = max(lams, key=lambda l: one(fit_r, va, l))
    return one(tr, te, best)


def collect(net_path, a, dev):
    hub = Hub()
    try:
        orc = hub.F - (4 * NR + PROPS)
        assert orc > 0 and os.environ.get("YOMI_ORACLE") == "1", "needs YOMI_ORACLE=1 (hidden-state labels)"
        net = load_net(net_path, orc, hub.A, dev).eval()
        jobs = [("net", "builtin", a.games, a.seed, 1.0), ("builtin", "net", a.games, a.seed, 1.0)]
        if a.self_games:
            jobs.append(("net", "net", a.self_games, a.seed + 500_000, 1.0))
        specs, _ = split(jobs, a.workers)
        _, rows = hub.play(net, specs, [-1] * len(specs), [None] * len(specs), k=32, record=True, feature_limit=orc,
                           record_limit=0, dense=False, seed=a.seed)
        n = len(rows["a"])
        i = torch.sort(torch.randperm(n, generator=torch.Generator().manual_seed(0))[:a.rows])[0].to(dev)   # keep game order
        X = densify(rows["fs"], i, rows["nf"])
        return net, orc, X, rows["m"][i], rows["a"][i].cpu().numpy(), n
    finally:
        hub.close()


def run(tag, path, a, dev, table):
    t0 = time.time()
    net, orc, X, M, act, n_all = collect(path, a, dev)
    Xp = X[:, :orc]
    d = Dormancy(net)
    with torch.no_grad():
        acts = [torch.cat(z) for z in zip(*[d.activations(Xp[j:j + 8192]) for j in range(0, len(Xp), 8192)])]
    d.hook.remove()
    n = len(Xp)
    # test rows: a fixed 20% of 256-row blocks (about two games each), drawn across the vs-Hard and self-play rows
    blk = torch.arange(n) // 256; nb = int(blk.max()) + 1
    test_blk = torch.zeros(nb, dtype=torch.bool); test_blk[torch.randperm(nb, generator=torch.Generator().manual_seed(1))[:max(1, nb // 5)]] = True
    is_te = test_blk[blk]
    L = labels(X, orc, act, NC)
    out = [f"{tag}: {path}\n  {n:,} of {n_all:,} positions (vs Hard both seats {a.games} games each, self {a.self_games}); "
           f"hidden layers {len(acts)} x {acts[0].shape[1]}; act head {hasattr(net, 'act')}  [{time.time() - t0:.0f}s]\n"]
    out.append(f"  {'label':<22} {'kind':<4} {'rows':>7} {'input':>7} " + " ".join(f"{'L' + str(j):>7}" for j in range(len(acts))) + "   best gain")
    for name, (kind, y, mask) in L.items():
        idx = torch.nonzero(mask).flatten()
        if kind == "cls" and len(torch.unique(y[idx])) < 2 or len(idx) < 500:
            continue
        tr = idx[~is_te[idx]].to(dev); te = idx[is_te[idx]].to(dev)
        if len(te) < 100:
            continue
        s_in = fit(Xp, y, kind, tr, te, dev)
        s = [fit(h, y, kind, tr, te, dev) for h in acts]
        jb = int(np.argmax(s))
        out.append(f"  {name:<22} {kind:<4} {len(idx):>7} {s_in:>7.3f} " + " ".join(f"{v:>7.3f}" for v in s)
                   + f"   L{jb} {s[jb] - s_in:+.3f}")
        table.setdefault(name, {})[tag] = (s_in, s)
    # direct attribution on the last layer
    h = acts[-1].float(); W = net.pi.weight.detach().float()            # [n, H], [A, H]
    Mf = M.float(); legal_mean = (Mf @ W) / Mf.sum(1, keepdim=True).clamp_min(1)   # [n, H]
    at = torch.as_tensor(act, device=dev)
    C = h * (W[at] - legal_mean)                                 # [n, H] push on the chosen move vs the legal average
    score = h.mean(0) / h.mean().clamp_min(1e-12); quiet = score <= 0.025
    g = move_group(act); groups = [x for x in sorted(set(g)) if (g == x).sum() >= 200]
    mat = np.zeros((len(groups), h.shape[1]), np.float32)
    out.append(f"\n  direct attribution (last layer; {int(quiet.sum())} nearly silent units)")
    out.append(f"  {'move type':<16} {'rows':>7} {'top10':>6} {'top50':>6} {'quiet':>6}  leading units (mean push)")
    for gi, name in enumerate(groups):
        sel = torch.as_tensor(np.nonzero(g == name)[0], device=dev)
        c = C[sel].mean(0); mat[gi] = c.cpu().numpy()
        ab = c.abs(); tot = ab.sum().clamp_min(1e-12); srt = ab.sort(descending=True)
        top = ", ".join(f"{int(u)}:{float(c[u]):+.2f}" for u in srt.indices[:6])
        out.append(f"  {name:<16} {len(sel):>7} {float(srt.values[:10].sum() / tot):>6.1%} {float(srt.values[:50].sum() / tot):>6.1%} "
                   f"{float(ab[quiet].sum() / tot):>6.1%}  {top}")
    if len(groups) > 1:   # how much the move types share their leading units
        tops = [set(np.argsort(-np.abs(mat[i]))[:50].tolist()) for i in range(len(groups))]
        ov = [len(tops[i] & tops[j]) / 50 for i in range(len(groups)) for j in range(i + 1, len(groups))]
        out.append(f"  top-50 overlap between move types: mean {np.mean(ov):.0%}, max {np.max(ov):.0%}")
    # per character: for the same output action, do different characters lean on different units? Compared with a
    # noise baseline: the overlap between two random halves of one character's rows.
    mych = X[:, :NC].argmax(1).cpu().numpy()
    ids, cnts = np.unique(act, return_counts=True)
    out.append(f"\n  per-character attribution (top-50 units by mean push on the chosen move; characters with >= 150 rows)")
    out.append(f"  {'action':<18} {'chars':>5} {'between':>8} {'within':>7}  most distinct character (overlap with the rest)")
    for aid in ids[np.argsort(-cnts)][:14]:
        if aid >= 4 * NR:
            continue
        tops, halves, chs = [], [], []
        for ch in range(NC):
            r = np.nonzero((act == aid) & (mych == ch))[0]
            if len(r) < 150:
                continue
            c = C[torch.as_tensor(r, device=dev)]
            tops.append(set(torch.topk(c.mean(0).abs(), 50).indices.tolist())); chs.append(ch)
            perm = np.random.default_rng(ch).permutation(len(r)); h1, h2 = perm[:len(r) // 2], perm[len(r) // 2:]
            t1 = set(torch.topk(c[torch.as_tensor(h1, device=dev)].mean(0).abs(), 50).indices.tolist())
            t2 = set(torch.topk(c[torch.as_tensor(h2, device=dev)].mean(0).abs(), 50).indices.tolist())
            halves.append(len(t1 & t2) / 50)
        if len(tops) < 3:
            continue
        pair = [[len(tops[i] & tops[j]) / 50 for j in range(len(tops)) if j != i] for i in range(len(tops))]
        odd = int(np.argmin([np.mean(p) for p in pair]))
        cname = CHARS[chs[odd]] if chs[odd] < len(CHARS) else chs[odd]
        out.append(f"  {action_name(int(aid)):<18} {len(tops):>5} {np.mean([np.mean(p) for p in pair]):>8.0%} {np.mean(halves):>7.0%}  "
                   f"{cname} ({np.mean(pair[odd]):.0%})")
    out.append("  between: mean top-50 overlap across characters; within: split-half overlap inside one character (noise ceiling)")
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"attrib-{tag}.npz"), groups=np.array(groups), mat=mat, score=score.cpu().numpy())
    txt = "\n".join(out) + "\n"
    open(os.path.join(a.out, f"probes-{tag}.txt"), "w").write(txt)
    print(txt, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="append", required=True, help="tag=checkpoint (repeat)")
    ap.add_argument("--games", type=int, default=256, help="games per seat vs Hard AI")
    ap.add_argument("--self-games", type=int, default=256)
    ap.add_argument("--rows", type=int, default=60_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7_300_000)
    ap.add_argument("--out", default="data/full/exp/interp")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    table = {}
    tags = []
    for spec in a.net:
        tag, path = spec.split("=", 1); tags.append(tag)
        run(tag, path, a, dev, table)
    # one table over nets: best layer's gain over the input probe, per label
    lines = [f"{'label':<22} " + " ".join(f"{t:>16}" for t in tags), "  (per net: best layer score / gain over the input probe)"]
    for name, per in table.items():
        cells = []
        for t in tags:
            if t in per:
                s_in, s = per[t]; jb = int(np.argmax(s)); cells.append(f"L{jb} {s[jb]:.3f}/{s[jb] - s_in:+.3f}")
            else:
                cells.append("-")
        lines.append(f"{name:<22} " + " ".join(f"{c:>16}" for c in cells))
    txt = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "probes.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
