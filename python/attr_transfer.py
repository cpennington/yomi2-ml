"""Does scoring cards by their attributes carry what a net learns over to characters it never trained on? (investigation card-attributes; Cale, 2026-12-25)

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE= python python/attr_transfer.py --teacher data/full/exabT/r14-reader-main/best.pt --out data/full/exp/attr [--blocks 150]

New nets learn to copy a strong net's odds from its own games: the same rows, the same start weights, in three arms.
  plain     sees no position with a held-out character, on either side
  attr      the same rows; the attribute head (act_head.py) scores a card also by its kind, speed, damage, knockdown and so on
  all       plain, but sees every character: how well the held-out ones could be learned
Then, on other games: how far each is from the teacher's odds (KL) and how often it has the same favorite, for held-out and trained characters; and its win rate playing them against the teacher and Hard AI,
the same deals for every arm. The input columns of the held-out characters start at zero in every arm, so an untrained column adds no noise."""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nets import Net, load_net

NC, OPENERS = 22, ("25", "26")
HELD = ("Grave", "Setsuki", "Rook", "Valerie")


def make(arm, seed, nf, na, held, dev, hidden=1024, table=None):
    """A new net; plain and all are the same weights, attr has them too (its head's own weights are drawn afterwards, and its output starts at zero)."""
    torch.manual_seed(seed); net = Net(nf, na, hidden=hidden, layers=3, ln=True)
    if arm == "attr":
        from act_head import ActHead
        net.act = ActHead(hidden, table=table)
    with torch.no_grad():
        net.body[0].weight[:, [c + s * NC for c in held for s in (0, 1)]] = 0
    return net.to(dev)


def sides(x):
    """(my character, the opponent's) of each row."""
    return x[:, :NC].argmax(1), x[:, NC:2 * NC].argmax(1)


def kl(p, logits, m):
    """KL(teacher || student) per row over the legal moves; p: the teacher's odds."""
    lq = F.log_softmax(logits.float().masked_fill(~m, -1e9), 1)
    return (p * (torch.log(p.clamp_min(1e-9)) - lq)).masked_fill(~m, 0).sum(1)


def step(net, opt, x, m, p):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
        logits, _ = net(x, m)
    loss = kl(p, logits, m).mean(); opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return float(loss.detach())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--teacher", required=True); ap.add_argument("--out", required=True); ap.add_argument("--blocks", type=int, default=150, help="of --games self-play games")
    ap.add_argument("--games", type=int, default=2048); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2]); ap.add_argument("--held", nargs="+", default=list(HELD)); ap.add_argument("--play", type=int, default=1024, help="games a seat, character and opponent"); a = ap.parse_args()
    import json
    from hub import Hub, densify
    from hub_eval import HubEval
    from interp_probes import split
    from yomi.db import put_blob
    v = json.load(open("data/full/vocab.json", encoding="utf-8")); names = v["characters"]; held = [names.index(c) for c in a.held]; dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True)
    ph = v["phases"]; ph = sorted(ph) if isinstance(ph, dict) else list(ph)
    os.environ.setdefault("YOMI_HUB_LISTEN", "off"); hub = Hub(); isheld = torch.zeros(NC, dtype=torch.bool, device=dev); isheld[held] = True
    teacher = load_net(a.teacher, hub.F, hub.A, dev); arms = [(arm, s) for s in a.seeds for arm in ("plain", "attr", "all")]
    nets = {k: make(*k, hub.F, hub.A, held, dev) for k in arms}; opts = {k: torch.optim.Adam(n.parameters(), a.lr) for k, n in nets.items()}; t0 = time.time()

    def rows(seed):
        specs, _ = split([("net", "net", a.games, seed, 1.0)], 16)
        _, r = hub.play(teacher, specs, [-1] * len(specs), [None] * len(specs), k=64, record=True, dense=False, seed=seed)
        return r

    def batch(r, i):
        x = densify(r["fs"], i, r["nf"]); m = r["m"][i]
        with torch.no_grad():
            return x, m, F.softmax(teacher(x, m)[0].float(), 1).masked_fill(~m, 0)
    try:
        for b in range(a.blocks):
            for o in opts.values():
                for g in o.param_groups:
                    g["lr"] = a.lr * 0.5 * (1 + np.cos(np.pi * b / a.blocks))
            r = rows(90_000_000 + b * 10_000); n = len(r["a"]); L = {k: [] for k in arms}; gen = torch.Generator(device=dev).manual_seed(b)
            choice = r["m"].sum(1) > 1
            for _ in range(a.passes):
                for i in torch.randperm(n, generator=gen, device=dev).split(a.batch):
                    i = i[choice[i]]; x, m, p = batch(r, i); me, opp = sides(x); ok = ~(isheld[me] | isheld[opp]); few = torch.nonzero(ok).flatten(); every = torch.arange(len(i), device=dev)[:len(few)]   # as many rows for every arm
                    for k in arms:
                        j = every if k[0] == "all" else few
                        L[k].append(step(nets[k], opts[k], x[j], m[j], p[j]))
            if b % 10 == 0 or b + 1 == a.blocks:
                print(f"block {b + 1}: {n} rows; " + " ".join(f"{k[0]}-{k[1]} {np.mean(q):.4f}" for k, q in L.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
        for n_ in nets.values():
            n_.eval()
        S = {}   # (arm, seed, group, kind) -> [sum of KL, same favorite, rows]
        off = None
        for b in range(8):
            r = rows(99_000_000 + b * 10_000); choice = torch.nonzero(r["m"].sum(1) > 1).flatten()
            for i in choice.split(8192):
                x, m, p = batch(r, i); me, opp = sides(x); top = p.argmax(1)
                if off is None:
                    from ledger_log import NR, OFF_ZONES
                    off = OFF_ZONES + 15 * NR
                op = x[:, [off + ph.index(q) for q in OPENERS]].sum(1) > 0
                groups = {"held-out": isheld[me] & ~isheld[opp], "trained": ~isheld[me] & ~isheld[opp], "against held-out": ~isheld[me] & isheld[opp]}
                for k in arms:
                    with torch.no_grad():
                        lg = nets[k](x, m)[0]
                    d, same = kl(p, lg, m), lg.argmax(1) == top
                    for gn, g in groups.items():
                        for kn, w in (("all choices", g), ("combat card", g & op)):
                            z = S.setdefault((*k, gn, kn), np.zeros(3)); z += [float(d[w].sum()), float(same[w].sum()), float(w.sum())]
    finally:
        hub.close()
    print("\nKL to the teacher (lower is closer) and share with the same favorite, by whose character it is")
    for gn in ("held-out", "trained", "against held-out"):
        for kn in ("all choices", "combat card"):
            print(f"  {gn:17} {kn:12} " + "   ".join(f"{k[0]}-{k[1]} {S[(*k, gn, kn)][0] / S[(*k, gn, kn)][2]:.4f} {S[(*k, gn, kn)][1] / S[(*k, gn, kn)][2]:.3f}" for k in arms) + f"   ({int(S[(*arms[0], gn, kn)][2])} rows)")
    for k in arms:
        torch.save({n_: t.cpu() for n_, t in nets[k].state_dict().items()}, f"{a.out}/{k[0]}-s{k[1]}.pt")
    W = {}; del nets, opts; torch.cuda.empty_cache(); ev = HubEval()
    try:
        others = [c for c in range(NC) if c not in held][::4][:4]; ms = [(o, c, s) for o in ((a.teacher, 0), "builtin") for c in held + others for s in (0, 1)]
        for k in arms:
            res = ev.play((f"{a.out}/{k[0]}-s{k[1]}.pt", 0), [(o, s, a.play, 97_000_000 + 10_000 * c, f"--c{s} {c}") for o, c, s in ms])
            for (o, c, s), q in zip(ms, res):
                z = W.setdefault((*k, "Hard AI" if o == "builtin" else "teacher", "held-out" if c in held else "trained"), []); z += [1.0 if g["winner"] == s else 0.5 if g["winner"] < 0 else 0.0 for g in q]
    finally:
        ev.close()
    print("\nwin rate playing held-out characters (" + ", ".join(a.held) + ") and trained ones (" + ", ".join(names[c] for c in others) + ")")
    for o in ("teacher", "Hard AI"):
        for g in ("held-out", "trained"):
            print(f"  against {o:8} {g:9} " + "   ".join(f"{k[0]}-{k[1]} {np.mean(W[(*k, o, g)]):.3f}" for k in arms) + f"   (se {0.5 / np.sqrt(len(W[(*arms[0], o, g)])):.3f})")
    put_blob(f"data/full/exp/{os.path.basename(a.out)}.json", dict(teacher=a.teacher, held=a.held, blocks=a.blocks, games=a.games, copy={"|".join(map(str, k)): z.tolist() for k, z in S.items()}, play={"|".join(map(str, k)): [float(np.sum(z)), len(z)] for k, z in W.items()}))


if __name__ == "__main__":
    main()
