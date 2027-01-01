"""Can a net learn from solved combats, and does that carry over to combats it never saw? (investigation endgame-benchmark; Cale, 2026-12-26)

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE= python python/opener_train.py --net data/full/cut6/U-r16.pt --tables train.jsonl --check unseen.jsonl \
      --test t14.jsonl,t14-x.jsonl --test d56.jsonl,d56-x.jsonl --out data/full/exp/opener-train

Copies of one net are trained on the first N positions of the tables (Yomi.ReplayReview --combat --train), for a few N and two losses:
  reply   what the best reply wins against the net's odds, straight from the table
  copy    the distance (KL) to the solved mix
and stay near the starting net in its own games at every choice that is not an opening card. Every measured gap is combat_gap.py's number: what the best reply wins above even, picked on half of the
opponent's hands and scored on the other half, in points of win chance. The gap on the positions trained on against the gap on unseen ones shows overfitting; on the test tables another net played
and priced the positions. Then games against the starting net and Hard AI."""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OPENERS = ("25", "26")


def read(line, xline=None, judge=""):
    """One position as arrays: worth [i, j, a, b] over each seat's list of card actions (0 where not legal), legal [seat][hand, card], actions [seat][card], inputs [seat][hand] = (numbers, values).
    Tables with two prices of the end states (--weigh with a second net): their mean, or the one the judge ("1" or "2") names."""
    d = json.loads(line); e = json.loads(xline) if xline else d
    assert d["moves"] == e["moves"] and d["game"] == e["game"], "other hands"
    acts = [sorted({a for h in s for a in h}) for s in e["acts"]]; at = [{a: k for k, a in enumerate(q)} for q in acts]; nh = len(d["moves"][0])
    prices = [d["value"], d["value2"]] if d.get("value2") else [d["value"]]; prices = [prices[int(judge) - 1]] if judge else prices
    u = np.zeros((nh, nh, len(acts[0]), len(acts[1])), np.float32); ix = [[[at[s][a] for a in h] for h in e["acts"][s]] for s in (0, 1)]
    for i in range(nh):
        for j in range(nh):
            u[i, j][np.ix_(ix[0][i], ix[1][j])] = np.mean([[[0 if v is None else v for v in r] for r in p[i][j]] for p in prices], 0)
    legal = [np.zeros((nh, len(acts[s])), bool) for s in (0, 1)]
    for s in (0, 1):
        for h in range(nh):
            legal[s][h, ix[s][h]] = True
    return dict(u=u, legal=legal, acts=acts, x=e["x"], characters=d["characters"], odds={n: [[dict(zip(e["acts"][s][h], e["odds"][s][k][h])) for h in range(nh)] for s in (0, 1)] for k, n in enumerate(e["nets"])})


def solved(p):
    """The solved mix of both seats [hand, card]."""
    from combat_gap import solve
    return [q.astype(np.float32) for q in solve(p["u"].astype(np.float64), p["legal"], 300)]


class Tables:
    """Positions on the GPU, cards padded to one width; inputs stay sparse."""
    def __init__(self, pos, nf, na, dev, mixes=None):
        n = len(pos); nh = pos[0]["u"].shape[0]; w = max(len(a) for p in pos for a in p["acts"]); self.n, self.nh, self.w, self.nf, self.na, self.dev = n, nh, w, nf, na, dev
        u = np.zeros((n, nh, nh, w, w), np.float32); lg = np.zeros((n, 2, nh, w), bool); ac = np.zeros((n, 2, w), np.int64); mix = np.zeros((n, 2, nh, w), np.float32)
        for k, p in enumerate(pos):
            u[k, :, :, :p["u"].shape[2], :p["u"].shape[3]] = p["u"]
            for s in (0, 1):
                lg[k, s, :, :len(p["acts"][s])] = p["legal"][s]; ac[k, s, :len(p["acts"][s])] = p["acts"][s]
                if mixes: mix[k, s, :, :len(p["acts"][s])] = mixes[k][s]
        self.u, self.legal, self.acts, self.mix = (torch.from_numpy(z).to(dev) for z in (u, lg, ac, mix))
        rows = [r for p in pos for s in (0, 1) for r in p["x"][s]]; cnt = np.array([len(r[0]) for r in rows])
        assert max(max(r[0]) for r in rows) < nf, "an input the net does not have"
        self.ptr = torch.from_numpy(np.concatenate([[0], np.cumsum(cnt)])).to(dev); self.col = torch.from_numpy(np.concatenate([r[0] for r in rows]).astype(np.int64)).to(dev); self.val = torch.from_numpy(np.concatenate([r[1] for r in rows]).astype(np.float32)).to(dev)

    def logits(self, net, ks):
        """Log odds [position, seat, hand, card] of the net's opening cards."""
        from hub import densify
        i = (ks[:, None] * 2 * self.nh + torch.arange(2 * self.nh, device=self.dev)).flatten(); x = densify((self.ptr, self.col, self.val), i, self.nf)
        ac = self.acts[ks][:, :, None].expand(-1, -1, self.nh, -1).reshape(len(i), self.w); lg = self.legal[ks].reshape(len(i), self.w)
        m = torch.zeros(len(i), self.na, device=self.dev).scatter_add_(1, ac, lg.float()) > 0
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            z, _ = net(x, m)
        return F.log_softmax(z.float().gather(1, ac).masked_fill(~lg, -1e9), 1).view(len(ks), 2, self.nh, self.w)

    def worth(self, ks, p, side, hands):
        """What every card of the replier's hands is worth [position, replier's hand, card] when the seat `side` plays the odds p over the given hands of its own."""
        u = self.u[ks]
        return -torch.einsum("nijab,nia->njb", u[:, hands], p[:, hands]) / len(hands) if side == 0 else torch.einsum("nijab,njb->nia", u[:, :, hands], p[:, hands]) / len(hands)

    def reply(self, ks, lp):
        """What the best reply wins against both seats' odds, mean over the two seats [position]; the training loss, chosen and scored on the same hands."""
        p = lp.exp(); every = torch.arange(self.nh, device=self.dev); lg = self.legal[ks]
        return sum(self.worth(ks, p[:, s], s, every).masked_fill(~lg[:, 1 - s], -9).amax(2).mean(1) for s in (0, 1)) / 2

    @torch.no_grad()
    def gap(self, odds, step=64):
        """combat_gap.py's number for each position, in points of win chance: odds(ks) gives log odds."""
        out = []; a, b = (torch.arange(q, self.nh, 2, device=self.dev) for q in (0, 1))
        for ks in torch.arange(self.n, device=self.dev).split(step):
            p = odds(ks).exp(); lg = self.legal[ks]; g = 0
            for s in (0, 1):
                va, vb = (self.worth(ks, p[:, s], s, h) for h in (a, b))
                for x, y in ((va, vb), (vb, va)):
                    g = g + y.gather(2, x.masked_fill(~lg[:, 1 - s], -9).argmax(2, keepdim=True)).mean((1, 2))
            out.append(g / 4 / 2 * 100)   # two seats, two halves; -1 to 1 is twice a win chance
        return torch.cat(out).cpu().numpy()


def load(path, workers, limit=None):
    """The positions of a file: "tables.jsonl", "tables.jsonl,inputs.jsonl" or "tables.jsonl@2" (only the second net's prices)."""
    path, _, judge = path.partition("@"); a, _, b = path.partition(","); A = open(a, encoding="utf-8").readlines(); X = {json.loads(q)["game"]: q for q in open(b, encoding="utf-8")} if b else None
    A = A[:limit]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(read, A, [X[json.loads(q)["game"]] for q in A] if X else [None] * len(A), [judge] * len(A), chunksize=16))


def se(v):
    return float(np.std(v, ddof=1) / len(v) ** .5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--check", required=True); ap.add_argument("--test", action="append", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 4000]); ap.add_argument("--losses", nargs="+", default=["reply", "copy"]); ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--batch", type=int, default=48, help="positions a step"); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--anchor", type=float, default=1.0)
    ap.add_argument("--blocks", type=int, default=4, help="of 2,048 of the net's own games, for staying near it"); ap.add_argument("--play", type=int, default=4096, help="games a seat and opponent"); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    from engine import hold_for_pause
    from hub import Hub, densify
    from hub_eval import HubEval
    from interp_probes import split
    from ledger_log import NR, OFF_ZONES
    from nets import load_net
    from yomi.db import put_blob
    dev = torch.device("cuda"); os.makedirs(a.out, exist_ok=True); t0 = time.time(); say = lambda *q: print(f"[{time.time() - t0:.0f}s]", *q, flush=True)
    v = json.load(open("data/full/vocab.json", encoding="utf-8")); ph = v["phases"]; ph = sorted(ph) if isinstance(ph, dict) else list(ph)
    os.environ.setdefault("YOMI_HUB_LISTEN", "off"); hub = Hub()
    try:
        start = load_net(a.net, hub.F, hub.A, dev); rows = []; nf, na = hub.F, hub.A; off = OFF_ZONES + 15 * NR
        for b in range(a.blocks):
            hold_for_pause()
            specs, _ = split([("net", "net", 2048, 95_000_000 + 10_000 * b, 1.0)], 16)
            rows.append(hub.play(start, specs, [-1] * len(specs), [None] * len(specs), k=64, record=True, dense=False, seed=b)[1])
    finally:
        hub.close()
    own = []
    for r in rows:   # the choices of its own games that are no opening card and leave something to choose
        for i in torch.nonzero(r["m"].sum(1) > 1).flatten().split(16384):
            own.append((r, i[densify(r["fs"], i, r["nf"])[:, [off + ph.index(q) for q in OPENERS]].sum(1) == 0]))
    say(f"{sum(len(i) for _, i in own)} choices of its own games that are no opening card")
    pos = load(a.tables, a.workers, max(a.sizes)); check = load(a.check, a.workers); a.sizes = [min(s, len(pos)) for s in a.sizes]
    with ProcessPoolExecutor(a.workers) as ex:
        mixes = list(ex.map(solved, pos, chunksize=16))
    T = Tables(pos, nf, na, dev, mixes); C = Tables(check, nf, na, dev); tests = {os.path.basename(q.split(",")[0]).replace(".jsonl", ""): Tables(load(q, a.workers), nf, na, dev) for q in a.test}; say(f"{T.n} positions to learn from, {C.n} unseen, tests " + ", ".join(f"{k} {t.n}" for k, t in tests.items()))
    del pos, mixes
    sets = {"unseen": C, **tests}; base = {k: t.gap(lambda ks, t=t: t.logits(start, ks)) for k, t in sets.items()}; seen0 = T.gap(lambda ks: T.logits(start, ks))
    say("starting net: learned-from " + f"{seen0.mean():.2f} ({se(seen0):.2f}), " + ", ".join(f"{k} {g.mean():.2f} ({se(g):.2f})" for k, g in base.items())); marks = sorted({s for s in (50, 100, 200, 400, 800, a.steps) if s <= a.steps}); out = {}; keep = {}
    for loss in a.losses:
        for size in a.sizes:
            for seed in a.seeds:
                net = load_net(a.net, nf, na, dev); opt = torch.optim.Adam(net.parameters(), a.lr); gen = torch.Generator(device=dev).manual_seed(seed); best = None; hist = []
                pick = torch.randperm(T.n, generator=torch.Generator(device=dev).manual_seed(100 + seed), device=dev)[:size]
                for k in range(1, a.steps + 1):
                    if k % 25 == 1: hold_for_pause()
                    ks = pick[torch.randint(size, (a.batch,), generator=gen, device=dev)]; lp = T.logits(net, ks)
                    if loss == "reply": l = T.reply(ks, lp).mean()
                    else: l = (T.mix[ks] * (T.mix[ks].clamp_min(1e-9).log() - lp.clamp_min(-30))).sum(3).mean()
                    r, i = own[int(torch.randint(len(own), (1,), generator=gen, device=dev))]; i = i[torch.randint(len(i), (2048,), generator=gen, device=dev)]; x = densify(r["fs"], i, nf); m = r["m"][i]
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): q = start(x, m)[0]
                    with torch.autocast("cuda", dtype=torch.bfloat16): z = net(x, m)[0]
                    q = F.log_softmax(q.float().masked_fill(~m, -1e9), 1); z = F.log_softmax(z.float().masked_fill(~m, -1e9), 1); near = (q.exp() * (q - z)).masked_fill(~m, 0).sum(1).mean()
                    opt.zero_grad(set_to_none=True); (l + a.anchor * near).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                    if k in marks:
                        net.eval(); g = {n: t.gap(lambda ks, t=t: t.logits(net, ks)) for n, t in sets.items()}; mine = T.gap(lambda ks: T.logits(net, ks)); sel = np.zeros(T.n, bool); sel[pick.cpu().numpy()] = True
                        h = dict(step=k, seen=float((mine - seen0)[sel].mean()), near=float(near.detach()), **{n: [float((q_ - base[n]).mean()), se(q_ - base[n])] for n, q_ in g.items()}); hist.append(h); net.train()
                        if best is None or h["unseen"][0] < best["unseen"][0]:
                            best = h; keep[(loss, size, seed)] = {n: w.detach().cpu().clone() for n, w in net.state_dict().items()}
                name = f"{loss}-{size}-s{seed}"; out[name] = dict(best=best, hist=hist); torch.save(keep.pop((loss, size, seed)), f"{a.out}/{name}.pt")
                say(f"{name:14} change of the gap, by step: " + "  ".join(f"{h['step']}: seen {h['seen']:+.2f} unseen {h['unseen'][0]:+.2f}" for h in hist)); say(f"{'':14} best step {best['step']}: seen {best['seen']:+.2f}, " + ", ".join(f"{n} {best[n][0]:+.2f} ({best[n][1]:.2f})" for n in sets) + f"; moved off its own play elsewhere (KL) {best['near']:.4f}")
    del T, C, tests, sets, rows, own, start; torch.cuda.empty_cache(); W = {}
    if a.play:
        ev = HubEval()
        try:
            for name in [n for n in out if n.split("-")[1] in (str(a.sizes[-1]), str(a.sizes[0]))]:
                ms = [(o, s, a.play, 96_000_000) for o in ((a.net, 0), "builtin") for s in (0, 1)]; res = ev.play((f"{a.out}/{name}.pt", 0), ms)
                for (o, s, *_), q in zip(ms, res):
                    W.setdefault((name, "Hard AI" if o == "builtin" else "the starting net"), []).extend(1.0 if g["winner"] == s else 0.5 if g["winner"] < 0 else 0.0 for g in q)
        finally:
            ev.close()
        for (n, o), w in W.items(): print(f"  {n:14} against {o:16} {np.mean(w):.3f} (se {0.5 / len(w) ** .5:.3f})")
    put_blob(f"opener-train/{os.path.basename(a.out)}", dict(net=a.net, base={k: float(g.mean()) for k, g in base.items()}, seen=float(seen0.mean()), runs=out, play={f"{n}|{o}": [float(np.mean(w)), len(w)] for (n, o), w in W.items()}))


if __name__ == "__main__":
    main()
