"""Interpretability, experiment 3 (plan: https://claude.ai/artifact/39RyD8Xf2QLdEXUCwXtNVe): a sparse autoencoder on
the policy's last hidden layer, with automatic feature labels.

  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 python python/interp_sae.py --net data/full/fresh/r16-reader-main/best.pt \
      --tag r16 --rows 1000000 --dict 8192 --l1 0.01,0.03 --out data/full/exp/interp

Activations come from games vs Hard AI (both seats) and self-play, in chunks (interp_probes.collect). Per L1 setting:
SAE = ReLU(W_e (h - b_d) + b_e) -> W_d f + b_d with unit-norm decoder columns, loss MSE + l1 * sum f (activations
scaled to unit mean norm). Reported on held-out rows: active features per row (L0), variance explained, dead features,
and the policy's KL when the layer is replaced by its reconstruction. Features are labelled by where their activation
mass falls (my / opponent's character and gem, move type, opponent's face-down card type, life lead) and by the moves
their decoder direction pushes through the policy head.
Writes <out>/sae-<tag>-l1<..>.pt (weights + scale) and sae-<tag>.txt.
"""
import argparse, os, sys, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plasticity import Dormancy
from interp_probes import collect, labels, action_name, NC, NG


class SAE(torch.nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.We = torch.nn.Parameter(torch.randn(d, m) * (1 / d ** 0.5)); self.be = torch.nn.Parameter(torch.zeros(m))
        self.Wd = torch.nn.Parameter(self.We.detach().t().clone()); self.bd = torch.nn.Parameter(torch.zeros(d))
        self.norm_()

    @torch.no_grad()
    def norm_(self):
        self.Wd.div_(self.Wd.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def encode(self, x):
        return torch.relu((x - self.bd) @ self.We + self.be)

    def forward(self, x):
        f = self.encode(x)
        return f @ self.Wd + self.bd, f


def gather(a, dev):
    """Last-layer activations (fp16, CPU) and per-row metadata, from chunks of games until a.rows rows."""
    H, meta, Ms, net, done, chunk = [], {k: [] for k in ("mychar", "oppchar", "mygem", "oppgem", "move", "fd", "lead")}, [], None, 0, 0
    t0 = time.time()
    while done < a.rows:
        c = SimpleNamespace(games=a.games, self_games=a.games, rows=a.rows - done, workers=a.workers, seed=a.seed + chunk * 1_000_000)
        net, orc, X, M, act, n_all = collect(a.net, c, dev)
        d = Dormancy(net)
        with torch.no_grad():
            h = torch.cat([d.activations(X[j:j + 8192, :orc])[-1] for j in range(0, len(X), 8192)])
        d.hook.remove()
        L = labels(X, orc, act, NC)
        t = X.cpu()
        meta["mychar"].append(t[:, :NC].argmax(1)); meta["oppchar"].append(t[:, NC:2 * NC].argmax(1))
        meta["mygem"].append(t[:, 2 * NC:2 * NC + NG].argmax(1)); meta["oppgem"].append(t[:, 2 * NC + NG:2 * NC + 2 * NG].argmax(1))
        meta["move"].append(L["own move type"][1])
        fd = L["opp face-down type"]; meta["fd"].append(torch.where(fd[2], fd[1], torch.full_like(fd[1], -1)))
        meta["lead"].append(torch.bucketize(L["life lead"][1], torch.tensor([-40., -15., 15., 40.])))
        if not Ms:   # policy masks for the KL check: the first chunk's rows only
            Ms.append(M.cpu())
        H.append(h.half().cpu()); done += len(h); chunk += 1
        print(f"chunk {chunk}: {done:,} rows  [{time.time() - t0:.0f}s]", flush=True)
        del X
    return net, torch.cat(H)[:a.rows], {k: torch.cat(v)[:a.rows] for k, v in meta.items()}, Ms[0]


def train(H, d_dict, l1, a, dev):
    n = len(H); te = torch.arange(n - a.test, n); scale = H[:50_000].float().norm(dim=1).mean().item()
    sae = SAE(H.shape[1], d_dict).to(dev); opt = torch.optim.Adam(sae.parameters(), lr=a.lr)
    g = torch.Generator().manual_seed(1); t0 = time.time()
    for step in range(a.steps):
        i = torch.randint(0, n - a.test, (a.batch,), generator=g)
        x = H[i].to(dev).float() / scale
        xh, f = sae(x)
        loss = (xh - x).square().sum(1).mean() + l1 * f.sum(1).mean() * (min(1.0, step / (0.05 * a.steps)))   # L1 warm-up
        opt.zero_grad(); loss.backward(); opt.step(); sae.norm_()
        if step % 2000 == 0:
            print(f"  l1 {l1}: step {step}, loss {loss.item():.4f}, L0 {(f > 0).float().sum(1).mean().item():.1f}  [{time.time() - t0:.0f}s]", flush=True)
    return sae, scale, te


def report(tag, net, sae, scale, H, meta, M, te, l1, dev, out):
    """Streams the features over all rows (the full [rows, dict] matrix would not fit in memory)."""
    lines = []
    names = {"mychar": "my char", "oppchar": "opp char", "mygem": "my gem", "oppgem": "opp gem", "move": "my move",
             "fd": "opp face-down", "lead": "life lead"}
    nval = {k: int(v.max()) + 1 for k, v in meta.items()}
    S = {k: torch.zeros(nval[k], sae.We.shape[1], device=dev) for k in meta}     # feature mass per key value
    cnt = {k: torch.bincount(v[v >= 0], minlength=nval[k]).float() for k, v in meta.items()}
    tot = torch.zeros(sae.We.shape[1], device=dev); fire = torch.zeros_like(tot); alive = torch.zeros_like(tot, dtype=torch.bool)
    err = var = l0 = 0.0; t0 = int(te[0]); n = len(H)
    with torch.no_grad():
        xm = H[t0:].to(dev).float().mean(0) / scale
        for j in range(0, n, 16384):
            x = H[j:j + 16384].to(dev).float() / scale
            xh, f = sae(x)
            tot += f.sum(0); fire += (f > 0).float().sum(0)
            for k, v in meta.items():
                vv = v[j:j + 16384].to(dev); ok = vv >= 0
                S[k].index_add_(0, vv[ok], f[ok])
            if j + len(x) > t0:
                s = max(0, t0 - j); x, xh, f = x[s:], xh[s:], f[s:]
                err += (xh - x).square().sum().item(); var += (x - xm).square().sum().item(); l0 += (f > 0).float().sum().item()
                alive |= (f > 0).any(0)
        fv = 1 - err / max(var, 1e-9); nte = n - t0
        # policy KL with the reconstruction in place of the layer (first chunk's rows, which have masks)
        k = min(len(M), 20_000); x = H[:k].to(dev).float(); m = M[:k].to(dev)
        xh = sae(x / scale)[0] * scale
        lp = torch.log_softmax(net.pi(x).masked_fill(~m, -1e9), -1); lq = torch.log_softmax(net.pi(xh).masked_fill(~m, -1e9), -1)
        kl = float((lp.exp() * (lp - lq)).masked_fill(~m, 0).sum(1).mean())
        agree = float((lp.argmax(1) == lq.argmax(1)).float().mean())
    lines.append(f"{tag} l1 {l1}: dict {len(tot)}, L0 {l0 / nte:.1f} per row, variance explained {fv:.3f}, alive {int(alive.sum())} "
                 f"({float(alive.float().mean()):.0%}), policy KL with reconstruction {kl:.4f} (same top move {agree:.1%})")
    # labels: share of a feature's activation mass in one value of a key, against that value's base rate
    best = {}
    tc = tot.clamp_min(1e-9)
    for key in meta:
        base = (cnt[key] / cnt[key].sum()).to(dev)
        for val in range(nval[key]):
            if base[val] > 0.5 or cnt[key][val] < 200:
                continue
            share = S[key][val] / tc; lift = share / base[val]
            for fi in torch.nonzero((share >= 0.6) & (lift >= 3) & alive).flatten().tolist():
                if fi not in best or lift[fi] > best[fi][2]:
                    best[fi] = (names[key], val, float(lift[fi]), float(share[fi]))
    kinds = {}
    for fi, (kname, *_r) in best.items():
        kinds[kname] = kinds.get(kname, 0) + 1
    lines.append(f"  labelled (>=60% of mass in one value at >=3x its base rate): {len(best)} of {int(alive.sum())} alive; by key: "
                 + ", ".join(f"{kk} {v}" for kk, v in sorted(kinds.items(), key=lambda x: -x[1])))
    # strongest features, and the moves their decoder direction pushes through the policy head
    push = (sae.Wd.detach() * scale) @ net.pi.weight.detach().float().t()   # [dict, A]
    common = M.float().mean(0).to(dev) >= 0.01          # only moves legal in >= 1% of positions (rare moves have big weights)
    push = push.masked_fill(~common[None], 0)
    order = torch.argsort(tot, descending=True)[:40]
    lines.append("  top 40 features by activation mass: id, firing rate, label, moves pushed up | down")
    for fi in order.tolist():
        lab = best.get(fi); lab = f"{lab[0]}={lab[1]} x{lab[2]:.1f}" if lab else "-"
        p = push[fi]
        up = ", ".join(action_name(i) for i in torch.topk(p.masked_fill(~common, -1e9), 3).indices.tolist())
        dn = ", ".join(action_name(i) for i in torch.topk((-p).masked_fill(~common, -1e9), 3).indices.tolist())
        lines.append(f"   f{fi:<5} {float(fire[fi] / n):>6.1%}  {lab:<26} {up} | {dn}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--games", type=int, default=512, help="games per seat vs Hard AI and self-play, per chunk")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7_400_000)
    ap.add_argument("--dict", type=int, default=8192)
    ap.add_argument("--l1", default="0.01,0.03", help="L1 settings (comma separated)")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test", type=int, default=50_000)
    ap.add_argument("--out", default="data/full/exp/interp")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("YOMI_HUB_LISTEN", "off")
    os.makedirs(a.out, exist_ok=True)
    net, H, meta, M = gather(a, dev)
    txt = f"{a.tag}: {a.net}, {len(H):,} last-layer activations ({H.shape[1]} units)\n"
    for l1 in [float(x) for x in a.l1.split(",")]:
        sae, scale, te = train(H, a.dict, l1, a, dev)
        torch.save({"sd": sae.state_dict(), "scale": scale, "l1": l1, "net": a.net}, os.path.join(a.out, f"sae-{a.tag}-l1{l1:g}.pt"))
        txt += report(a.tag, net, sae, scale, H, meta, M, te, l1, dev, a.out)
        open(os.path.join(a.out, f"sae-{a.tag}.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
