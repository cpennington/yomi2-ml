"""Stage 4a: warm-start a policy/value network on the mini-game's exact CFR+ solution, then grade it.

Reads a dataset written by `Yomi.Mini export` (features, legal-action mask, CFR policy, info-set values),
trains a small MLP with a masked policy head and a value head, writes the network's policy for every
info set as a policy file, and scores it with `Yomi.Mini eval` (exact best response).

usage:
  python python/mini_supervised.py --data data/mini/v1-grave-h4/dataset --game "--deck0 A,C,E,T,L,H,G --hand 4" \
      [--epochs 30] [--hidden 256] [--holdout 0.1] [--device cuda]
"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINI = os.path.join(ROOT, "src", "Yomi.Mini", "bin", "Release", "net8.0", "Yomi.Mini.exe")


class Net(nn.Module):
    """adapters=nc: character adapters (python/char_adapter.py) keyed by the first 2*nc input columns (my character,
    opponent's character one-hots, as python/mini_combine.py writes them); B starts at zero."""
    def __init__(self, nin, nact, hidden, adapters=0, ln=False):
        super().__init__()
        if ln:   # LayerNorm before each ReLU (mini_selfplay --layernorm: does normalization stop units dying?)
            self.body = nn.Sequential(nn.Linear(nin, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                      nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU())
        else:
            self.body = nn.Sequential(nn.Linear(nin, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, nact)
        self.v = nn.Linear(hidden, 1)
        if adapters:
            from char_adapter import CharAdapters
            self.ad = CharAdapters(hidden, 3, nc=adapters, ng=0)

    def forward(self, x, mask):
        x = x.float()   # features may be stored as float16 (large variants, mini_variant.py --fp16)
        if hasattr(self, "ad"):
            from char_adapter import forward_body
            h = forward_body(self, x)
        else:
            h = self.body(x)
        logits = self.pi(h).masked_fill(mask == 0, -1e9)
        return logits, torch.tanh(self.v(h)).squeeze(-1)


class SepNet(nn.Module):
    """A separate 3-layer net per (my character, opponent's character) pair, chosen by the first 2*nc input columns:
    the no-sharing baseline for the combined multi-matchup game. All K nets run at once: rows are grouped by net and
    padded into one batched matmul per layer."""
    def __init__(self, nin, nact, hidden, nc):
        super().__init__()
        self.nc = nc; K = nc * nc
        def lin(i, o):
            w = torch.empty(K, i, o); b = torch.empty(K, o)
            for k in range(K):   # nn.Linear's default init, per net
                l_ = nn.Linear(i, o); w[k] = l_.weight.t(); b[k] = l_.bias
            return nn.Parameter(w), nn.Parameter(b)
        self.W = nn.ParameterList(); self.B = nn.ParameterList()
        for i, o in ((nin, hidden), (hidden, hidden), (hidden, hidden), (hidden, nact + 1)):
            w, b = lin(i, o); self.W.append(w); self.B.append(b)

    def forward(self, x, mask):
        k = x[:, :self.nc].argmax(1) * self.nc + x[:, self.nc:2 * self.nc].argmax(1)
        K = self.nc * self.nc
        order = torch.argsort(k)
        ks = k[order]
        cnt = torch.bincount(ks, minlength=K)
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(ks), device=x.device) - start[ks]
        L = int(cnt.max())
        h = x.new_zeros(K, L, x.shape[1]); h[ks, pos] = x[order]
        for li, (W, B) in enumerate(zip(self.W, self.B)):
            h = torch.baddbmm(B[:, None, :].to(h.dtype), h, W.to(h.dtype))
            if li < 3:
                h = torch.relu(h)
        out = h[ks, pos]
        res = torch.empty_like(out); res[order] = out
        logits = res[:, :-1].masked_fill(mask == 0, -1e9)
        return logits, torch.tanh(res[:, -1])


def load(d):
    g = lambda n: np.load(os.path.join(d, n))
    keys = open(os.path.join(d, "keys.txt"), encoding="utf-8").read().splitlines()
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    return g("features.npy"), g("mask.npy"), g("policy.npy"), g("value.npy"), g("reach.npy"), keys, meta


def write_policy(path, keys, mask, probs, actions):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# key\tactions\tprobs\n")
        for k, m, p in zip(keys, mask, probs):
            idx = np.nonzero(m)[0]
            pp = p[idx]
            pp = pp / pp.sum() if pp.sum() > 0 else np.full(len(idx), 1 / len(idx))
            f.write(f"{k}\t{','.join(actions[i] for i in idx)}\t{','.join(f'{x:.6g}' for x in pp)}\n")


def grade(policy_path, game, ref=None):
    cmd = [MINI, "eval", *game.split(), "--policy", policy_path] + (["--ref", ref] if ref else [])
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = re.search(r"exploitability ([0-9.Ee+-]+)", out)
    return float(m.group(1)), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--game", required=True, help="game options passed to Yomi.Mini eval, e.g. \"--deck0 A,C,E,T,L,H,G --hand 4\"")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reach-weight", type=float, default=0.0,
                    help="mix of reach-weighted loss: 0 = every info set counts equally, 1 = weight by chance-and-opponent reach")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    X, M, P, V, R, keys, meta = load(a.data)
    N = len(X)
    perm = np.random.permutation(N)
    nho = int(N * a.holdout)
    ho, tr = perm[:nho], perm[nho:]
    dev = torch.device(a.device)
    t = lambda z: torch.tensor(z, device=dev)
    Xt, Mt, Pt, Vt = t(X), t(M), t(P), t(V)
    # Sample weights: info sets the opponent and chance reach often matter more for exploitability.
    w = (1 - a.reach_weight) + a.reach_weight * (R / R.mean())
    Wt = t(w.astype(np.float32))
    net = Net(X.shape[1], M.shape[1], a.hidden).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    print(f"{meta['game']}\n{N:,} info sets, {X.shape[1]} features, train {len(tr):,} / holdout {nho:,}, device {dev}, "
          f"{sum(p.numel() for p in net.parameters()):,} parameters")

    def evaluate(idx):
        with torch.no_grad():
            i = torch.tensor(idx, device=dev)
            logits, v = net(Xt[i], Mt[i])
            logp = F.log_softmax(logits, -1)
            ce = -(Pt[i] * logp.clamp(min=-30)).sum(-1)
            ent = -(Pt[i] * Pt[i].clamp(min=1e-12).log()).sum(-1)
            tv = 0.5 * (Pt[i] - logp.exp()).abs().sum(-1)
            return (ce - ent).mean().item(), tv.mean().item(), (v - Vt[i]).pow(2).mean().sqrt().item()

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        sh = torch.tensor(np.random.permutation(tr), device=dev)
        for b in range(0, len(sh), a.batch):
            i = sh[b:b + a.batch]
            logits, v = net(Xt[i], Mt[i])
            ce = -(Pt[i] * F.log_softmax(logits, -1).clamp(min=-30)).sum(-1)
            loss = (Wt[i] * (ce + (v - Vt[i]).pow(2))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 5 == 0 or ep == a.epochs:
            kl_tr, tv_tr, vr_tr = evaluate(tr[:50000]); kl_ho, tv_ho, vr_ho = evaluate(ho)
            print(f"epoch {ep:3d} {time.time() - t0:6.1f}s  KL train {kl_tr:.4f} holdout {kl_ho:.4f}  "
                  f"TV holdout {tv_ho:.4f}  value RMSE train {vr_tr:.4f} holdout {vr_ho:.4f}")

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.data)), "net")
    os.makedirs(out, exist_ok=True)
    net.eval()
    with torch.no_grad():
        probs = torch.cat([F.softmax(net(Xt[b:b + 65536], Mt[b:b + 65536])[0], -1) for b in range(0, N, 65536)]).cpu().numpy()
    pol = os.path.join(out, "policy.tsv")
    write_policy(pol, keys, M, probs, meta["actions"])
    torch.save(net.state_dict(), os.path.join(out, "net.pt"))
    ref = os.path.join(os.path.dirname(os.path.abspath(a.data)), "policy.tsv")
    expl, txt = grade(pol, a.game, ref if os.path.exists(ref) else None)
    print(txt.strip().splitlines()[-2]); print(txt.strip().splitlines()[-1])
    print(f"network policy exploitability {expl:.4g} ({100 * expl / 2:.3f}% of payoff range); wrote {pol}")


if __name__ == "__main__":
    main()
