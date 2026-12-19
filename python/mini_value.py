"""Train the range-conditioned value net for the mini-game (see docs/mini-game.md, "Value net").

Input: public features + P0 range + P1 range over dealt hands (from `Yomi.Mini vdata`).
Output: each dealt hand's value for each player. Writes weights as text for the C# search (ValueNet.Mlp).

  python python/mini_value.py --data data/mini/v1/value/t1 data/mini/v1/value/t2 --out data/mini/v1/value/net
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn


def load(dirs):
    X, Y, M, P = [], [], [], []
    for d in dirs:
        X.append(np.load(os.path.join(d, "X.npy"))); Y.append(np.load(os.path.join(d, "Y.npy")))
        M.append(np.load(os.path.join(d, "M.npy")))
        P += open(os.path.join(d, "pubs.txt")).read().split("\n")[: len(X[-1])]
        meta = json.load(open(os.path.join(d, "meta.json")))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(M), np.array(P), meta


class Net(nn.Module):
    def __init__(self, nx, ny, hidden, layers):
        super().__init__()
        mods, w = [], nx
        for _ in range(layers):
            mods += [nn.Linear(w, hidden), nn.ReLU()]; w = hidden
        mods.append(nn.Linear(w, ny))
        self.f = nn.Sequential(*mods)

    def forward(self, x):
        return self.f(x)


def zero_sum(pred, x, m, H, nf):
    r0, r1 = x[:, nf:nf + H], x[:, nf + H:]
    err = (r0 * pred[:, :H]).sum(1) + (r1 * pred[:, H:]).sum(1)
    return pred - 0.5 * err[:, None] * m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.1, help="fraction of public states held out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    X, Y, M, P, meta = load(a.data)
    H = meta["hands"]; nf = X.shape[1] - 2 * H
    pubs = np.unique(P); rng.shuffle(pubs)
    held = set(pubs[: int(len(pubs) * a.holdout)])
    te = np.array([p in held for p in P]); tr = ~te
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda z: torch.tensor(z, dtype=torch.float32, device=dev)
    Xtr, Ytr, Mtr = T(X[tr]), T(Y[tr]), T(M[tr]); Xte, Yte, Mte = T(X[te]), T(Y[te]), T(M[te])
    net = Net(X.shape[1], Y.shape[1], a.hidden, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    print(f"{tr.sum():,} train rows, {te.sum():,} held-out rows ({len(held)} of {len(pubs)} public states), device {dev}")

    def evaluate(Xs, Ys, Ms):
        with torch.no_grad():
            p = zero_sum(net(Xs), Xs, Ms, H, nf)
            mse = (((p - Ys) ** 2) * Ms).sum() / Ms.sum()
            # range-weighted error: what the search actually feels
            r = torch.cat([Xs[:, nf:nf + H], Xs[:, nf + H:]], 1)
            werr = ((p - Ys).abs() * r).sum() / r.sum()
        return mse.sqrt().item(), werr.item()

    t0 = time.time(); best = (9, None)
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            p = zero_sum(net(Xtr[b]), Xtr[b], Mtr[b], H, nf)
            loss = (((p - Ytr[b]) ** 2) * Mtr[b]).sum() / Mtr[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 25 == 0 or ep == a.epochs:
            rtr, _ = evaluate(Xtr, Ytr, Mtr); rte, wte = evaluate(Xte, Yte, Mte)
            print(f"epoch {ep}: train RMSE {rtr:.4f}, held-out RMSE {rte:.4f}, held-out range-weighted MAE {wte:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(a.out, "value.pt"))
    lin = [m for m in net.f if isinstance(m, nn.Linear)]
    with open(os.path.join(a.out, "value_net.txt"), "w") as f:
        f.write(f"{len(lin)} {H}\n")
        for m in lin:
            w = m.weight.detach().cpu().numpy(); b = m.bias.detach().cpu().numpy()
            f.write(f"{w.shape[0]} {w.shape[1]}\n")
            f.write(" ".join(f"{v:.7g}" for v in w.ravel()) + "\n")
            f.write(" ".join(f"{v:.7g}" for v in b) + "\n")
    rte, wte = evaluate(Xte, Yte, Mte)
    json.dump({"heldout_rmse": rte, "heldout_range_mae": wte, "args": vars(a)}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"wrote {a.out}/value_net.txt")


if __name__ == "__main__":
    main()
