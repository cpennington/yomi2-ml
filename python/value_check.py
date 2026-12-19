"""How good is a net's own value head as a leaf value for search? (step 1 of the search test, 2026-12-17, Cale)

Plays the net against Hard AI (both seats) and against a second net, records every position the net decided at (with the value head's prediction made while playing, the
same one the league's GAE uses) and scores it against the game's actual result for the mover (+1 win, -1 loss; --cap-loss: a game with no winner is a loss).

  python python/value_check.py --net data/full/seedE/r20-reader-main/best.pt --other data/full/seedE/r19-reader-main/best.pt --games 256 --out data/full/value-check/E-r20

Prints and writes <out>.json: per opponent and overall the mean squared error (predicting 0 gives 1.0), explained variance, correlation, sign accuracy, calibration by predicted-value
decile, and the error by how far into the game the position is (fifths of the game's own decision count; the openers are in the first fifths). Env as the panel's:
YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50.
"""
import argparse, json, os, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hub import Hub
from hub_eval import plan
from nets import load_net


def score(v, y, frac):
    v = np.asarray(v, np.float64); y = np.asarray(y, np.float64); n = len(v)
    mse = float(np.mean((v - y) ** 2)); var = float(np.var(y))
    out = dict(n=int(n), mse=mse, mse_zero=float(np.mean(y ** 2)), explained_var=float(1 - mse / var) if var > 1e-9 else None,
               corr=float(np.corrcoef(v, y)[0, 1]) if v.std() > 1e-9 and y.std() > 1e-9 else None,
               sign_acc=float(np.mean(np.sign(v) == y)), mean_pred=float(v.mean()), mean_y=float(y.mean()))
    q = np.quantile(v, np.linspace(0, 1, 11)); q[-1] += 1e-9
    out["calibration"] = [dict(pred=float(v[(v >= q[i]) & (v < q[i + 1])].mean()), actual=float(y[(v >= q[i]) & (v < q[i + 1])].mean()),
                               n=int(((v >= q[i]) & (v < q[i + 1])).sum())) for i in range(10) if ((v >= q[i]) & (v < q[i + 1])).any()]
    b = np.minimum((frac * 5).astype(int), 4)
    out["by_fifth"] = [dict(fifth=i + 1, n=int((b == i).sum()), mse=float(np.mean((v[b == i] - y[b == i]) ** 2)), sign_acc=float(np.mean(np.sign(v[b == i]) == y[b == i])))
                       for i in range(5) if (b == i).any()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--other", default="", help="a second net to play (games with it add positions; default: Hard AI only)")
    ap.add_argument("--games", type=int, default=256, help="games per seat per opponent")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=91_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    hub = Hub(workdir=tempfile.mkdtemp(prefix="valcheck-"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net(a.net, hub.F, hub.A, dev)
    opps = ["builtin"] + ([a.other] if a.other else [])
    matches = [(o, seat, a.games, a.seed + 10_000 * (2 * i + seat)) for i, o in enumerate(opps) for seat in (0, 1)]
    specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
    res, rows = hub.play(net, specs, lseat, opp, k=a.k, record=True, seed=a.seed, dense=False)
    hub.close()
    winner = {r["worker"] * 1_000_000 + r["game"]: r["winner"] for r in res}
    owner = {r["worker"] * 1_000_000 + r["game"]: int(wjob[r["worker"]]) // 2 for r in res}   # matches come in pairs (seat 0, seat 1) per opponent
    key = np.asarray(rows["key"]); actor = np.asarray(rows["actor"]); v = rows["v"].float().cpu().numpy()
    wv = np.array([winner.get(k, -1) for k in key])
    y = np.where(wv == actor, 1.0, -1.0)   # a game with no winner counts as a loss for both (--cap-loss, as in training)
    # position within its game: rank among the game's recorded rows for that mover, as a fraction
    order = np.lexsort((np.arange(len(key)), actor, key)); frac = np.zeros(len(key))
    gk = np.stack([key[order], actor[order]], 1); start = np.r_[0, np.nonzero((gk[1:] != gk[:-1]).any(1))[0] + 1]; cnt = np.diff(np.r_[start, len(order)])
    frac[order] = (np.arange(len(order)) - np.repeat(start, cnt)) / np.repeat(np.maximum(cnt, 1), cnt)
    opp_of = np.array([owner.get(k, 0) for k in key])
    out = dict(net=a.net, other=a.other, games_per_seat=a.games, overall=score(v, y, frac), seconds=time.time() - t0)
    for i, o in enumerate(opps):
        m = opp_of == i
        if m.any():
            out["vs_" + ("hard" if o == "builtin" else "other")] = score(v[m], y[m], frac[m])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    for k in ("overall", "vs_hard", "vs_other"):
        if k in out:
            s = out[k]
            print(f"{k:9s} n {s['n']}  MSE {s['mse']:.3f} (predicting 0: {s['mse_zero']:.3f})  explained variance {s['explained_var']:.3f}  corr {s['corr']:.3f}  sign accuracy {s['sign_acc']:.3f}", flush=True)
            print("          by fifth of the game: " + "  ".join(f"{f['fifth']}: mse {f['mse']:.2f} acc {f['sign_acc']:.2f}" for f in s["by_fifth"]), flush=True)
    print("calibration (overall, predicted -> actual): " + "  ".join(f"{c['pred']:+.2f}->{c['actual']:+.2f}" for c in out["overall"]["calibration"]), flush=True)


if __name__ == "__main__":
    main()
