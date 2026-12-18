"""Record positions for a value network: play games between strong nets (and against Hard AI), keep every net
decision's features with the final result from the mover's side (+1 win, -1 loss, 0 other).

  python python/value_record.py --games 50000 --out data/full/value

Each round of --round-games games becomes one shard, <out>/shardNN.npz: cnt/col/val (sparse features, the same
layout as the imitation shards), y (int8 result for the mover), game (int64 key, unique per game in the shard).
The last shard is the held-out set for value_train.py, so hold out whole games.
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
import full_bridge as fb
from nets import load_net
from full_stream import wait_while_gaming

MAIN = "data/full/league2/r04-main/best.pt"
SP6 = "data/full/sp6/best.pt"
EXP = "data/full/league2/r04-exploiter/last.pt"
# (seat 0, seat 1, weight): "builtin" is Hard AI, which writes no positions.
def mix(MAIN, SP6, EXP):
    return [(MAIN, MAIN, 3), (MAIN, "builtin", 1.5), ("builtin", MAIN, 1.5), (MAIN, SP6, 1), (SP6, MAIN, 1),
            (SP6, "builtin", 0.5), ("builtin", SP6, 0.5), (MAIN, EXP, 0.5), (EXP, MAIN, 0.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50000)
    ap.add_argument("--round-games", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=70_000_001)
    ap.add_argument("--per-game", type=int, default=0,
                    help="keep only this many random positions per game (0 = all): positions in one game share a result, "
                         "so more games with fewer positions each generalize better")
    ap.add_argument("--out", default="data/full/value")
    ap.add_argument("--main", default=MAIN, help="the main net (most games)")
    ap.add_argument("--second", default=SP6, help="a second net (games vs the main and Hard AI)")
    ap.add_argument("--exp", default=EXP, help="an exploiter of the main")
    a = ap.parse_args()
    global MIX
    MIX = mix(a.main, a.second, a.exp)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe = fb.Worker(["--k", "1", "--games", "0"]); NF, NA = probe.F, probe.A; probe.read_frame(); probe.close()
    nets = {p: load_net(p, NF, NA, dev) for p in {s for m in MIX for s in m[:2] if s != "builtin"}}
    w = np.array([m[2] for m in MIX]); w = w / w.sum()
    rounds = (a.games + a.round_games - 1) // a.round_games
    seed = a.seed
    for r in range(rounds):
        out = os.path.join(a.out, f"shard{r:02d}.npz")
        if os.path.exists(out):
            seed += a.round_games; continue
        wait_while_gaming([])
        n_each = np.maximum(1, np.round(w * a.round_games)).astype(int)
        nw = np.maximum(1, np.round(w * a.workers)).astype(int)
        specs, wmix = [], []
        for mi, (m, n, k) in enumerate(zip(MIX, n_each, nw)):
            for j in range(k):
                g = n // k + (1 if j < n % k else 0)
                if g:
                    specs.append(("builtin" if m[0] == "builtin" else "net", "builtin" if m[1] == "builtin" else "net", g))
                    wmix.append(mi)
        wmix = np.array(wmix)
        buf = {"cnt": [], "col": [], "val": [], "key": [], "actor": []}

        def pol(feats, mask, meta, wid):
            x = torch.from_numpy(np.ascontiguousarray(feats)).to(dev); m = torch.from_numpy(mask).to(dev)
            seat = torch.from_numpy(meta[:, 2].astype(np.int64)).to(dev)
            mix = torch.from_numpy(wmix[wid]).to(dev)
            acts = torch.zeros(len(feats), dtype=torch.int64, device=dev)
            with torch.no_grad():
                for path, net in nets.items():
                    sel = torch.zeros(len(feats), dtype=torch.bool, device=dev)
                    for mi, mm in enumerate(MIX):
                        for s in (0, 1):
                            if mm[s] == path:
                                sel |= (mix == mi) & (seat == s)
                    if sel.any():
                        logits, _ = net(x[sel], m[sel])
                        g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)))
                        acts[sel] = (logits + g).argmax(-1)
            return acts.cpu().numpy()

        def on_round(meta, feats, mask, actions, wid, live):
            rr, cc = np.nonzero(feats)
            buf["cnt"].append(np.bincount(rr, minlength=len(feats)).astype(np.int32))
            buf["col"].append(cc.astype(np.uint16)); buf["val"].append(feats[rr, cc].astype(np.float16))
            buf["key"].append(wid.astype(np.int64) * 1_000_000 + meta[:, 1]); buf["actor"].append(meta[:, 2].copy())

        t = time.time()
        res = fb.run_mixed(pol, specs, a.k, seed=seed, on_round=on_round)
        seed += sum(s[2] for s in specs)
        winner = {x["worker"] * 1_000_000 + x["game"]: x["winner"] for x in res}
        key = np.concatenate(buf["key"]); actor = np.concatenate(buf["actor"])
        wv = np.array([winner.get(k, -1) for k in key])
        y = np.where(wv == actor, 1, np.where((wv == 0) | (wv == 1), -1, 0)).astype(np.int8)
        cnt, col, val = np.concatenate(buf["cnt"]), np.concatenate(buf["col"]), np.concatenate(buf["val"])
        if a.per_game:
            rng = np.random.default_rng(seed)
            order = np.lexsort((rng.random(len(key)), key))          # rows grouped by game, random order within
            first = np.r_[True, key[order][1:] != key[order][:-1]]
            rank = np.arange(len(key)) - np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
            keep = np.zeros(len(key), bool); keep[order[rank < a.per_game]] = True
            rk = np.repeat(keep, cnt)
            cnt, col, val, y, key = cnt[keep], col[rk], val[rk], y[keep], key[keep]
        np.savez(out, cnt=cnt, col=col, val=val, y=y, game=key, nf=NF)
        print(f"shard {r}: {len(res)} games, {len(y):,} positions, mover wins {np.mean(y == 1):.3f}  "
              f"[{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
