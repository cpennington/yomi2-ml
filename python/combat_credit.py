"""Do the in-between decisions change how the next combat goes? (2026-12-20, Cale: can combat wins and damage be attributed to the decisions before them?)

  python python/combat_credit.py collect --net E=...best.pt --games 256 --out data/full/exp/credit/E.pt     (a net's games against Hard AI, every decision it made)
  python python/combat_credit.py layout --rows data/full/exp/credit/E.pt                                      (which global columns look like life and meter)
  python python/combat_credit.py analyse --rows data/full/exp/credit/E.pt data/full/exp/credit/D.pt

The feature layout (public prefix of FullEncoder, 2,515 columns): characters and gems 76, zones 15 x 57 ranks at 76, phases 2 x 40 at 931, global 12 + 6 at 1011, effects 384 at 1029,
unseen 114 at 1413, history of the last 6 combats 6 x 117 at 1527 (newest first: my opener rank 57, theirs 57, I won / they won / neither), properties 184, summaries 90, speed 12.
Combat boundaries come from the history block's newest slot changing between two decisions of a player.
"""
import argparse, os, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OFF_GLOBAL, N_GLOBAL, OFF_HIST, SLOT, NF_PUBLIC = 1011, 18, 1527, 117, 2515


def collect(a):
    from hub import Hub, densify
    from hub_eval import plan
    from nets import load_net
    name, path = a.net.split("=", 1)
    work = tempfile.mkdtemp(prefix="credit-", dir=os.environ.get("YOMI_TMP") or None)   # YOMI_TMP: a folder on a roomier drive
    hub = Hub(workdir=work); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net(path, hub.F, hub.A, dev)
    matches = [(a.opp, seat, a.games, a.seed + 10_000 * seat) for seat in (0, 1)]   # --opp: "builtin" (Hard) or a net's .pt
    specs, lseat, opp, wjob = plan(matches, a.workers, 4.0, is_net=lambda o: o.endswith(".pt"))
    res, rows = hub.play(net, specs, lseat, opp, k=64, record=True, seed=a.seed, dense=False)
    n = len(rows["key"])
    X = densify(rows["fs"], torch.arange(n, device=dev), hub.F)[:, :NF_PUBLIC].half().cpu()
    torch.save(dict(X=X, key=torch.from_numpy(rows["key"]), actor=torch.from_numpy(rows["actor"]), a=rows["a"].cpu(), m=rows["m"].cpu(),
                    winner=[(r["winner"], r.get("c0"), r.get("c1")) for r in res], net=path, opp=a.opp,
                    result={r["worker"] * 1_000_000 + r["game"]: dict(r) for r in res}), a.out)   # result: per row key (as full_stream keys games), the engine's result fields
    print(f"{name}: {n:,} decisions in {len(res)} games -> {a.out}", flush=True)
    hub.close()
    import shutil; shutil.rmtree(work, ignore_errors=True)


def layout(a):
    D = torch.load(a.rows)
    X = D["X"].float(); key = D["key"]
    g = X[:, OFF_GLOBAL:OFF_GLOBAL + N_GLOBAL]
    # position within each game (rows are in play order per game key)
    order = torch.zeros(len(key))
    seen = {}
    for i, k in enumerate(key.tolist()):
        seen[k] = seen.get(k, 0) + 1; order[i] = seen[k]
    n = max(seen.values())
    for c in range(N_GLOBAL):
        col = g[:, c]
        if float(col.std()) == 0:
            continue
        by = [float(col[(order >= q * n / 5) & (order < (q + 1) * n / 5)].mean()) for q in range(5)]
        print(f"global col {c:2d}: mean {float(col.mean()):+.3f} std {float(col.std()):.3f}  by fifth of the game {[round(x, 3) for x in by]}  distinct {len(torch.unique(col))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--net", required=True); c.add_argument("--games", type=int, default=256); c.add_argument("--workers", type=int, default=16)
    c.add_argument("--seed", type=int, default=99_000_000); c.add_argument("--out", required=True)
    c.add_argument("--opp", default="builtin", help="the opponent: builtin (the Hard AI) or a net's .pt path")
    l = sub.add_parser("layout"); l.add_argument("--rows", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(getattr(a, "out", "") or "x") or ".", exist_ok=True)
    {"collect": collect, "layout": layout}[a.cmd](a)
