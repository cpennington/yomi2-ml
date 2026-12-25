"""Does another learning rate or pull get the loop's stuck main moving? (2026-12-24, Cale; investigation bigger-steps)

  python python/unstick.py train NAME --lr 1e-4 [--alpha 0.1] [--seed 1] [--iters 500]    # island U's round-1 main continued with its own settings and pool -> data/full/exp/NAME
  python python/unstick.py report NAME ...                                               # win rates in the training games against the exploiters U r1 found hardest, by fifth of the stage

Everything but the learning rate, the pull and the seed is read from the stored config of the stage (STUCK), so the arms go on exactly where it stopped. No stop rule: a fixed length.
Env for train as in scripts/step_size.sh; the net to judge is ema.pt, which is what the island carries on with. Fixed games: python/step_read.py --against u."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
STUCK = "exabU/r01-reader-main"
HARDEST = 9
SAME = ["games", "workers", "hidden", "layers", "ema", "gae_lambda", "magnet_every", "group_mix", "group_picks", "elite_list", "hard_frac", "league_frac", "league_uniform", "dormant_every",
        "eval_every", "field_games", "precision", "oracle_from", "belief_aux", "adapter_rank"]
FLAGS = ["no_critic", "cap_loss", "eval_scale", "group_exploiters", "char_adapters", "hub"]


def argv(c, name, lr, alpha, seed, iters, eval_every=None, eval_games=None, start=None):
    """full_stream.py's arguments for an arm; c: the stuck stage's stored config; start: another net to go on from (the arm's last turn), which then also is what the pull is toward. Pure."""
    stuck = c["out"].replace("\\", "/") + "/best.pt"; init = start or stuck
    c = {**c, **({"eval_every": eval_every} if eval_every else {})}
    a = ["--init", init, "--magnet", init, "--lr", str(lr), "--alpha", str(alpha), "--seed", str(seed), "--iters", str(iters), "--eval-games", str(eval_games or c["eval_games"])]
    for k in SAME:
        a += ["--" + k.replace("_", "-"), str(c[k])]
    a += ["--" + k.replace("_", "-") for k in FLAGS if c[k]]
    own = list(dict.fromkeys([os.path.dirname(c["out"].replace("\\", "/")), *c["group_own"]]))
    return a + ["--group-own", *own, "--field", *c["field"], "--pool", *dict.fromkeys([init, stuck, *(p.replace("\\", "/") for p in c["pool"])]), "--out", f"data/full/exp/{name}"]


def missing(cmd):
    """The nets among these arguments (path or name=path) that are not on disk."""
    return [p for p in cmd if p.endswith(".pt") and not os.path.exists(p.split("=", 1)[-1])]


def by_opponent(rows):
    """{exploiter: [games, wins]} over logged rows. Pure."""
    d = {}
    for x in rows:
        for k, (g, w, *_) in (x.get("league") or {}).items():
            if "exploiter" in k:
                e = d.setdefault(k, [0, 0]); e[0] += g; e[1] += w
    return d


def mean_rate(d, names):
    """The plain mean of the win rates against these exploiters, each counting once; None if one was not met. Pure."""
    return sum(d[n][1] / d[n][0] for n in names) / len(names) if all(d.get(n, [0])[0] for n in names) else None


def stage_config(d):
    from yomi.db import connect
    return json.loads(connect().execute("select config from stages where dir = ?", (d,)).fetchone()[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["train", "report"]); ap.add_argument("names", nargs="+")
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--alpha", type=float, default=0.1); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--start", help="go on from this net instead of the stuck one (the next turn of an arm)"); ap.add_argument("--eval-every", type=int); ap.add_argument("--eval-games", type=int); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    if a.what == "train":
        n = a.names[0]; cmd = argv(stage_config(STUCK), n, a.lr, a.alpha, a.seed, a.iters, a.eval_every, a.eval_games, a.start)
        gone = missing(cmd)
        if gone:
            sys.exit(f"missing nets: {gone}")
        if a.dry:
            print(" ".join(cmd)); return
        import league_two_pop as L
        L.TRAINER_EXTRA[:] = []; i = cmd.index("--out"); L.run(cmd[:i], cmd[i + 1]); return
    from league_two_pop import rows
    base = by_opponent(rows("data/full/" + STUCK)[-300:])
    hard = sorted((k for k in base if base[k][0] >= 2000), key=lambda k: base[k][1] / base[k][0])[:HARDEST]
    print(f"the {len(hard)} hardest of U r1 (its last 300 iterations): {mean_rate(base, hard):.4f}")
    for n in a.names:
        r = [x for x in rows(f"data/full/exp/{n}") if x.get("league")]; m = len(r)
        parts = [mean_rate(by_opponent(r[i * m // 5:(i + 1) * m // 5]), hard) for i in range(5)]
        print(n.ljust(24), " ".join("  -   " if v is None else f"{v:.4f}" for v in parts), f"  kl of the last row {r[-1].get('kl', 0):.4f}" if r else "no rows", flush=True)


if __name__ == "__main__":
    main()
