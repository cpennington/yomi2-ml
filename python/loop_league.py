"""One round of the alternating loop (2026-12-24, Cale: "the main trains until it is winning against its current set of opponents, and then the exploiter trains until it finds a new
weakness, and then that loops"). The supervisor runs it instead of league_two_pop.py for an island with loop=True in registry.py; stages, logs and folders are the same as there.

  1. Starts: the main itself (an exploiter from there gains fastest, docs/results/2026-12-24-exploiters-kept-or-restarted.md, but finds what is near), and the best of other families among
     the strong nets of the elite list and every exploiter in the pool, by their games against the main. Even rounds try the others first, so that the search does not always end with the main's copy.
  2. Exploiters: up to --exploiters stages, one after the other, each until it wins --goal of its games or no longer improves (loop_rule.py). The first that reaches the goal is the last one
     trained. Each that beats the main (JOIN) enters the pool.
  3. Main: trains against the pool, a large share of the games against the exploiters, until it wins half against every one of them or no longer gets closer. Its weight average (ema.pt) is
     what the next loop starts from: the fixed old field that picks between the average and the last net elsewhere says nothing about being hard to exploit.

  python python/loop_league.py --init data/full/x/r01-reader-main/best.pt --round 2 --pool ... --elite-list data/full/elite/U.json --out data/full/x
"""
import argparse, json, os, shutil, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import league_two_pop as L
import loop_rule
from registry import FIELD, recipe_argv

JOIN = 0.5   # an exploiter below this did not find a weakness: it stays out of the pool


def is_exploiter(path):
    return "exploiter" in os.path.basename(os.path.dirname(path.replace("\\", "/")))


def family(path):
    """What a start net counts as: its island's family (tournament.FAMILY), exploiters apart from the mains."""
    from registry import ISLANDS
    from tournament import FAMILY
    p = os.path.relpath(path).replace("\\", "/")
    I = next((k for k, v in ISLANDS.items() if p.startswith(v["dir"] + "/")), os.path.dirname(os.path.dirname(p)))
    return FAMILY.get(I, I) + ("-exploiter" if is_exploiter(p) else "")


def candidates(elite, pool, target, own=()):
    """The nets an exploiter may start from: the elite list and the pool's exploiters, without the main under attack and this lineage's own mains (own: folders)."""
    norm = lambda p: os.path.relpath(p).replace("\\", "/")
    own = tuple(norm(d) + "/" for d in own)
    out = [norm(p) for p in elite if not norm(p).startswith(own or ("\0",))] + [norm(p) for p in pool if is_exploiter(p)]
    return [p for p in dict.fromkeys(out) if p != norm(target)]


def pick_starts(rates, n, fam=family):
    """rates: {net: win rate against the main}. The n best, of different families while there are any. Pure."""
    order, out, seen = sorted(rates, key=lambda p: -rates[p]), [], set()
    for p in order:
        if fam(p) not in seen:
            seen.add(fam(p)); out.append(p)
    return (out + [p for p in order if p not in out])[:n]


def order_starts(target, others, rnd):
    """The main itself first in odd rounds, last in even ones. Pure."""
    return [target, *others] if rnd % 2 or not others else [*others, target]


def win_rates(target, nets, games, seed):
    """{net: its win rate against the target}, both seats, on the hub."""
    import hub_eval
    ev = hub_eval.HubEval()
    try:
        res = ev.play((target, 0), [((p, 0), s, games // 2, seed) for p in nets for s in (0, 1)])
    finally:
        ev.close()
    return {p: sum(r["winner"] == 1 - s for s in (0, 1) for r in res[2 * i + s]) / (games // 2 * 2) for i, p in enumerate(nets)}


def outcome(pts, goal, cap):
    """(win rate over the last evals, iterations, "goal" | "stuck" | "cap") of a finished exploiter stage from its logged rows. Pure."""
    ev = [(x["step"], x["vs_target"]) for x in pts if "vs_target" in x]
    v = [r for _, r in ev[-loop_rule.LAST:]]; w, it = sum(v) / len(v), ev[-1][0]
    return w, it, "goal" if w >= goal and it >= loop_rule.MIN else "stuck" if it < cap else "cap"


def adopt_ema(out):
    """The stage's weight average becomes best.pt; the field's pick is kept as best-raw.pt. Can be repeated after a crash."""
    for suf in (".pt", ".belief.bin"):
        b, raw, e = (os.path.join(out, n + suf) for n in ("best", "best-raw", "ema"))
        if os.path.exists(e):
            if os.path.exists(b) and not os.path.exists(raw):
                shutil.copy(b, raw)
            shutil.copy(e, b)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="the main this round starts from and the exploiters attack")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--pool", nargs="*", default=[])
    ap.add_argument("--elite-list", required=True)
    ap.add_argument("--group-own", nargs="*", default=[], help="folders of the parent island: its history counts as this island's own")
    ap.add_argument("--exploiters", type=int, default=2, help="at most this many a round")
    ap.add_argument("--goal", type=float, default=0.6, help="an exploiter has found a weakness")
    ap.add_argument("--exploit-iters", type=int, default=2000, help="cap")
    ap.add_argument("--main-goal", type=float, default=loop_rule.GOAL)
    ap.add_argument("--main-iters", type=int, default=2000, help="cap")
    ap.add_argument("--group-mix", default="hard=0.08,elite=0.25,snap=0.42,recent=0.10,self=0.15")
    ap.add_argument("--group-picks", default="elite=3,snap=6,recent=2")
    ap.add_argument("--start-games", type=int, default=512, help="games of each possible start against the main")
    ap.add_argument("--games", type=int, default=2048); ap.add_argument("--eval-every", type=int, default=10); ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5, help="the main's learning rate")
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--trainer", nargs=argparse.REMAINDER, default=[], help="everything after this goes to every stage (--hub, --workers, --precision, --oracle-from ...)")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    from yomi import db as yomidb
    a = parse(argv); t0 = time.time(); r = a.round
    os.environ.setdefault("YOMI_EXE", "auto")
    os.makedirs(a.out, exist_ok=True)
    L.TRAINER_EXTRA[:] = a.trainer or ["--hub"]
    log = L.RunLog(a.out, config=vars(a), game="full"); row = {}
    stage = lambda name: os.path.join(a.out, f"r{r:02d}-{name}")
    size = ["--hidden", "1024", "--layers", "3"]

    key = yomidb.exploit_key(a.out, "loop-starts"); st = yomidb.load_exploit(key)
    if st.get("round") == r and st.get("targets"):   # the round was cut off: the same starts again
        starts = st["targets"]
    else:
        last = [p for k in range(1, a.exploiters + 1) for p in [os.path.join(a.out, f"r{r - 1:02d}-" + ex_name(k), "last.pt")] if os.path.exists(p) and not os.path.exists(p[:-7] + "snapshot.pt")]
        elite = [m["path"] for m in json.load(open(a.elite_list))["members"]]
        rates = win_rates(a.init, candidates(elite, a.pool + last, a.init, [a.out, *a.group_own]), a.start_games, 70_000_000 + r * 10_000)
        starts = order_starts(a.init, pick_starts(rates, a.exploiters - 1), r)
        yomidb.save_exploit(key, {"round": r, "since": st.get("since", r), "targets": starts, "snaps": {os.path.dirname(p): w for p, w in rates.items()}})
        print(f"round {r}: {len(rates)} possible starts; the best: " + ", ".join(f"{p} {rates[p]:.3f}" for p in sorted(rates, key=lambda p: -rates[p])[:5]), flush=True)

    joined, best, spent = [], 0.0, 0
    for k, start in enumerate(starts, 1):
        out = stage(ex_name(k))
        L.run(["--init", start, *size, "--pool", a.init, *recipe_argv("exploiter"), "--field", f"target={a.init}", "--stop-exploiter", str(a.goal), "--iters", str(a.exploit_iters),
               "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games // 2), "--field-games", str(a.eval_games)], out)
        w, it, why = outcome(L.rows(out), a.goal, a.exploit_iters)
        best, spent = max(best, w), spent + it
        row.update({f"loop_exploit{k}_start": start, f"loop_exploit{k}_win": w, f"loop_exploit{k}_iters": it, f"loop_exploit{k}_end": why})
        if w >= JOIN:
            shutil.copy(os.path.join(out, "last.pt"), os.path.join(out, "snapshot.pt")); joined.append(os.path.join(out, "snapshot.pt"))
        print(f"round {r}: exploiter {k} from {start}: {w:.3f} after {it} iterations ({why}), " + ("joins the pool" if w >= JOIN else "stays out"), flush=True)
        if why == "goal":
            break
    row.update(reader_exploit_best=best, loop_exploit_iters=spent, loop_joined=len(joined))
    yomidb.record_exploit(a.out, r, "reader", best)
    print(f"round {r}: exploiter vs reader best {best:.3f}", flush=True)

    out = stage("reader-main"); pf = a.out.rstrip("/\\") + ".reader-args"
    extra = open(pf).read().split() if os.path.exists(pf) else ["--no-critic", "--dormant-every", "50"]
    L.run(["--init", a.init, *size, *extra, "--magnet", a.init, "--lr", str(a.lr), "--ema", str(a.ema), "--gae-lambda", "0.95", "--league-uniform", "0",
           "--group-mix", a.group_mix, "--group-picks", a.group_picks, "--elite-list", a.elite_list, "--group-exploiters", *(["--group-own", *a.group_own] if a.group_own else []),
           "--stop-main", str(a.main_goal), "--eval-scale", "--pool", *dict.fromkeys([a.init, *a.pool, *joined]), "--field", *FIELD, "--iters", str(a.main_iters),
           "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games)], out)
    adopt_ema(out)
    pts = L.rows(out); ev = [x for x in pts if "field_mean" in x]; end = [x for x in pts if "loop_open" in x]
    row.update(reader_field_mean=ev[-1]["field_mean"], reader_vs_hard=ev[-1]["vs_hard"], loop_main_iters=pts[-1]["step"], round_seconds=time.time() - t0)
    if end:
        row.update(loop_main_open=end[-1]["loop_open"], **{f"loop_main_{k}": end[-1][f"loop_{k}"] for k in ("value", "worst") if f"loop_{k}" in end[-1]})
    log.log(r, **row)
    print(f"round {r}: main trained {row['loop_main_iters']} iterations, {row.get('loop_main_open')} exploiters still win against it  [{row['round_seconds'] / 60:.0f} min]", flush=True)


def ex_name(k):
    """The k-th exploiter's folder name: the first is the island's reader-exploiter, as elsewhere, the others are named like league exploiters."""
    return "reader-exploiter" if k == 1 else f"league-exploiter{k}"


if __name__ == "__main__":
    main()
