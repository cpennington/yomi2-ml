"""Two populations in one league: "steady" (sees only the original 1,413 inputs, so it cannot track trends) and
"reader" (also sees history, card counts, card properties and the per-game opponent summary).

Each round, for each population:
  1. train a fresh exploiter (full inputs, so it can learn to bait a reader) against that population's current main,
     and record its best win rate (that population's exploitability);
  2. train the main against a league of both populations' mains, all exploiters and Hard AI.
Then the two mains play each other head to head (both seats, same seeds).

  python python/league_two_pop.py --init data/full/league2/r04-main/best.pt --rounds 4 --out data/full/twopop

Needs the encoder with the summary inputs (YOMI_EXE, default "auto": the engine published with python/publish_engine.py). Results per round go to
<out>/metrics.jsonl and <out>/../twopop.log style prints.
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import RunLog

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, os.environ.get("LEAGUE_TRAINER", "full_stream.py"))   # play and update overlapped, games on the GPU hub
from registry import FIELD, STEADY_LIMIT, recipe_argv
ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(HERE)   # the repo (the pinned code copy lives elsewhere)


TRAINER_EXTRA = ["--hub"]   # passed to every trainer run


PAUSE = os.path.join(os.path.dirname(HERE), "data", "full", "PAUSE")


def run(args, out):
    """Train one stage, unless an earlier run already finished it (last.pt), so a round can resume mid-way.
    Holds before starting while data/full/PAUSE exists (a quiet machine: nothing loaded on the GPU)."""
    if os.path.exists(os.path.join(out, "last.pt")):
        print(f"{out}: already trained, reusing it", flush=True)
        return
    if os.path.exists(PAUSE):
        print("holding while data/full/PAUSE exists", flush=True)
        while os.path.exists(PAUSE):
            time.sleep(15)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "train.log"), "w") as log:
        subprocess.run([PY, TRAINER, *args, *TRAINER_EXTRA, "--out", out], stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.rmtree(os.path.join(out, "_hub"), ignore_errors=True)   # the hub's converted weights: ~1 GB a stage


def lr_stage(path, main_out, done=None):
    """The global learning-rate schedule's bookkeeping (--lr-sched): <path> maps each main stage to [first global iteration,
    iterations it ran]. A stage starts where the finished ones ended (a stage that is re-run after a crash keeps its start);
    lr_stage(path, out, iters) records a finished stage. Returns the stage's first global iteration."""
    reg = json.load(open(path)) if os.path.exists(path) else {"stages": {}}
    key = os.path.abspath(main_out)
    if done is not None:
        reg["stages"][key][1] = int(done)
    elif key not in reg["stages"]:
        reg["stages"][key] = [sum(v[1] for v in reg["stages"].values() if v[1] is not None), None]
    json.dump(reg, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    return reg["stages"][key][0]


def rows(out):
    from yomi.db import stage_points   # the stage's logged rows, from the run database (a metrics.jsonl only if the database could not take them)
    return stage_points(out)


def head_to_head(p_steady, p_reader, games, seed):
    """Win rate of the reader against the steady net, both seats, on the GPU hub. The steady net plays with its
    original inputs only (STEADY_LIMIT)."""
    import hub_eval
    ev = hub_eval.HubEval()
    try:
        res = ev.play((p_reader, 0), [((p_steady, STEADY_LIMIT), s, games, seed) for s in (0, 1)])
    finally:
        ev.close()
    return float(np.mean([hub_eval.rate(res[s], s) for s in (0, 1)]))


def field_eval(path, tag, a, args):
    """Field mean of one net: a trainer run with --iters 0 evaluates the start net on Hard AI and the whole field."""
    out = os.path.join(a.out, "_ema_eval", tag)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with open(os.path.join(out, "train.log"), "w") as log:
        subprocess.run([PY, TRAINER, "--init", path, *args, *TRAINER_EXTRA, "--ema", "0", "--iters", "0", "--field", *FIELD,
                        "--eval-games", str(a.ema_eval_games), "--field-games", str(a.ema_eval_games), "--out", out],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    r = [x for x in rows(out) if "field_mean" in x][0]["field_mean"]
    shutil.rmtree(out, ignore_errors=True)
    return r


def publish_ema(a, main_out, p, args):
    """Compare the stage's last.pt with its ema.pt on the field; the better one is what the league carries on with (best.pt)."""
    mark = os.path.join(main_out, "ema-pick.json")
    ema = os.path.join(main_out, "ema.pt")
    if os.path.exists(mark):
        pick = json.load(open(mark))
    elif os.path.exists(ema):
        fl = field_eval(os.path.join(main_out, "last.pt"), "last", a, args)
        fe = field_eval(ema, "ema", a, args)
        pick = {"last": fl, "ema": fe, "published": "ema" if fe > fl else "best"}
        if fe > fl:
            for suf in (".pt", ".belief.bin"):
                b, e = os.path.join(main_out, "best" + suf), os.path.join(main_out, "ema" + suf)
                if os.path.exists(b) and os.path.exists(e):
                    shutil.move(b, os.path.join(main_out, "best-raw" + suf))
                    shutil.copy(e, b)
        json.dump(pick, open(mark, "w"))
    else:
        return {}
    print(f"{p} main: last {pick['last']:.3f}, EMA {pick['ema']:.3f} on the field -> {pick['published']} enters the pool", flush=True)
    return {f"{p}_last_field": pick["last"], f"{p}_ema_field": pick["ema"], f"{p}_published": pick["published"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="both populations start here")
    ap.add_argument("--pool", nargs="*", default=[], help="extra league members (earlier mains and exploiters when resuming)")
    ap.add_argument("--first-round", type=int, default=1, help="round number to start at (when resuming)")
    ap.add_argument("--mains", nargs="*", default=[], metavar="NAME=NET",
                    help="AlphaStar-style league: these populations (own start nets, e.g. three random seeds) replace steady/reader; every main plays the "
                         "others' finished mains through the shared pool; each has an exploiter of its own")
    ap.add_argument("--league-exploiters", type=int, default=0, help="league exploiters per round: restarted from --init, trained against the latest mains of every population and the earlier ones, then added to the pool")
    ap.add_argument("--cap-loss", action="store_true", help="every stage: a game that reaches the move cap is a loss for both seats (full_stream --cap-loss)")
    ap.add_argument("--main-exploit-start", default="",
                    help="AlphaStar-style main exploiters: each population's exploiter starts from this fixed outside net, or 'elite': the members of --elite-list in turn, one per reset (not from the main it attacks), keeps training "
                         "across rounds in chunks of --exploit-iters against the current main, and only when its win rate reaches --me-threshold, or has stopped "
                         "improving (see --me-window), is a snapshot of it added to the pool and the exploiter reset to this net")
    ap.add_argument("--me-threshold", type=float, default=0.7, help="main exploiter: snapshot and reset once its last eval win rate against the main reaches this")
    ap.add_argument("--me-window", type=int, default=3, help="main exploiter: stable = in the last this-many chunks its win rate never beat the best of the chunks before by more than --me-eps")
    ap.add_argument("--me-eps", type=float, default=0.03, help="main exploiter: the improvement that still counts (evals of 256 games vary by about 0.03)")
    ap.add_argument("--me-timeout", type=int, default=12, help="main exploiter: a safety cap on the chunks between resets")
    ap.add_argument("--exploit-init", choices=["start", "random"], default="start",
                    help="where a main exploiter (--main-exploit-start) or league exploiter starts after every reset: start = its fixed start net, random = a freshly initialised "
                         "net with its own seed each time (2026-12-14, Cale: more variety in the styles the pool sees)")
    ap.add_argument("--exploit-rule", choices=["classic", "variable"], default="classic",
                    help="main exploiters: classic = snapshot and reset at --me-threshold, or when stable, or at the chunk cap; variable (2026-12-16, python/exploit_rule.py) = snapshot at 70%% but keep "
                         "training until a plateau (or 90%%), a second snapshot if 5 points stronger, then reset to a random net with probability 25%%, otherwise carry on with the same weights against the next main")
    ap.add_argument("--me-top", type=float, default=0.9, help="variable rule: a run ends once the win rate against the main reaches this")
    ap.add_argument("--me-reset-p", type=float, default=0.25, help="variable rule: probability that a finished run resets (1: always)")
    ap.add_argument("--me-every", action="store_true", help="every chunk's exploiter joins the pool as a snapshot, however strong it is (island T, 2026-12-22); when it resets does not change")
    ap.add_argument("--group-own", nargs="*", default=[], help="full_stream --group-own for the main stages; exploiters do not start from these folders' nets either")
    ap.add_argument("--group-exploiters", action="store_true", help="full_stream --group-exploiters for the main stages")
    ap.add_argument("--me-floor", type=float, default=0.0, help="main exploiter: a snapshot taken because it was stable or hit the chunk cap only joins the pool if its win rate is at least this (reset either way)")
    ap.add_argument("--le-threshold", type=float, default=0.7, help="a league exploiter is snapshotted into the pool (and reset) once its win rate against every population's latest main reaches this")
    ap.add_argument("--league-exploit-iters", type=int, default=0, help="iterations of a league exploiter (0: --exploit-iters)")
    ap.add_argument("--init-reader", default="", help="reader starts here instead (to continue a league)")
    ap.add_argument("--anchor", action="store_true",
                    help="safe exploitation: the reader's magnet is the steady population's newest main, so it pays "
                         "a KL cost for every move that differs from steady play")
    ap.add_argument("--patience", type=int, default=0,
                    help="trainers stop once this many evals in a row bring no new best (iteration counts become caps)")
    ap.add_argument("--precision", default="", help="full_stream --precision for every stage (default: the trainer's own, tf32)")
    ap.add_argument("--min-iters", type=int, default=0, help="patience never stops a stage before this iteration")
    ap.add_argument("--games", type=int, default=2048, help="games per training iteration (exploiters and mains)")
    ap.add_argument("--workers", type=int, default=0, help="game worker processes per trainer (0: the trainer's default)")
    ap.add_argument("--hub", action="store_true", help="accepted for old command lines: the trainer always plays on the hub")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--exploit-iters", type=int, default=100)
    ap.add_argument("--main-iters", type=int, default=100)
    ap.add_argument("--hard-frac", type=float, default=0.34)
    ap.add_argument("--league-uniform", type=float, default=0.3)
    ap.add_argument("--char-blocks", type=int, default=0, help="with --char-opps: opponent characters drawn per iteration (0: all; full_stream --char-blocks)")
    ap.add_argument("--char-opps", type=float, default=0.0, help="mains: draw league opponents per opponent character by skill with it (full_stream --char-opps beta)")
    ap.add_argument("--league-frac", type=float, default=0.4, help="share of a main's games drawn from the weighted league (win-rate weighting, Hard AI one of its members)")
    ap.add_argument("--h2h-games", type=int, default=1024, help="head-to-head games per seat")
    ap.add_argument("--oracle-from", type=int, default=0,
                    help="full_stream --oracle-from for every stage: a critic that also sees the hidden information "
                         "(run with YOMI_ORACLE=1; give the public input count, e.g. 2515 with YOMI_SPEED_INPUTS=1)")
    ap.add_argument("--belief-aux", type=float, default=0,
                    help="full_stream --belief-aux for every stage (needs --oracle-from): a hand-guesser head trained "
                         "with the policy")
    ap.add_argument("--group-mix", default="", help="full_stream --group-mix for the main stages (the opponent pool by groups; island R, python/elite.py)")
    ap.add_argument("--group-picks", default="", help="full_stream --group-picks for the main stages")
    ap.add_argument("--elite-list", default="", help="full_stream --elite-list for the main stages (python/elite.py's JSON file)")
    ap.add_argument("--eval-every", type=int, default=10, help="iterations between evals in every stage")
    ap.add_argument("--eval-games", type=int, default=0,
                    help="games per eval opponent in every stage (0: 256 for exploiters, 512 for mains; small for a smoke test)")
    ap.add_argument("--ema", type=float, default=0.99, help="weight average (decay) for the MAIN stages, saved as ema.pt (exploiters: off; 0: off everywhere)")
    ap.add_argument("--no-ema-publish", dest="ema_publish", action="store_false",
                    help="by default, after a main stage, play last.pt and ema.pt on the field (--ema-eval-games per opponent); if the EMA scores higher it "
                         "replaces best.pt (the old one is kept as best-raw.pt), so it is what enters the pool, migrates and is panel-scored")
    ap.add_argument("--ema-eval-games", type=int, default=1024)
    ap.add_argument("--lr-sched", default="3e-4,3e-5,6000", help="START,END,OVER: the main stages' learning rate falls linearly with the league's global main-stage "
                                                   "iteration from START to END over OVER iterations, then holds (bookkeeping in --lr-file; "" = constant 3e-4)")
    ap.add_argument("--exploit-lr", type=float, default=0, help="the exploiters' learning rate (0: the trainer's default, 3e-4)")
    ap.add_argument("--lr-file", default="", help="default data/full/lr-schedule.json (one counter for all islands; a smoke test keeps its own)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "smoke" in os.path.abspath(a.out):
        a.ema_eval_games = 16   # the supervisor's smoke test
    if not a.lr_file:
        a.lr_file = os.path.join(ROOT, "data", "full", "smoke-lr.json" if "smoke" in os.path.abspath(a.out) else "lr-schedule.json")
    if a.workers:
        TRAINER_EXTRA.extend(["--workers", str(a.workers)])
    if a.patience:
        TRAINER_EXTRA.extend(["--patience", str(a.patience)])
    if a.precision:
        TRAINER_EXTRA.extend(["--precision", a.precision])
    if a.min_iters:
        TRAINER_EXTRA.extend(["--min-iters", str(a.min_iters)])
    if a.cap_loss:
        TRAINER_EXTRA.append("--cap-loss")
    if a.oracle_from:
        if os.environ.get("YOMI_ORACLE") != "1":
            sys.exit("--oracle-from needs YOMI_ORACLE=1")
        TRAINER_EXTRA.extend(["--oracle-from", str(a.oracle_from)])
        if a.belief_aux:
            TRAINER_EXTRA.extend(["--belief-aux", str(a.belief_aux)])
    os.environ.setdefault("YOMI_EXE", "auto")   # the published engine (data/engine/current.txt), followed as it changes
    os.makedirs(a.out, exist_ok=True)
    log = RunLog(a.out, config=vars(a), game="full")
    size = ["--hidden", str(a.hidden), "--layers", str(a.layers)]
    pops = {"steady": ["--feature-limit", str(STEADY_LIMIT)], "reader": []}
    pf0 = a.out.rstrip("/").rstrip(os.sep) + ".pops"   # <out>.pops: "reader" (the default without the file) = one population (the reader main and its exploiter only; the
    if a.mains:
        pops = {m.split("=", 1)[0]: [] for m in a.mains}
    elif os.path.exists(pf0):                         # steady nets stay in the pool as opponents); read at the start of each run
        keep = open(pf0).read().split()
        pops = {p: v for p, v in pops.items() if p in keep}
    else:   # 2026-12-20 (Cale): reader only unless a .pops file says "steady reader"; a missing file used to mean both and trained steady nets on four new islands
        pops = {p: v for p, v in pops.items() if p == "reader"}
    target = {p: a.init for p in pops}
    for m in a.mains:
        target[m.split("=", 1)[0]] = m.split("=", 1)[1]
    if a.init_reader:
        target["reader"] = a.init_reader
    mains, exploiters = list(dict.fromkeys(list(target.values()) + a.pool)), []
    for r in range(a.first_round, a.first_round + a.rounds):
        t0 = time.time(); row = {}
        for p in pops:
            ex_out = os.path.join(a.out, f"r{r:02d}-{p}-exploiter")
            from yomi import db as yomidb
            me_k = yomidb.exploit_key(a.out, f"{p}-exploiter")   # main-exploit mode: the database row (was a .state file): cont (last.pt to continue from), chunks, since (first round), ...
            me = yomidb.load_exploit(me_k) if a.main_exploit_start else None
            cont = me.get("cont") if me and me.get("cont") and os.path.exists(me["cont"]) else ""
            gen = (me or {}).get("gen", 0)
            # 2026-12-21: a round that was cut off in its main stage starts over with its exploiter stage finished and already counted; counting the chunk again would look like a plateau
            counted = bool(me) and me.get("round") == r and os.path.exists(os.path.join(ex_out, "last.pt"))
            if me and me.get("cont") and not cont:   # the weights it should continue from are gone (2026-12-16: the league split moved the folders): a fresh random net, and its counters start over
                print(f"round {r}: main exploiter {p}: {me['cont']} is gone; starts from a fresh random net, counters reset", flush=True)
                me = {**me, "chunks": 0, "iters": 0, "hist": [], "snap": None}; gen += 1
            if a.main_exploit_start == "elite" and cont and not counted:
                import exploit_rule
                if exploit_rule.stalled(me.get("hist", []), a.me_threshold):   # 2026-12-21 (Cale): a random-start exploiter that slowed down short of the threshold gives way to a strong net
                    print(f"round {r}: main exploiter {p} stalled at {me['hist'][-1]:.3f} after {me.get('chunks', 0)} chunks: restarts from a strong net", flush=True)
                    me = {**me, "chunks": 0, "iters": 0, "hist": [], "snap": None, "snaps": {}}; gen += 1; cont = ""
            rnd_init = bool(a.main_exploit_start) and a.exploit_init == "random" and not cont   # a fresh random net: no --init, its own seed per reset
            me_start = a.main_exploit_start
            if me_start == "elite" and not cont:   # 2026-12-21 (Cale, island S): every reset starts from the next strong net of the elite list
                import exploit_rule
                me_start = exploit_rule.start_net([m["path"] for m in json.load(open(a.elite_list))["members"]], gen, [os.path.relpath(a.out), *a.group_own], target[p])
                row[f"{p}_exploit_start"] = me_start
                print(f"round {r}: main exploiter {p} number {gen + 1} starts from {me_start}", flush=True)
            run([*(["--layernorm", "--init-seed", str(1000 * gen + 100 * list(pops).index(p) + 11)] if rnd_init else ["--init", cont or me_start] if a.main_exploit_start else ["--init", target[p]]),
                 *size, "--pool", target[p], *recipe_argv("exploiter"), "--field", f"target={target[p]}",
                 *(["--lr", str(a.exploit_lr)] if a.exploit_lr else []),
                 "--iters", str(a.exploit_iters), "--games", str(a.games), "--eval-every", str(a.eval_every),
                 "--eval-games", str(a.eval_games or 256), "--field-games", str(a.eval_games or 512)], ex_out)
            ex = [x for x in rows(ex_out) if "vs_target" in x]
            row[f"{p}_exploit_best"] = max(x["vs_target"] for x in ex)
            if counted:
                if os.path.exists(os.path.join(ex_out, "snapshot.pt")):
                    exploiters.append(os.path.join(ex_out, "snapshot.pt"))
                print(f"round {r}: main exploiter {p}: this chunk was counted before the round was cut off", flush=True)
            elif a.main_exploit_start:
                last_wr = ex[-1]["vs_target"]; chunks = me.get("chunks", 0) + 1
                iters_done = me.get("iters", me.get("chunks", 0) * 400) + a.exploit_iters   # a cycle's length in iterations (chunks were 400 iterations until 2026-12-15, then 500)
                row[f"{p}_exploit_last"] = last_wr; row[f"{p}_exploit_chunks"] = chunks; row[f"{p}_exploit_iters"] = iters_done
                hist = me.get("hist", []) + [last_wr]
                if a.exploit_rule == "variable":
                    import exploit_rule
                    snap_chunk = (me.get("snaps") or {}).get("@chunk")   # the chunk number of the last snapshot (kept in exploit_snap under the scope "@chunk")
                    dec = exploit_rule.decide(hist, me.get("snap"), a.me_floor, f"{os.path.basename(a.out)}-{p}-{gen}", a.me_threshold,
                                              snap_age=(chunks - snap_chunk) if snap_chunk is not None else (99 if me.get("snap") is not None else None), top_at=a.me_top, reset_p=a.me_reset_p)   # a snapshot from before this rule has no chunk number: counts as old
                    done, reset, keep, snap = dec["done"], dec["reset"], dec["snapshot"] is not None, (last_wr if dec["snapshot"] else me.get("snap"))
                    if keep:
                        snap_chunk = chunks
                    why = dec["snapshot"]
                    if a.me_every and not keep:   # the rule's own record (snap, its chunk) stays as it is, so the exploiter resets when it would have
                        keep, why = True, "every round"
                else:
                    stable = len(hist) > a.me_window and max(hist[-a.me_window:]) <= max(hist[:-a.me_window]) + a.me_eps
                    done = last_wr >= a.me_threshold or stable or chunks >= a.me_timeout
                    keep = done and (last_wr >= a.me_threshold or last_wr >= a.me_floor)   # a stable or capped snapshot weaker than --me-floor is dropped
                    reset, snap = done, None
                    why = "reached the threshold" if last_wr >= a.me_threshold else "stable" if stable else "chunk cap"
                if keep:
                    shutil.copy(os.path.join(ex_out, "last.pt"), os.path.join(ex_out, "snapshot.pt"))
                    exploiters.append(os.path.join(ex_out, "snapshot.pt"))
                # variable rule: a finished run that is not reset keeps its weights, its age in chunks, its last 8 chunk win rates and its last snapshot's win rate: plateau and decline
                # are judged over the trailing chunks (2026-12-19), a reset to a random net is what starts the history over
                yomidb.save_exploit(me_k, {"cont": "" if reset else os.path.join(ex_out, "last.pt"), "chunks": 0 if reset else chunks, "iters": 0 if reset else iters_done,
                                           "hist": [] if reset else hist[-8:], "snap": None if reset else snap, "snaps": {} if reset or not a.main_exploit_start or a.exploit_rule != "variable" or snap_chunk is None else {"@chunk": snap_chunk}, "since": me.get("since", r),
                                           "win_rate": last_wr, "round": r, "gen": gen + 1 if done else gen})
                print(f"round {r}: main exploiter {p} chunk {chunks}, win rate against the main {last_wr:.3f}: "
                      + ((f"snapshot added to the pool ({why})" if keep else f"not added to the pool ({why or 'too weak'})")
                         + ((", reset to a random net" if a.exploit_init == "random" else ", reset to the next strong net" if a.main_exploit_start == "elite" else ", reset to the outside start net") if reset else
                            ", run over, keeps its weights for the next main" if done else ", keeps training")), flush=True)
            else:
                exploiters.append(os.path.join(ex_out, "last.pt"))
            print(f"round {r}: exploiter vs {p} best {row[f'{p}_exploit_best']:.3f}", flush=True)
            try:
                from yomi.db import record_exploit
                record_exploit(a.out, r, p, row[f'{p}_exploit_best'])
            except Exception as e:
                print(f"exploit result not stored: {e!r}", flush=True)
        for k in range(a.league_exploiters):
            # League exploiters (AlphaStar): each keeps training across rounds, a chunk of --league-exploit-iters a round against the league (the latest main
            # of every population and all earlier mains, plus the snapshots of league exploiters). Only when its win rate against every population's latest
            # main reaches --le-threshold is a snapshot of it (snapshot.pt) added to the pool and the exploiter reset to the start net.
            le_out = os.path.join(a.out, f"r{r:02d}-league-exploiter{k + 1}")
            from yomi import db as yomidb
            le_k = yomidb.exploit_key(a.out, f"league-exploiter{k + 1}")   # cont: the chunk to continue from, or ""
            st = yomidb.load_exploit(le_k)
            cont = st.get("cont", ""); gen = st.get("gen", 0)
            start = cont if cont and os.path.exists(cont) else a.init
            rnd_init = a.exploit_init == "random" and not (cont and os.path.exists(cont))
            field = [f"{q}={target[q]}" for q in pops]
            run([*(["--layernorm", "--init-seed", str(1000 * gen + 10 * k + 22)] if rnd_init else ["--init", start]), *size, "--pool", *dict.fromkeys(list(target.values()) + mains + exploiters), *recipe_argv("exploiter"), "--field", *field,
                 *(["--lr", str(a.exploit_lr)] if a.exploit_lr else []),
                 "--iters", str(a.league_exploit_iters or a.exploit_iters), "--games", str(a.games), "--eval-every", str(a.eval_every),
                 "--eval-games", str(a.eval_games or 256), "--field-games", str(a.eval_games or 512)], le_out)
            ev = [x for x in rows(le_out) if all(f"vs_{q}" in x for q in pops)]
            wr = min(ev[-1][f"vs_{q}"] for q in pops) if ev else 0.0   # the last eval: its worst win rate against the populations' latest mains
            passed = wr >= a.le_threshold
            if passed:
                shutil.copy(os.path.join(le_out, "last.pt"), os.path.join(le_out, "snapshot.pt"))
                exploiters.append(os.path.join(le_out, "snapshot.pt"))
            yomidb.save_exploit(le_k, {"cont": "" if passed else os.path.join(le_out, "last.pt"), "win_rate": wr, "round": r, "gen": gen + 1 if passed else gen})
            row[f"league_exploiter{k + 1}_worst_vs_mains"] = wr
            print(f"round {r}: league exploiter {k + 1} chunk done, worst win rate against the populations' latest mains {wr:.3f}: "
                  + ("snapshot added to the pool, reset to " + ("a random net" if a.exploit_init == "random" else "the start net") if passed else "keeps training"), flush=True)
        for p, extra in pops.items():
            main_out = os.path.join(a.out, f"r{r:02d}-{p}-main")
            # per-population trainer options from <out>.<population>-args (read each round, so they can change
            # between rounds without restarting anything), e.g. data/full/twopop2.reader-args: --char-adapters
            pf = f"{a.out.rstrip('/').rstrip(os.sep)}.{p}-args"
            if os.path.exists(pf):
                extra = extra + open(pf).read().split()
            elif p == "reader":   # 2026-12-20 (Cale): the standard main recipe without the file (P, Q and R had none and trained with the oracle critic on and no dormant-unit checks)
                extra = extra + ["--no-critic", "--dormant-every", "50"]
            if "steady" not in pops:
                magnet = ["--magnet", target[p]]   # one population: the previous round's reader best (EMA if it won), fixed within the stage
            else:
                magnet = ["--magnet", target["steady"]] if (a.anchor and p == "reader") else ["--magnet-best"]
            lr = []
            if a.lr_sched:
                lr = ["--lr-sched", a.lr_sched + "," + str(lr_stage(a.lr_file, main_out))]
            run(["--init", target[p], *size, *extra, *magnet, *lr, "--ema", str(a.ema), "--gae-lambda", "0.95", "--league-frac", str(a.league_frac),
                 "--league-uniform", str(a.league_uniform), "--hard-frac", str(a.hard_frac),
                 *(["--group-mix", a.group_mix, "--elite-list", a.elite_list] + (["--group-picks", a.group_picks] if a.group_picks else []) + (["--group-exploiters"] if a.group_exploiters else []) + (["--group-own", *a.group_own] if a.group_own else []) if a.group_mix else []), "--char-opps", str(a.char_opps), "--char-blocks", str(a.char_blocks), "--eval-scale",
                 "--pool", *dict.fromkeys(mains + [target[q] for q in pops] + exploiters), "--field", *FIELD,
                 "--iters", str(a.main_iters), "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games or 512)], main_out)
            if a.lr_sched:
                lr_stage(a.lr_file, main_out, done=max(x["step"] for x in rows(main_out)))
            if a.ema_publish and a.ema > 0:
                row.update(publish_ema(a, main_out, p, [*size, *extra]))
            ev = [x for x in rows(main_out) if "field_mean" in x]
            best = max(ev, key=lambda x: x["field_mean"])
            row[f"{p}_field_mean"] = best["field_mean"]; row[f"{p}_vs_hard"] = best["vs_hard"]
            target[p] = os.path.join(main_out, "best.pt")
            print(f"round {r}: {p} main best field mean {best['field_mean']:.3f}, vs Hard AI {best['vs_hard']:.3f}", flush=True)
        mains += [target[p] for p in pops]
        if "steady" in pops and "reader" in pops:
            row["reader_vs_steady"] = head_to_head(target["steady"], target["reader"], a.h2h_games, 9_000_000 + r * 10_000)
        row["round_seconds"] = time.time() - t0
        log.log(r, **row)
        print(f"round {r}: " + (f"reader vs steady head to head {row['reader_vs_steady']:.3f}  " if "reader_vs_steady" in row else "")
              + f"[{row['round_seconds'] / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
