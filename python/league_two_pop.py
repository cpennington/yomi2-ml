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
from typing import NamedTuple, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exploit_rule
import one_copy
import standby
from registry import FIELD, STEADY_LIMIT, recipe_argv
from runlog import RunLog
from yomi import db as yomidb

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, os.environ.get("LEAGUE_TRAINER", "full_stream.py"))   # play and update overlapped, games on the GPU hub
ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(HERE)   # the repo (the pinned code copy lives elsewhere)
TRAINER_EXTRA = ["--hub"]   # passed to every trainer run
TRAIN = None   # (script, arguments, log) -> the exit code of a stage trained in this process, or None if it needs one of its own (one_process.py sets it)
PAUSE = os.path.join(ROOT, "data", "full", "PAUSE")


def run(args, out):
    """Train one stage, unless an earlier run already finished it (last.pt), so a round can resume mid-way.
    Holds before starting while data/full/PAUSE exists (a quiet machine: nothing loaded on the GPU)."""
    if os.path.exists(os.path.join(out, "last.pt")):
        print(f"{out}: already trained, reusing it", flush=True)
        return
    if os.path.exists(PAUSE):
        if TRAIN:
            print("training is paused: this turn runs again afterwards", flush=True); sys.exit(75)   # one_process.HELD: its process ends, and with it what it holds on the GPU
        print("holding while data/full/PAUSE exists", flush=True)
        while os.path.exists(PAUSE):
            time.sleep(15)
    os.makedirs(out, exist_ok=True)
    cmd = [PY, TRAINER, *args, *TRAINER_EXTRA, "--out", out]; log = os.path.join(out, "train.log"); rc = TRAIN(TRAINER, cmd[2:], log) if TRAIN else None
    if rc is None:
        rc = standby.run(cmd, log=log)   # by the process that waits with torch loaded, if there is one
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)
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
    """A stage's logged rows, from the run database (a metrics.jsonl only if the database could not take them)."""
    return yomidb.stage_points(out)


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
                    one_copy.link(e, b)
        json.dump(pick, open(mark, "w"))
    else:
        return {}
    print(f"{p} main: last {pick['last']:.3f}, EMA {pick['ema']:.3f} on the field -> {pick['published']} enters the pool", flush=True)
    return {f"{p}_last_field": pick["last"], f"{p}_ema_field": pick["ema"], f"{p}_published": pick["published"]}


def build_parser():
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
    return ap


def parse():
    a = build_parser().parse_args()
    smoke = "smoke" in os.path.abspath(a.out)   # the supervisor's smoke test
    if smoke:
        a.ema_eval_games = 16
    if not a.lr_file:
        a.lr_file = os.path.join(ROOT, "data", "full", "smoke-lr.json" if smoke else "lr-schedule.json")
    if a.oracle_from and os.environ.get("YOMI_ORACLE") != "1":
        sys.exit("--oracle-from needs YOMI_ORACLE=1")
    return a


def options(**flags):
    """Trainer flags for the options that are set: options(lr=1e-4, cap_loss=True, patience=0) -> ["--lr", "0.0001", "--cap-loss"]."""
    out = []
    for name, value in flags.items():
        if value:
            out.append("--" + name.replace("_", "-"))
            if isinstance(value, (list, tuple)):
                out += value
            elif value is not True:
                out.append(str(value))
    return out


def every_stage_options(a):
    """The flags every trainer run gets (TRAINER_EXTRA)."""
    return options(workers=a.workers, patience=a.patience, precision=a.precision, min_iters=a.min_iters, cap_loss=a.cap_loss,
                   oracle_from=a.oracle_from, belief_aux=a.belief_aux if a.oracle_from else 0)


class Verdict(NamedTuple):
    """What becomes of a main exploiter after a chunk of training."""
    done: bool                  # its run is over
    reset: bool                 # it starts over from another net
    keep: bool                  # a snapshot of it joins the pool
    why: Optional[str]          # ... for this reason
    snap: Optional[float] = None        # its last snapshot's win rate, and the chunk that was taken in
    snap_chunk: Optional[int] = None


def classic_verdict(a, hist, chunks):
    """--exploit-rule classic: a snapshot and a reset at --me-threshold, when stable, or at the chunk cap; a stable or capped one weaker than --me-floor is dropped."""
    win = hist[-1]
    strong = win >= a.me_threshold
    stable = len(hist) > a.me_window and max(hist[-a.me_window:]) <= max(hist[:-a.me_window]) + a.me_eps
    done = strong or stable or chunks >= a.me_timeout
    return Verdict(done, done, done and (strong or win >= a.me_floor), "reached the threshold" if strong else "stable" if stable else "chunk cap")


def variable_verdict(a, hist, chunks, state, seed):
    """--exploit-rule variable (python/exploit_rule.py). With --me-every the snapshot is taken anyway, but the rule's own record of
    snapshots stays as it is, so the exploiter resets when it would have."""
    snap, snap_chunk = state.get("snap"), state.get("snaps", {}).get(SNAP_CHUNK)
    age = chunks - snap_chunk if snap_chunk is not None else 99 if snap is not None else None   # a snapshot from before this rule has no chunk number: counts as old
    rule = exploit_rule.decide(hist, snap, a.me_floor, seed, a.me_threshold, snap_age=age, top_at=a.me_top, reset_p=a.me_reset_p)
    why = rule["snapshot"]
    if why:
        snap, snap_chunk = hist[-1], chunks
    elif a.me_every:
        why = "every round"
    return Verdict(rule["done"], rule["reset"], why is not None, why, snap, snap_chunk)


SNAP_CHUNK = "@chunk"   # the scope of the exploit_snap table that holds the chunk number of the last snapshot
NEW_RUN = {"chunks": 0, "iters": 0, "hist": [], "snap": None, "snaps": {}}   # an exploiter's counters when it starts over


class League:
    """The populations, their newest mains (target) and everything trained so far; play_round() adds a round.
    A stage that an earlier, cut-off run finished is reused (run)."""

    def __init__(self, a):
        self.a = a
        self.size = ["--hidden", str(a.hidden), "--layers", str(a.layers)]
        self.populations = self._populations()   # name -> its mains' own trainer flags
        self.target = {p: a.init for p in self.populations}   # name -> its newest main
        self.target.update(m.split("=", 1) for m in a.mains)
        if a.init_reader:
            self.target["reader"] = a.init_reader
        self.mains = list(dict.fromkeys([*self.target.values(), *a.pool]))
        self.exploiters = []
        self.log = RunLog(a.out, config=vars(a), game="full")

    def _populations(self):
        """--mains' names, else the ones <out>.pops names, else the reader alone (2026-12-20, Cale: a missing file used to mean both and trained steady nets on
        four new islands). Without the steady population its nets stay in the pool as opponents."""
        a = self.a
        if a.mains:
            return {m.split("=", 1)[0]: [] for m in a.mains}
        path, names = self._beside("pops"), ["reader"]
        if os.path.exists(path):
            names = open(path).read().split()
        known = {"steady": ["--feature-limit", str(STEADY_LIMIT)], "reader": []}
        return {p: flags for p, flags in known.items() if p in names}

    def _beside(self, suffix):
        """The settings file <out>.<suffix>."""
        return self.a.out.rstrip("/").rstrip(os.sep) + "." + suffix

    def stage(self, r, name):
        return os.path.join(self.a.out, f"r{r:02d}-{name}")

    # --- a round ----------------------------------------------------------------------------------------------
    def play_round(self, r):
        start, row = time.time(), {}
        for p in self.populations:
            self.train_exploiter(r, p, row)
        for k in range(1, self.a.league_exploiters + 1):
            self.train_league_exploiter(r, k, row)
        for p in self.populations:
            self.train_main(r, p, row)
        self.mains += [self.target[p] for p in self.populations]
        h2h = ""
        if "steady" in self.populations and "reader" in self.populations:
            row["reader_vs_steady"] = head_to_head(self.target["steady"], self.target["reader"], self.a.h2h_games, 9_000_000 + r * 10_000)
            h2h = f"reader vs steady head to head {row['reader_vs_steady']:.3f}  "
        row["round_seconds"] = time.time() - start
        self.log.log(r, **row)
        print(f"round {r}: {h2h}[{row['round_seconds'] / 60:.0f} min]", flush=True)

    def run_exploiter(self, start, pool, field, iters, out):
        """One exploiter stage; start: the flags that say which net it starts from."""
        a = self.a
        run([*start, *self.size, "--pool", *pool, *recipe_argv("exploiter"), "--field", *field, *options(lr=a.exploit_lr),
             "--iters", str(iters), "--games", str(a.games), "--eval-every", str(a.eval_every),
             "--eval-games", str(a.eval_games or 256), "--field-games", str(a.eval_games or 512)], out)

    # --- exploiters of one population -------------------------------------------------------------------------
    def train_exploiter(self, r, p, row):
        """Population p's exploiter: a fresh one from the main it attacks, or with --main-exploit-start the one that keeps training across rounds."""
        out = self.stage(r, f"{p}-exploiter")
        if self.a.main_exploit_start:
            self.train_main_exploiter(r, p, out, row)
        else:
            self.attack(p, ["--init", self.target[p]], out, row)
            self.exploiters.append(os.path.join(out, "last.pt"))
        best = row[f"{p}_exploit_best"]
        print(f"round {r}: exploiter vs {p} best {best:.3f}", flush=True)
        try:
            yomidb.record_exploit(self.a.out, r, p, best)
        except Exception as e:
            print(f"exploit result not stored: {e!r}", flush=True)

    def attack(self, p, start, out, row):
        """Trains an exploiter against population p's newest main. Returns its last eval's win rate against it."""
        self.run_exploiter(start, [self.target[p]], [f"target={self.target[p]}"], self.a.exploit_iters, out)
        wins = [x["vs_target"] for x in rows(out) if "vs_target" in x]
        row[f"{p}_exploit_best"] = max(wins)
        return wins[-1]

    def train_main_exploiter(self, r, p, out, row):
        """A chunk of population p's main exploiter (AlphaStar style). Its state between rounds is a row of the database's exploit_state table: cont (last.pt to
        continue from), chunks, iters, hist (win rates), snap and snaps (the last snapshot), since (first round), gen (exploiters before it)."""
        a, last, snapshot = self.a, os.path.join(out, "last.pt"), os.path.join(out, "snapshot.pt")
        key = yomidb.exploit_key(a.out, f"{p}-exploiter")
        state = yomidb.load_exploit(key)
        # 2026-12-21: a round that was cut off in its main stage starts over with its exploiter stage finished and already counted; counting the chunk again would look like a plateau
        counted = state.get("round") == r and os.path.exists(last)
        state, start = self.main_exploiter_start(r, p, state, counted, row)
        win = self.attack(p, start, out, row)
        if counted:
            if os.path.exists(snapshot):
                self.exploiters.append(snapshot)
            print(f"round {r}: main exploiter {p}: this chunk was counted before the round was cut off", flush=True)
            return

        gen, chunks, hist = state["gen"], state.get("chunks", 0) + 1, state.get("hist", []) + [win]
        iters = state.get("iters", state.get("chunks", 0) * 400) + a.exploit_iters   # a cycle's length in iterations (chunks were 400 iterations until 2026-12-15, then 500)
        row[f"{p}_exploit_last"], row[f"{p}_exploit_chunks"], row[f"{p}_exploit_iters"] = win, chunks, iters
        if a.exploit_rule == "variable":
            verdict = variable_verdict(a, hist, chunks, state, seed=f"{os.path.basename(a.out)}-{p}-{gen}")
        else:
            verdict = classic_verdict(a, hist, chunks)
        if verdict.keep:
            one_copy.link(last, snapshot)
            self.exploiters.append(snapshot)
        if verdict.reset:
            kept = {"cont": "", **NEW_RUN}
        else:   # it keeps its weights and what the rule judges them by: a plateau or decline is judged over the trailing chunks (2026-12-19)
            kept = {"cont": last, "chunks": chunks, "iters": iters, "hist": hist[-8:], "snap": verdict.snap,
                    "snaps": {} if verdict.snap_chunk is None else {SNAP_CHUNK: verdict.snap_chunk}}
        yomidb.save_exploit(key, {**kept, "since": state.get("since", r), "win_rate": win, "round": r, "gen": gen + 1 if verdict.done else gen})
        print(f"round {r}: main exploiter {p} chunk {chunks}, win rate against the main {win:.3f}: {self.describe(verdict)}", flush=True)

    def main_exploiter_start(self, r, p, state, counted, row):
        """Where the chunk starts: (the state, with its counters at zero if the exploiter starts over, and the trainer's flags)."""
        a = self.a
        saved, gen = state.get("cont", ""), state.get("gen", 0)
        cont = saved if saved and os.path.exists(saved) else ""
        if saved and not cont:   # 2026-12-16: the league split moved the folders
            print(f"round {r}: main exploiter {p}: {saved} is gone; starts from a fresh random net, counters reset", flush=True)
            state = {**state, **NEW_RUN, "snaps": state.get("snaps", {})}
            gen += 1
        if a.main_exploit_start == "elite" and cont and not counted and exploit_rule.stalled(state.get("hist", []), a.me_threshold):
            # 2026-12-21 (Cale): a random-start exploiter that slowed down short of the threshold gives way to a strong net
            print(f"round {r}: main exploiter {p} stalled at {state['hist'][-1]:.3f} after {state.get('chunks', 0)} chunks: restarts from a strong net", flush=True)
            state, cont = {**state, **NEW_RUN}, ""
            gen += 1
        start = cont or a.main_exploit_start
        if start == "elite":   # 2026-12-21 (Cale, island S): every reset starts from the next strong net of the elite list
            members = [m["path"] for m in json.load(open(a.elite_list))["members"]]
            start = exploit_rule.start_net(members, gen, [os.path.relpath(a.out), *a.group_own], self.target[p])
            row[f"{p}_exploit_start"] = start
            print(f"round {r}: main exploiter {p} number {gen + 1} starts from {start}", flush=True)
        flags = ["--init", start]
        if a.exploit_init == "random" and not cont:
            flags = random_start(1000 * gen + 100 * list(self.populations).index(p) + 11)
        return {**state, "gen": gen}, flags

    def describe(self, verdict):
        """A main exploiter's verdict in words, for the round's log."""
        a = self.a
        snapshot = f"snapshot added to the pool ({verdict.why})" if verdict.keep else f"not added to the pool ({verdict.why or 'too weak'})"
        if verdict.reset:
            onto = "a random net" if a.exploit_init == "random" else "the next strong net" if a.main_exploit_start == "elite" else "the outside start net"
            return f"{snapshot}, reset to {onto}"
        return snapshot + (", run over, keeps its weights for the next main" if verdict.done else ", keeps training")

    # --- league exploiters ------------------------------------------------------------------------------------
    def train_league_exploiter(self, r, k, row):
        """A chunk of league exploiter k (AlphaStar): it keeps training across rounds against the whole league (the latest main of every population, all earlier mains
        and the exploiters' snapshots). Only when its win rate against every population's latest main reaches --le-threshold does a snapshot of it join the
        pool, and it starts over."""
        a, out = self.a, self.stage(r, f"league-exploiter{k}")
        key = yomidb.exploit_key(a.out, f"league-exploiter{k}")
        state = yomidb.load_exploit(key)
        cont, gen = state.get("cont", ""), state.get("gen", 0)
        if cont and os.path.exists(cont):
            start = ["--init", cont]
        else:
            start = random_start(1000 * gen + 10 * (k - 1) + 22) if a.exploit_init == "random" else ["--init", a.init]
        self.run_exploiter(start, dict.fromkeys([*self.target.values(), *self.mains, *self.exploiters]), [f"{p}={self.target[p]}" for p in self.populations],
                           a.league_exploit_iters or a.exploit_iters, out)
        names = [f"vs_{p}" for p in self.populations]
        evals = [x for x in rows(out) if all(n in x for n in names)]
        worst = min(evals[-1][n] for n in names) if evals else 0.0
        passed = worst >= a.le_threshold
        last, snapshot = os.path.join(out, "last.pt"), os.path.join(out, "snapshot.pt")
        if passed:
            one_copy.link(last, snapshot)
            self.exploiters.append(snapshot)
        yomidb.save_exploit(key, {"cont": "" if passed else last, "win_rate": worst, "round": r, "gen": gen + 1 if passed else gen})
        row[f"league_exploiter{k}_worst_vs_mains"] = worst
        fate = f"snapshot added to the pool, reset to {'a random net' if a.exploit_init == 'random' else 'the start net'}" if passed else "keeps training"
        print(f"round {r}: league exploiter {k} chunk done, worst win rate against the populations' latest mains {worst:.3f}: {fate}", flush=True)

    # --- mains ------------------------------------------------------------------------------------------------
    def train_main(self, r, p, row):
        """Population p's main against the league: the mains of every population, all exploiters and the Hard AI."""
        a, out = self.a, self.stage(r, f"{p}-main")
        own = self.main_options(p)
        lr = ["--lr-sched", f"{a.lr_sched},{lr_stage(a.lr_file, out)}"] if a.lr_sched else []
        groups = options(group_mix=a.group_mix, elite_list=a.elite_list, group_picks=a.group_picks, group_exploiters=a.group_exploiters, group_own=a.group_own) if a.group_mix else []
        run(["--init", self.target[p], *self.size, *own, *self.magnet(p), *lr, "--ema", str(a.ema), "--gae-lambda", "0.95",
             "--league-frac", str(a.league_frac), "--league-uniform", str(a.league_uniform), "--hard-frac", str(a.hard_frac), *groups,
             "--char-opps", str(a.char_opps), "--char-blocks", str(a.char_blocks), "--eval-scale",
             "--pool", *dict.fromkeys([*self.mains, *(self.target[q] for q in self.populations), *self.exploiters]), "--field", *FIELD,
             "--iters", str(a.main_iters), "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games or 512)], out)
        if a.lr_sched:
            lr_stage(a.lr_file, out, done=max(x["step"] for x in rows(out)))
        if a.ema_publish and a.ema > 0:
            row.update(publish_ema(a, out, p, [*self.size, *own]))
        best = max((x for x in rows(out) if "field_mean" in x), key=lambda x: x["field_mean"])
        row[f"{p}_field_mean"], row[f"{p}_vs_hard"] = best["field_mean"], best["vs_hard"]
        self.target[p] = os.path.join(out, "best.pt")
        print(f"round {r}: {p} main best field mean {best['field_mean']:.3f}, vs Hard AI {best['vs_hard']:.3f}", flush=True)

    def main_options(self, p):
        """Population p's own trainer flags, plus <out>.<population>-args, e.g. data/full/twopop2.reader-args: --char-adapters (read each round, so they can change
        without restarting anything). A reader without the file gets the standard main recipe (2026-12-20, Cale: P, Q and R had none and trained with the oracle
        critic on and no dormant-unit checks)."""
        own, path = self.populations[p], self._beside(f"{p}-args")
        if os.path.exists(path):
            return own + open(path).read().split()
        return own + (["--no-critic", "--dormant-every", "50"] if p == "reader" else [])

    def magnet(self, p):
        """The net a main is pulled toward: its own population's last best when it is alone (fixed within the stage), the steady main for an --anchor reader, else its best so far."""
        if "steady" not in self.populations:
            return ["--magnet", self.target[p]]
        if self.a.anchor and p == "reader":
            return ["--magnet", self.target["steady"]]
        return ["--magnet-best"]


def random_start(seed):
    """Trainer flags for a freshly initialised net with a seed of its own."""
    return ["--layernorm", "--init-seed", str(seed)]


def main():
    a = parse()
    TRAINER_EXTRA.extend(every_stage_options(a))
    os.environ.setdefault("YOMI_EXE", "auto")   # the published engine (data/engine/current.txt), followed as it changes
    os.makedirs(a.out, exist_ok=True)
    league = League(a)
    for r in range(a.first_round, a.first_round + a.rounds):
        league.play_round(r)


if __name__ == "__main__":
    main()
