"""Full-game self-play trainer: PPO-clipped policy gradient with KL to a periodically refreshed magnet (the same
recipe as python/mini_selfplay.py), on games played through the GPU hub (hub.py, --hub required). Play and update
overlap: while iteration N's update runs, iteration N+1's games are already being played with the weights from
before that update. The recorded log-probabilities are the playing policy's, so PPO's ratio corrects for the
one-update lag. Eval iterations do not overlap (the hub plays one call at a time).

Every iteration plays --games self-play games (balanced over character pairs, gems and seats), then updates.
Every --eval-every iterations it plays the built-in Hard AI (and any --field) from both seats and logs the win rate.
(Until 2026-12-06 there was also python/full_selfplay.py, the same recipe without overlap and with games on the
Python bridge; see git history.)

Trainer.run() is the loop. What it orders lives in modules of its own:

  stream_config.py  the command line          nets.py        the network
  match_plan.py     which games are played    ppo_update.py  the update
  hub_eval.py       the eval matches          aux_losses.py  the hand guesser's loss
  game_pause.py     waiting for games         plasticity.py  dormant units, ReDo, shrink and perturb
  loop_rule.py      when a stage of the alternating loop has trained enough

  python python/full_stream.py --hub --iters 20 --games 1024 --out data/full/sp-smoke
"""
import copy, json, os, queue, sys, threading, time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddspan   # Datadog APM spans (off unless data/full/DDTRACE exists)
import capture_lock
import hub as gpu_hub
import loop_rule
import one_pass
import match_plan
import stream_config
from aux_losses import AuxSum, BeliefAux
from game_pause import wait_while_gaming
from nets import Net, is_ln, load_net, load_sd, net_kwargs, save_weights, widen_ln
from plasticity import Dormancy, redo, shrink_perturb
from cpu_share import CpuShare
from ppo_update import Ema, GradNoise, autocast, free_cache, gae, GaeRows, pick_device, ppo_update, refresh_magnet, set_precision, sync
from runlog import RunLog, games_summary


def check_opp_char(a):
    if a.opp_char is not None and (a.league_frac > 0 or a.group_mix or a.hard_frac > 0 or a.pool_frac < 1):
        raise SystemExit("--opp-char: only with --pool-frac 1 and no league, group mix or Hard AI games")


def iteration_tags(games, paused, timing, row):
    """The numbers of an iteration for its span. The row wins where it has a name too: after a pause it holds paused_s (as keyword arguments that was an error, which stopped D r53)."""
    return {"games": games, "paused_s": paused, "t_play": timing.get("t_play"), "t_wait": timing.get("t_wait"),
            **{k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}


class Crew:
    """Threads that are used again: run(fn) calls fn on one that is idle, or on a new one. A new thread for every iteration's games left seven more behind each time: the first torch operation
    on the CPU gives a thread helpers of its own (OpenMP), and those never end (9,000 after 1,800 iterations in one process, 3 MB of committed memory an iteration; 2026-12-31)."""

    def __init__(self): self._tasks, self._lock, self._idle = queue.SimpleQueue(), threading.Lock(), 0

    def run(self, fn):
        with self._lock:
            new = self._idle == 0; self._idle -= not new
        self._tasks.put(fn)
        if new: threading.Thread(target=self._work, daemon=True, name="games").start()

    def _work(self):
        while True:
            fn = self._tasks.get(); fn(); fn = None   # nothing of the last games is held while it waits
            with self._lock: self._idle += 1


crew = Crew()


class GamesInFlight:
    """One iteration's games, being played on a thread. play() returns what wait() hands back.

    ahead (YOMI_DECODE_AHEAD=1, 2026-12-30, speed): games that are done before anyone waits for them get their rows decoded on the thread right away, while the update before still runs. An
    exploiter's games end 0.1 to 0.2 s before its update does; a main waits for its games, so there nothing changes."""

    def __init__(self, groups, worker_group, play, ahead=False):
        self.groups, self.worker_group, self.ahead = groups, worker_group, ahead
        self._play, self._result, self._error = play, None, None
        self._played, self._turn, self._waited = threading.Event(), threading.Lock(), False
        crew.run(self._run)

    def _run(self):
        try:
            self._result = self._play()
            if self.ahead and callable(self._result[1]):
                with self._turn:
                    rows = None if self._waited else RowsAhead(self._result[1])
                    if rows is not None:
                        self._result = (self._result[0], rows, *self._result[2:])
                self._played.set()
                if rows is not None:
                    rows.decode()
        except BaseException as e:   # re-raised on the main thread
            self._error = e
        finally:
            self._played.set()

    def wait(self):
        with self._turn:
            self._waited = True
        self._played.wait()
        if self._error is not None:
            raise self._error
        return self._result


class RowsAhead:
    """Rows that one thread decodes (decode) and another takes (a call), whichever comes first. (A GPU stream of their own made the iteration no shorter, job 1237c.)"""

    def __init__(self, rows):
        self._rows, self._out, self._error, self._done = rows, None, None, threading.Event()

    def decode(self):
        try:
            with capture_lock.held():   # it allocates GPU memory while the update may record its step
                self._out = self._rows()
        except BaseException as e:
            self._error = e
        finally:
            self._done.set()

    def __call__(self):
        self._done.wait()
        if self._error is not None:
            raise self._error
        out, self._out = self._out, None   # the caller's alone, so that its rows.clear() frees them
        return out


def winners(results, key):
    """The winner of each row's game (key: spec * 1,000,000 + game), -1 for a game without one or without a result."""
    k = np.array([r["worker"] * 1_000_000 + r["game"] for r in results], np.int64); w = np.array([r["winner"] for r in results], np.int64)
    if len(k) == 0:
        return np.full(len(key), -1, np.int64)
    order = np.argsort(k, kind="stable"); k, w = k[order], w[order]
    at = np.searchsorted(k, key, side="right") - 1   # the last of equal keys, as a dict would keep
    return np.where(k[at] == key, w[at], -1)


@dataclass
class Played:
    """One iteration's finished games."""
    results: list          # a dict per game (hub.RESULT_FIELDS), with its "label"
    rows: object           # the learner's decisions (hub.decode_rows, or hub.RowsLater that the update decodes); the update empties it
    timing: dict           # t_play: seconds of play; t_wait: seconds the trainer waited for it
    hub_profile: dict
    labels: dict = field(default_factory=dict)   # games per label
    wins: dict = field(default_factory=dict)     # the learner's wins per opponent
    games: dict = field(default_factory=dict)    # games per opponent


class PartTimer:
    """Where the update's seconds go, with YOMI_UPD_TRACE=1 (it synchronizes the GPU after each part, so it also slows the update a little)."""

    def __init__(self, dev):
        self.dev, self.on = dev, os.environ.get("YOMI_UPD_TRACE") == "1"
        self.seconds, self.last = {}, time.time()

    def done(self, name):
        if self.on:
            sync(self.dev)
            now = time.time()
            self.seconds[name] = round(now - self.last, 3)
            self.last = now


class Trainer:
    """One run of the trainer, in phases: __init__ (setup), evaluate, plan and start_play (the games), set_lr,
    take_games (one iteration's results), update (PPO and the weight-space extras), eval_checkpoint, log_iteration.
    run() and iteration() order them, overlapping each update with the next iteration's games."""

    # --- setup ------------------------------------------------------------------------------------------------
    def __init__(self, a):
        self.a = a
        torch.manual_seed(a.seed if a.init_seed is None else a.init_seed)   # the random initial weights (--init-seed) apart from the games' seed
        self._setup_opponents()
        self.dev = pick_device()
        set_precision(a.precision)
        self.ac = autocast(self.dev, a.precision)   # the update's autocast: --precision bf16 everywhere; bf16-critic for the critic's passes only
        os.makedirs(a.out, exist_ok=True)
        self.log = RunLog(a.out, config=vars(a), game="full")   # the config row is the namespace as parsed

        if not a.hub:
            raise SystemExit("full_stream.py plays through the hub: pass --hub")
        check_opp_char(a)
        self.hub = gpu_hub.Hub(workdir=os.path.join(a.out, "_hub"), inproc=True, watchdog=600)
        self.NF, self.NA = self.hub.F, self.hub.A   # the encoder's feature and action counts
        self._setup_nets()
        self.ema = Ema(self.net, a.ema) if a.ema > 0 else None

        self.pool = ([a.init] if a.init and not a.pool_only else []) + list(a.pool)
        self.rng = np.random.default_rng(a.seed)
        self.best, self.since_best = -1.0, 0   # the best eval score, and evals since
        self.wr = {}           # opponent -> recent win rate of the learner (EMA over training games and evals)
        self.last_rate = {}    # eval matchup name -> last eval win rate
        self.recent, self.stop_hist, self.stop_why = loop_rule.Recent(), [], None   # --stop-main, --stop-exploiter
        self.paused = 0.0      # seconds waited for games on this PC since the last logged iteration
        print(f"features {self.NF}, actions {self.NA}, device {self.dev}, out {a.out}", flush=True)

    def _setup_opponents(self):
        """The opponent lists that come from flags: eval field, elite group, forced characters, fixed league weights."""
        a, key = self.a, match_plan.net_key
        self.field = []   # (name, agent or checkpoint)
        for entry in a.field or []:
            name, _, path = entry.partition("=")
            self.field.append((name, path or name))
        self.elite = set()
        if a.group_mix and a.elite_list and os.path.exists(a.elite_list):
            with open(a.elite_list) as f:
                self.elite = {key(m["path"]) for m in json.load(f)["members"]}
        self.own_chars = {key(net): int(char) for net, char in (x.rsplit("=", 1) for x in a.own_chars)}
        if a.focus_weights and len(a.focus_weights) != len(a.focus):
            raise SystemExit("--focus-weights: one for each net of --focus")
        self.focus = dict(zip(map(key, a.focus), a.focus_weights or [1] * len(a.focus)))
        if self.focus and not a.group_mix:
            raise SystemExit("--focus: only with --group-mix")
        if self.own_chars and not a.group_mix:
            raise SystemExit("--own-chars: only with --group-mix")
        self.fixed_weights = None
        if a.league_weights:
            with open(a.league_weights) as f:
                self.fixed_weights = {key(net): float(w) for net, w in json.load(f).items()}

    def _setup_nets(self):
        """Policy (from --init, plus adapters/act head), magnet, belief head, optimizer, oracle critic. The order of
        the random initializations (policy, guesser head, cf heads, critic) is the seeded run's."""
        a, dev = self.a, self.dev
        init_sd = self._init_weights()
        shape = self._policy_shape(init_sd)
        self.net = net = Net(self.NF, self.NA, **shape).to(dev)
        if init_sd is not None:
            missing, unexpected = net.load_state_dict(init_sd, strict=False)
            if unexpected or any(not k.startswith(("act.", "ad.")) for k in missing):
                raise SystemExit(f"--init does not fit: missing {missing}, unexpected {unexpected}")
        self.magnet = copy.deepcopy(net).eval()   # before the auxiliary heads, which it does not need
        if a.magnet:
            self.magnet = load_net(a.magnet, self.NF, self.NA, dev)
        if a.magnet or a.magnet_best:
            a.magnet_every = 0
        self._setup_aux_heads()
        if a.adapters_only:
            if not hasattr(net, "ad"):
                sys.exit("--adapters-only needs adapters (--char-adapters)")
            for name, p in net.named_parameters():
                p.requires_grad_(name.startswith("ad."))
        self.opt = self._adam([p for p in net.parameters() if p.requires_grad])
        self.critic = self.opt_c = None
        if a.oracle_from:
            a.feature_limit = min(a.feature_limit or a.oracle_from, a.oracle_from)
            if not a.no_critic:
                self.critic = self._oracle_critic(shape)
                self.opt_c = self._adam(self.critic.parameters())

    def _adam(self, params):
        return torch.optim.Adam(params, lr=self.a.lr, fused=self.dev.type == "cuda")   # fused: one kernel per step (2026-12-15, speed)

    def _init_weights(self):
        """--init's weights (widened by --widen-to), or None."""
        a = self.a
        sd = load_sd(a.init, self.NF, self.dev) if a.init else None
        if not a.widen_to:
            return sd
        if sd is None or not is_ln(sd):
            raise SystemExit("--widen-to needs a LayerNorm --init net")
        return widen_ln(sd, a.widen_to)

    def _policy_shape(self, init_sd):
        """Net's arguments for the policy: the flags', except what --init's weights fix."""
        a = self.a
        shape = dict(hidden=a.hidden, layers=a.layers, ad=False, groups=None)
        if init_sd is not None:
            stored = net_kwargs(init_sd)
            if "ln_groups" in init_sd:   # a widened net keeps its width and groups
                shape.update(stored)
            shape["ad"] = stored["ad"]
        if a.char_adapters and not shape["ad"]:
            rank = [int(v) for v in str(a.adapter_rank).split(",")]   # RC or RC,RG; --adapter-gem-rank overrides RG
            gem_rank = a.adapter_gem_rank if a.adapter_gem_rank is not None else rank[1] if len(rank) > 1 else 4
            shape["ad"] = {"rc": rank[0], "rg": gem_rank, "first": a.adapter_first}
        shape.update(act=a.act_head, ln=a.layernorm or (init_sd is not None and is_ln(init_sd)))
        return shape

    def _setup_aux_heads(self):
        """--belief-aux: a hand guesser trained with the policy, on its hidden layer. --cf-aux: heads on counterfactual rollout outcomes."""
        a, net, dev = self.a, self.net, self.dev
        self.bel_cols = self.bel_stats = self.cfaux = None
        if a.belief_aux:
            if not a.oracle_from:
                sys.exit("--belief-aux needs --oracle-from (the hidden hand is the target)")
            from belief import NR, opener_cols
            net.bel = nn.Linear(net.pi.in_features, NR).to(dev)
            nn.init.zeros_(net.bel.weight)
            nn.init.zeros_(net.bel.bias)
            self.bel_cols = opener_cols()
            self.bel_stats = [0.0, 0.0, 0.0]   # this iteration, see BeliefAux
        if a.cf_aux:
            import cf_aux
            which = [w for w in a.cf_aux.split(",") if w]
            cf_aux.make_heads(net, which)
            net.cf.to(dev)
            self.cfaux = cf_aux.CFAux([p for p in a.cf_data.split(",") if p], which, a.cf_weight, self.NF, self.NA, dev, distill=a.cf_distill)

    def _oracle_critic(self, shape):
        """A net built like the policy (adapters too) that also sees the hidden information; it starts from --init's own value head."""
        critic = Net(self.NF, self.NA, **dict(shape, act=False)).to(self.dev)
        if self.a.init:
            keys = critic.load_state_dict(load_sd(self.a.init, self.NF, self.dev), strict=False)
            bad = [k for k in keys.missing_keys + keys.unexpected_keys if not k.startswith(("ad.", "act."))]
            if bad:
                sys.exit(f"critic init: mismatched keys {bad}")
        return critic

    # --- checkpoints ------------------------------------------------------------------------------------------
    def save_policy(self, path, sd=None):
        """The policy as a public-input net: without the (zero, unused) oracle columns and the auxiliary heads.
        The hand guesser goes to its own file (python/belief.py BeliefNet layout, for YOMI_BELIEF)."""
        a = self.a
        sd = self.net.state_dict() if sd is None else sd
        if a.belief_aux:
            guesser = {k: v for k, v in sd.items() if k.startswith("body.")}
            guesser["body.0.weight"] = guesser["body.0.weight"][:, :a.oracle_from]
            guesser["out.weight"], guesser["out.bias"] = sd["bel.weight"], sd["bel.bias"]
            save_weights(guesser, path[:-3] + ".belief.bin")
        sd = {k: v for k, v in sd.items() if not k.startswith(("bel.", "cf."))}
        if a.oracle_from:
            sd["body.0.weight"] = sd["body.0.weight"][:, :a.oracle_from].clone()
        torch.save(sd, path + ".tmp"); os.replace(path + ".tmp", path)   # a new file, never into the old one: it may be linked to another name (one_copy.py)

    def save_ema(self, it=None):
        """ema.pt always; at an eval also ema-<it>.pt beside net-<it>.pt, where arm.sh scores (and deletes) them: PANEL_CKPTS are multiples of 500."""
        if self.ema is None:
            return
        sd = self.ema.state_dict()
        self.save_policy(os.path.join(self.a.out, "ema.pt"), sd)
        if it is not None and it % 500 == 0:
            self.save_policy(os.path.join(self.a.out, f"ema-{it:05d}.pt"), sd)

    # --- --resume ---------------------------------------------------------------------------------------------
    STATE = ("best", "since_best", "wr", "last_rate", "stop_hist", "pool", "bel_stats")   # plain values
    STATE_DICTS = ("net", "opt", "magnet", "critic", "opt_c")

    def save_state(self, it):
        """Everything iteration it + 1 needs, written after iteration it's eval, before the next games start."""
        s = {"it": it, "plain": {k: getattr(self, k) for k in self.STATE}, "recent": self.recent.d, "rng": self.rng.bit_generator.state,
             "torch_rng": torch.get_rng_state(), "ema": self.ema.sd if self.ema is not None else None}
        for name in self.STATE_DICTS:
            part = getattr(self, name)
            s[name] = part.state_dict() if part is not None else None
        if self.dev.type in ("cuda", "mps"):
            s["dev_rng"] = getattr(torch, self.dev.type).get_rng_state()
        path = os.path.join(self.a.out, "state.pt")
        torch.save(s, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_state(self):
        """The iteration state.pt was written after, with everything restored; 0 without one."""
        path = os.path.join(self.a.out, "state.pt")
        if not os.path.exists(path):
            return 0
        s = torch.load(path, map_location="cpu", weights_only=False)   # our own file
        for k, v in s["plain"].items():
            setattr(self, k, v)
        self.recent.d = s["recent"]
        self.rng.bit_generator.state = s["rng"]
        for name in self.STATE_DICTS:
            if s[name] is not None:
                getattr(self, name).load_state_dict(s[name])
        if s["ema"] is not None:
            self.ema.sd = {k: v.to(self.dev) for k, v in s["ema"].items()}
        torch.set_rng_state(s["torch_rng"])
        if "dev_rng" in s and self.dev.type in ("cuda", "mps"):
            getattr(torch, self.dev.type).set_rng_state(s["dev_rng"])
        print(f"resumed after iteration {s['it']}", flush=True)
        return s["it"]

    # --- eval -------------------------------------------------------------------------------------------------
    def evaluate(self, it):
        """Hard AI and the whole field, both seats, in one mixed run (same seeds as one run per matchup)."""
        from hub_eval import plan as plan_matches   # one way to share workers and seeds, as the evaluation scripts
        a = self.a

        def games(name, n):
            if not a.eval_scale or name not in self.last_rate:
                return n
            return max(16, int(round(n * min(1.0, max(0.25, 2 * (1 - self.last_rate[name]))))))
        # (opponent, the learner's seat, games, first seed, engine options): both seats of the Hard AI, then of each field opponent
        matches = [("builtin", seat, games("hard", a.eval_games), 1_000_000 + it * 10_000, "") for seat in (0, 1)]
        matches += [(opponent, seat, games(name, a.field_games), 2_000_000 + it * 10_000, match_plan.character_option(1 - seat, a.opp_char))
                    for name, opponent in self.field for seat in (0, 1)]
        specs, seats, nets, match_of = plan_matches(matches, a.workers, a.hard_cost, is_net=lambda o: o.endswith(".pt"))
        self.net.eval()
        results, _ = self.hub.play(self.net, specs, seats, nets, k=a.k, record=False, feature_limit=a.feature_limit,
                                   seed=a.seed * 1_000_003 + it * 2 + 1)
        self.net.train()
        won, played = np.zeros(len(matches)), np.zeros(len(matches))
        for r in results:
            m = match_of[r["worker"]]
            played[m] += 1
            won[m] += r["winner"] == matches[m][1]
        by_seat = (won / np.maximum(played, 1)).reshape(-1, 2)   # opponents x seats
        rates = {name: float(p0 + p1) / 2 for name, (p0, p1) in zip(["hard", *(name for name, _ in self.field)], by_seat)}
        self.last_rate.update(rates)
        self.note("builtin", rates["hard"])
        for name, opponent in self.field:
            if opponent.endswith(".pt"):
                self.note(opponent, rates[name])
        out = {"vs_hard_p0": float(by_seat[0, 0]), "vs_hard_p1": float(by_seat[0, 1]), "vs_hard": rates["hard"], "eval_games": int(played.sum())}
        if self.field:
            out.update({f"vs_{name}": rates[name] for name, _ in self.field})
            out["field_mean"] = float(np.mean(list(rates.values())))
            out["field_min"] = float(min(rates.values()))
            out["field_worst"] = min(rates, key=rates.get)
        return out

    def note(self, opponent, rate, w=0.3):
        """Moves the learner's running win rate against an opponent toward a new measurement."""
        self.wr[opponent] = rate if opponent not in self.wr else (1 - w) * self.wr[opponent] + w * rate

    def eval_text(self, ev):
        text = f"vs Hard AI {ev['vs_hard']:.3f} (P0 {ev['vs_hard_p0']:.3f}, P1 {ev['vs_hard_p1']:.3f})"
        return text + (f", field mean {ev['field_mean']:.3f}, worst {ev['field_min']:.3f} ({ev['field_worst']})" if self.field else "")

    # --- play -------------------------------------------------------------------------------------------------
    def plan(self, it):
        """Iteration it's games: (the GameGroups, hub specs, group index per spec)."""
        a, pool = self.a, self.pool
        if a.group_mix:
            groups = match_plan.mixed_games(a, pool, self.group_of, self.wr, self.rng, self.own_chars, self.focus)
        elif a.league_frac > 0:
            opponents = match_plan.league(pool)
            skill = self.char_skill(opponents) if a.char_opps > 0 else None
            groups = match_plan.league_games(a, opponents, self.wr, self.rng, self.fixed_weights, skill)
        else:
            groups = match_plan.pool_games(a, pool, self.rng)
        groups = [g for g in groups if g.games > 0]
        # deals (characters, gems, shuffles) come from game seeds: fresh every iteration, and a different
        # sequence for each --seed (seed 0, the league's, keeps the original 1, 2, 3, ...)
        specs, worker_group = match_plan.assign_workers(groups, a.workers, first_seed=1 + it * a.games + a.seed * 100_000_000)
        return groups, specs, worker_group

    def group_of(self, net):
        """The --group-mix group of a pool net: elite (in the elite list), snap (an exploiter snapshot), recent (the rest of this island's own nets: its mains and this stage's
        checkpoints), or None (other islands' nets that are not elite, base nets: they get no games of their own)."""
        a, key = self.a, match_plan.net_key(net)
        if key in self.elite:
            return "elite"
        if os.path.basename(net).startswith("snapshot") or (a.group_exploiters and "exploiter" in os.path.basename(os.path.dirname(key))):
            return "snap"
        own = [os.path.dirname(a.out.rstrip("/\\")), *a.group_own]
        return "recent" if key.startswith(tuple(match_plan.net_key(d) + os.sep for d in own)) else None

    def char_skill(self, league):
        """charskill.Skill of the league entries (cached per league), or None when the deal lists or the per-character panel data are missing."""
        key = tuple(league)
        if getattr(self, "_skill_key", None) != key:
            self._skill_key, self._skill = key, None
            try:
                import charskill, deal
                lists = deal.lists()
                table = charskill.table(league, lists["chars"], lists["gems"]) if lists else {}
                if len(table) >= 3:
                    self._skill = charskill.Skill(league, table, lists["chars"], lists["gems"])
                print(f"char-opps: skill for {len(table)} of {len(league)} league nets", flush=True)
            except Exception as e:
                print(f"char-opps: off ({e!r})", flush=True)
        return self._skill

    def start_play(self, it):
        """Waits while a game is running on this PC, then starts iteration it's games, played with a frozen copy of the current weights."""
        self.wait_for_quiet()
        a = self.a
        groups, specs, worker_group = self.plan(it)
        played = [groups[g] for g in worker_group]   # the group of each spec
        jobs = [spec + self.job_options(group) for spec, group in zip(specs, played)]
        seats = [-1 if g.learner_seat is None else g.learner_seat for g in played]
        weights = self.frozen or self.freeze()
        self.frozen = None

        def play():
            start = time.time()
            results, rows = self.hub.play(self.play_net, jobs, seats, [g.opponent for g in played],
                                          k=a.k, record=True, feature_limit=a.feature_limit,
                                          **({"record_limit": 0} if a.oracle_from else {}),
                                          seed=a.seed * 1_000_003 + it * 2, dense=False,
                                          weights=weights, rows_later=self.sooner, rows_behind=self.behind)
            return results, rows, time.time() - start, self.hub.prof
        return GamesInFlight(groups, worker_group, play, ahead=self.sooner and os.environ.get("YOMI_DECODE_AHEAD") == "1")

    def freeze(self):
        """Copies the current weights and hands them to the hub, for the next start_play."""
        self.play_net.load_state_dict(self.net.state_dict())
        return self.hub.put_weights(self.play_net)

    def job_options(self, group):
        """What a hub spec carries after its first seed: (--aug-frac, --aug-turns) for self-play, then the group's engine options; () for neither."""
        a = self.a
        augment = (a.aug_frac, a.aug_turns) if a.aug_frac > 0 and group.label == match_plan.SELF_PLAY else ()
        if group.options:
            return (augment or (0.0, 0)) + (group.options,)
        return augment

    def take_games(self, pending):
        """Waits for a start_play and tallies its games (Played). The results also update the win-rate estimates the
        league weights come from."""
        start = time.time()
        results, rows, t_play, profile = pending.wait()
        out = Played(results, rows, {"t_play": t_play, "t_wait": time.time() - start}, profile)
        for r in results:
            group = pending.groups[pending.worker_group[r["worker"]]]
            r["label"] = group.label
            out.labels[group.label] = out.labels.get(group.label, 0) + 1
            if group.learner_seat is not None:
                o = group.opponent or "builtin"
                out.games[o] = out.games.get(o, 0) + 1
                out.wins[o] = out.wins.get(o, 0) + (r["winner"] == group.learner_seat)
        for o, n in out.games.items():
            self.note(o, out.wins[o] / n, w=min(0.5, n / 400))
            self.recent.add(o, out.wins[o], n)
        return out

    # --- update -----------------------------------------------------------------------------------------------
    def set_lr(self, it):
        a, lr = self.a, None
        if a.lr_final is not None:   # overrides --lr-sched when both are given
            lr = a.lr + (it - 1) / max(1, a.iters - 1) * (a.lr_final - a.lr)
        elif a.lr_sched:
            start, end, over, n0 = (float(x) for x in a.lr_sched.split(","))
            lr = start + min(1.0, (n0 + it - 1) / over) * (end - start)
        if lr is not None:
            for opt in (self.opt, self.opt_c):
                for group in opt.param_groups if opt is not None else []:
                    group["lr"] = lr

    def update(self, it, played):
        """PPO on iteration it's rows, then the EMA, magnet refresh, shrink-and-perturb and ReDo.
        Returns the iteration's log row and progress message (the eval adds to both)."""
        a, net = self.a, self.net
        start, parts = time.time(), PartTimer(self.dev)
        redo_now = bool(a.redo_every) and it % a.redo_every == 0
        dormancy = Dormancy(net) if redo_now or (a.dormant_every and (it == 1 or it % a.dormant_every == 0)) else None
        self.watching = dormancy is not None   # its hook sees no steps that a graph replays
        decisions, stats = self.ppo(it, played, parts)
        free_cache(self.dev)   # hand this iteration's freed blocks back, so the GPU peak isn't held between updates
        if self.ema is not None:
            self.ema.update(net)
        if a.magnet_every and it % a.magnet_every == 0:
            refresh_magnet(self.magnet, net)
        if a.sp_every and it % a.sp_every == 0 and it < a.iters:   # never perturb the final net
            shrink_perturb(net, a.sp_shrink, a.sp_noise)   # after the EMA and magnet updates; the next games use it

        row, msg = self.describe(it, played, decisions, stats)
        if self.cfaux is not None:
            msg += self.report_cf_heads(row)
        if self.bel_cols is not None:
            msg += self.report_guesser(row)
        row["wait_seconds"] = played.timing["t_wait"]
        if dormancy is not None:
            dormant = dormancy.result()
            row.update(dormant)
            msg += ", dormant " + "/".join(f"{dormant[k]:.1%}" for k in sorted(dormant) if k.startswith("dormant_")) + f", |w| {dormant['weight_norm']:.0f}"
        if redo_now:   # the policy is unchanged by the reset, so games already in flight are unaffected
            row["redo_units"] = redo(net, self.opt, dormancy.scores, a.redo_tau, xs=dormancy.last_xs if a.redo_init == "active" else None, max_frac=a.redo_max_frac)
            msg += f", ReDo reset {row['redo_units']}"
        row.update({k: v for k, v in stats.items() if k.startswith("gns_")})
        if a.gns:
            msg += f", noise scale pg {stats.get('gns_pg_B', float('nan')):,.0f} all {stats.get('gns_all_B', float('nan')):,.0f}"
        row["update_seconds"] = time.time() - start
        parts.done("post")
        if parts.on:
            row["update_parts"] = parts.seconds
        return row, msg

    def ppo(self, it, played, parts):
        """The PPO update on the played rows: (decisions, ppo_update's stats). The rows' tensors live only in here, so
        returning frees them."""
        a, net, dev, critic, nf = self.a, self.net, self.dev, self.critic, self.NF
        rows = played.rows() if callable(played.rows) else played.rows   # YOMI_START_SOONER: decoded here and not when they arrive, so that the next games have started (iteration)
        key, actor = rows["key"], rows["actor"]
        winner = winners(played.results, key)
        lost = (winner == 0) | (winner == 1) | (a.cap_loss & (winner == -1))   # by whoever is not the winner; --cap-loss: no winner (move cap) = a loss for both
        returns = np.where(winner == actor, 1.0, np.where(lost, -1.0, 0.0)).astype(np.float32)
        # Features stay sparse on the GPU (float16 values) and each minibatch is made dense when used: the same
        # numbers as a dense float16 matrix, without gigabytes of it sitting on the GPU through the update.
        features, legal, actions, logp, values = rows["fs"], rows["m"], rows["a"], rows["lp"], rows["v"]
        if self.log.db is not None and self.log.db.on and self.log.db.stage:   # 2026-12-21: a sample of the combat boundaries for the resource ledger
            import ledger_log
            ledger_log.record(self.log.db.rel, it, key, actor, winner, features, nf, gpu_hub.densify, dev, later=True)
        rows.clear()
        n = len(returns)
        targets, advantages = torch.from_numpy(returns).to(dev), None
        parts.done("prep")
        on_gpu = GaeRows(key, actor, dev) if a.gae_lambda < 1 and n and dev.type == "cuda" else None
        aux, graph, used, magnet_logps = self.aux_loss(), self.graph if not self.watching else None, None, None
        if graph is not None and graph.live and n and os.environ.get("YOMI_ONE_PASS") == "1":   # the critic's, the magnet's and the guesser's passes together
            used = one_pass.used_columns(features, nf)
            valued, magnet_logps = one_pass.passes(features, legal, nf, used, magnet=self.magnet, critic=critic, aux=aux, ac=self.ac, hide=a.oracle_from, critic_rows=a.batch,
                                                   dtype=torch.bfloat16 if a.precision == "bf16" else torch.float32)
            values = values if critic is None else valued
        elif critic is not None:   # the oracle critic's values replace the ones recorded with the policy
            with torch.no_grad(), self.ac(critic=True):
                values = torch.cat([critic(gpu_hub.densify(features, torch.arange(b, min(b + a.batch, n), device=dev), nf),
                                           legal[b:min(b + a.batch, n)])[1] for b in range(0, n, a.batch)])
        parts.done("critic_prepass")
        if on_gpu is not None:
            advantages, targets = on_gpu(targets, values.float(), a.gae_lambda)
        elif a.gae_lambda < 1:
            adv, tgt = gae(key, actor, returns, values.float().cpu().numpy(), a.gae_lambda)
            advantages, targets = torch.from_numpy(adv).to(dev), torch.from_numpy(tgt).to(dev)
        del values
        parts.done("gae")
        net.train()
        self.cpu.before_update(net)
        if self.graph is not None:
            self.graph.rows(features, legal, nf, used)
        stats = ppo_update(net, self.opt, self.magnet, n, lambda i: (gpu_hub.densify(features, i, nf), legal[i]), actions, logp, targets, advantages,
                           clip=a.clip, alpha=a.alpha, epochs=a.epochs, batch=a.batch, dev=dev, ac=self.ac,
                           critic=critic, opt_c=self.opt_c, hide_from=a.oracle_from, aux=aux,
                           grad_hook=self.mask_adapter_grads if a.adapter_keys in ("mine", "pair") and hasattr(net, "ad") else None,
                           gns=GradNoise() if a.gns else None,
                           graph=graph, magnet_logps=magnet_logps,
                           once=int(os.environ.get("YOMI_UPDATE_ONCE", "0")))   # rows a batch of the magnet's pass before the epochs (0: in every minibatch, as before)
        parts.done("ppo_update")
        return n, stats

    def step_graph(self):
        """The recorded step (python/graph_step.py) with YOMI_STEP_GRAPH=1 (critic: only in stages with a critic, the exploiters), or None where this stage's update is not the plain one it holds."""
        a = self.a
        asked, ahead = os.environ.get("YOMI_STEP_GRAPH"), os.environ.get("YOMI_STEPS_AHEAD") == "1"
        if asked not in ("1", "critic") or (asked == "critic" and self.critic is None) or self.dev.type not in ("cuda", "mps") or not int(os.environ.get("YOMI_UPDATE_ONCE", "0")):
            return None
        if self.cfaux is not None or a.gns or a.gae_lambda >= 1 or a.lr_final is not None or a.lr_sched or (a.adapter_keys in ("mine", "pair") and hasattr(self.net, "ad")):
            print("step graph: off, this stage's update is not the plain one", flush=True); return None
        if os.environ.get("YOMI_HUB_INPROC") == "1" and not capture_lock.shared():
            print("step graph: off, the hub in this process has no recording lock (an older engine)", flush=True); return None
        from graph_step import GraphStep
        return GraphStep(self.net, self.opt, batch=a.batch, clip=a.clip, alpha=a.alpha, value_coef=0.5, max_grad_norm=1.0, ac=self.ac, hide_from=a.oracle_from, dev=self.dev, critic=self.critic, opt_c=self.opt_c,
                         live=os.environ.get("YOMI_LIVE_COLUMNS") == "1", capture=self.dev.type == "cuda", ahead=ahead, cap=int(os.environ.get("YOMI_STEPS_CAP", "0")), xtype=torch.bfloat16 if ahead and a.precision == "bf16" else torch.float32)   # a Mac takes the same step without a recording, for the used columns (2026-12-30)

    def aux_loss(self):
        a = self.a
        guesser = BeliefAux(a.belief_aux, a.oracle_from, self.bel_cols, self.bel_stats) if self.bel_cols is not None else None
        if guesser is not None and self.cfaux is not None:
            return AuxSum([guesser, self.cfaux])   # the cf heads' forward pass runs after the guesser's loss (it overwrites net.last_h)
        return guesser or self.cfaux

    def mask_adapter_grads(self, net):
        """--adapter-keys: only my character's slots learn (mine), or also the opponent character's (pair). B starts at zero, so a column without gradient stays off."""
        keep = net.ad.nc * net.ad.rc * (2 if self.a.adapter_keys == "pair" else 1)
        for B in net.ad.B:
            B.grad[:, keep:] = 0

    # --- reporting an iteration -------------------------------------------------------------------------------
    def describe(self, it, played, decisions, stats):
        """The iteration's log row and progress message, before the optional parts add theirs."""
        results, t_play = played.results, played.timing["t_play"]
        by_label = {label: [r for r in results if r["label"] == label] for label in sorted({r["label"] for r in results})}
        row = {"decisions": decisions, "play_seconds": t_play, "decisions_per_s": decisions / t_play, "kl": stats["kl"], "entropy": stats["entropy"],
               "p0_win": float(np.mean([r["winner"] == 0 for r in by_label[match_plan.SELF_PLAY]])) if by_label.get(match_plan.SELF_PLAY) else float("nan"),   # an exploiter plays no self-play
               "draws": float(np.mean([r["winner"] not in (0, 1) for r in results])),
               "games": games_summary(results, match_plan.SELF_PLAY, decisions),
               # matchups by game type (self-play / past nets / Hard AI), for a pure self-play matchup chart: label -> "A|B": [games, wins of A, wins of B, draws]
               "matchups_by": {label: games_summary(rs)["matchups"] for label, rs in by_label.items()}}
        msg = f"iter {it}: {decisions:,} decisions in {t_play:.0f}s ({decisions / t_play:,.0f}/s), kl {row['kl']:.4f}, entropy {row['entropy']:.3f}"
        return row, msg

    def report_cf_heads(self, row):
        """The held-out quality of each --cf-aux head."""
        self.net.eval()
        report = self.cfaux.report(self.net)
        self.net.train()
        msg = ""
        for head, r in report.items():
            row[f"cf_{head}_r2"], row[f"cf_{head}_best"], row[f"cf_{head}_pol_best"] = r["r2"], r["head_best"], r["pol_best"]
            msg += f", cf {head}: held-out R2 {r['r2']:+.3f}, head picks the measured best {r['head_best']:.0%}, policy's best of the options is it {r['pol_best']:.0%} (n={r['n']})"
        return msg

    def report_guesser(self, row):
        """The hand guesser's share of nats saved against a uniform redraw; its sums start over."""
        loss, uniform_loss, cards = self.bel_stats
        if not cards > 0:
            return ""
        row["belief_gain"] = 1 - loss / uniform_loss
        self.bel_stats[:] = [0.0, 0.0, 0.0]
        return f", belief gain {row['belief_gain']:+.1%}"

    def log_iteration(self, it, row, msg, played):
        a = self.a
        row["games"]["agents"] = played.labels
        if self.paused:
            row["paused_s"] = self.paused
        row["hub"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in played.hub_profile.items()}
        if a.league_frac > 0 or a.group_mix:
            row["league_hard_share"] = played.labels.get(match_plan.HARD_AI, 0) / max(1, len(played.results))
            row["league_wr_hard"] = self.wr.get("builtin", float("nan"))
            # per opponent this iteration: [games, learner wins, learner's running win-rate estimate]
            short = lambda o: "hard" if o == "builtin" else os.path.relpath(o, "data/full").replace("\\", "/").removesuffix(".pt")
            row["league"] = {short(o): [n, played.wins[o], round(self.wr.get(o, float("nan")), 4)] for o, n in played.games.items()}
        self.log.log(it, **row)
        print(msg + f"  [{time.time() - self.t0:.0f}s]", flush=True)

    # --- evals during the run ---------------------------------------------------------------------------------
    def first_eval(self):
        ev = self.evaluate(0)
        self.log.log(0, **ev)
        self.best = ev.get("field_mean", ev["vs_hard"])
        self.save_policy(os.path.join(self.a.out, "best.pt"))
        print("iter 0: win rate " + self.eval_text(ev), flush=True)
        if self.a.stop_exploiter:
            self.stop_hist.append((0, ev[f"vs_{self.field[0][0]}"]))

    def eval_checkpoint(self, it, row, msg):
        """An eval iteration: score, save net-<it>.pt (and best.pt on a new best), grow the pool. Returns the message
        and whether --patience says to stop."""
        a = self.a
        ev = self.evaluate(it)
        row.update(ev)
        msg += ", " + self.eval_text(ev)
        checkpoint = os.path.join(a.out, f"net-{it:05d}.pt")
        self.save_policy(checkpoint)
        self.save_ema(it)
        if not a.pool_fixed:
            self.pool.append(checkpoint)
        score = ev.get("field_mean", ev["vs_hard"])
        if score > self.best:
            self.best, self.since_best = score, 0
            self.save_policy(os.path.join(a.out, "best.pt"))
            if a.magnet_best:
                refresh_magnet(self.magnet, self.net)
            return msg + " (best)", False
        self.since_best += 1
        return msg, a.patience > 0 and self.since_best >= a.patience and it >= a.min_iters

    def loop_stop(self, it, row):
        """--stop-main, --stop-exploiter: why this stage has trained enough ("goal", "stuck") or None; the numbers go into the logged row."""
        a = self.a
        if a.stop_main:
            rates = {o: self.recent.rate(o) for o in dict.fromkeys(self.pool) if self.group_of(o) == "snap"}
            why, value = loop_rule.main_verdict(it, rates, self.stop_hist, a.stop_main)
            if value is not None:
                self.stop_hist.append((it, value))
                row["loop_value"], row["loop_worst"] = round(value, 4), round(min(rates.values()), 4)
            row["loop_open"] = sum(r is None or r < a.stop_main for r in rates.values())   # exploiters it does not hold yet
            return why
        target = f"vs_{self.field[0][0]}"
        if target in row:
            self.stop_hist.append((it, row[target]))
            return loop_rule.exploiter_verdict(it, self.stop_hist, a.stop_exploiter)
        return None

    # --- the loop ---------------------------------------------------------------------------------------------
    def wait_for_quiet(self):
        """Waits for a game on this PC to end (not with --no-pause); the seconds are logged with the iteration."""
        if not self.a.no_pause:
            self.paused += wait_while_gaming(self.a.pause_procs)

    def run(self):
        a = self.a
        self.t0 = time.time()
        if a.resume and self.log.db is not None and self.log.db.on:
            raise SystemExit("--resume is for runs outside the run database (a restarted stage there starts from scratch)")
        self.wait_for_quiet()
        self.paused = 0.0   # a wait before the first eval is not an iteration's
        done = self.load_state() if a.resume else 0
        if not done:
            self.first_eval()
        self.play_net = copy.deepcopy(self.net).eval()   # the weights the games in flight are played with
        self.frozen = None   # the next games' weights, handed to the hub already (freeze)
        self.sooner = os.environ.get("YOMI_START_SOONER") == "1"   # the next games start before this iteration's rows are decoded
        self.behind = self.sooner and os.environ.get("YOMI_ROWS_BEHIND") == "1"   # and before the hub has written them out
        self.cpu = CpuShare(self.hub.p.pid)
        self.graph = self.step_graph()

        pending = self.start_play(done + 1) if done < a.iters else None
        stage = ddspan.stage_name(a.out)
        for it in range(done + 1, a.iters + 1):
            with ddspan.span("train.iteration", resource=stage, root=True, stage=stage, iteration=it) as span:   # one trace per iteration
                pending, stop = self.iteration(it, pending, span)
            if stop:
                print(f"loop: {self.stop_why} at iteration {it}" if self.stop_why else f"no new best in {self.since_best} evals: stopping at iteration {it}", flush=True)
                break
        self.save_policy(os.path.join(a.out, "last.pt"))
        self.save_ema()
        self.log.finish()   # the stage is finished in the run database (it used to be inferred from last.pt by the supervisor)
        self.hub.close()

    def iteration(self, it, pending, span):
        """Iteration it, whose games are pending: takes them, updates, evaluates when due, logs. Returns the next
        iteration's games (None after the last) and whether to stop.

        The next games start as soon as these are in (opponents picked with these results), played with the weights
        from before this update, which runs meanwhile. An eval iteration starts them after its eval instead, since
        the hub plays one call at a time."""
        a = self.a
        last, evaluating = it == a.iters, it % a.eval_every == 0 or it == a.iters
        self.set_lr(it)
        if self.sooner and not last and not evaluating:   # the update before is done, so these are the next games' weights: written while this iteration's games end
            self.frozen = self.freeze()
        with ddspan.span("train.wait_games", iteration=it):
            played = self.take_games(pending)
        pending = self.start_play(it + 1) if not last and not evaluating else None
        with ddspan.span("train.update", iteration=it):
            row, msg = self.update(it, played)
        stop = False
        if evaluating:
            self.wait_for_quiet()
            with ddspan.span("train.eval", iteration=it):
                msg, stop = self.eval_checkpoint(it, row, msg)
            if a.stop_main or a.stop_exploiter:   # judged at the evals: best.pt, the EMA and the last net are then of this iteration
                self.stop_why = self.loop_stop(it, row)
                if self.stop_why:
                    row["loop_stop"], stop = self.stop_why, True
        save = a.resume and evaluating and not stop
        if save:
            self.log_iteration(it, row, msg, played)   # logged before the state says it is done
            self.paused = 0.0
            self.save_state(it)
        if pending is None and not last and not stop:
            pending = self.start_play(it + 1)
        if not save:
            self.log_iteration(it, row, msg, played)
        if span is not None:
            ddspan.tags(span, **iteration_tags(len(played.results), self.paused, played.timing, row))
        self.paused = 0.0
        return pending, stop


def main(argv=None):
    Trainer(stream_config.parse(argv)).run()


if __name__ == "__main__":
    main()
