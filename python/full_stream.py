"""Full-game self-play trainer: PPO-clipped policy gradient with KL to a periodically refreshed magnet (the same
recipe as python/mini_selfplay.py), on games played through the GPU hub (hub.py, --hub required). Play and update
overlap: while iteration N's update runs, iteration N+1's games are already being played with the weights from
before that update. The recorded log-probabilities are the playing policy's, so PPO's ratio corrects for the
one-update lag. Eval iterations do not overlap (the hub plays one call at a time).

Every iteration plays --games self-play games (balanced over character pairs, gems and seats), then updates.
Every --eval-every iterations it plays the built-in Hard AI (and any --field) from both seats and logs the win rate.
The network is python/nets.py; the eval matches are planned as the evaluation scripts plan theirs (hub_eval.plan).
(Until 2026-12-06 there was also python/full_selfplay.py, the same recipe without overlap and with games on the
Python bridge; see git history.)

  python python/full_stream.py --hub --iters 20 --games 1024 --out data/full/sp-smoke
"""
import copy, json, os, sys, threading, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runlog import RunLog, tally_gems, tally_pair
import loop_rule   # when a stage of the alternating loop has trained enough
import ddspan   # Datadog APM spans (off unless data/full/DDTRACE exists)
import stream_config   # the command line (build_parser, parse; --recipe)


from nets import Net, load_sd, load_net, is_ln, net_kwargs, widen_ln   # the network lives in python/nets.py
from ppo_update import gae, ppo_update, set_precision, autocast, Ema, refresh_magnet, GradNoise, pick_device, sync, free_cache   # the update, shared with mini_selfplay.py


_VOCAB = None


GAME_NAMES = ["madden"]
PAUSE_FILE = os.path.join(os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "full", "PAUSE")


_TL = {"out": None, "t": 0.0, "busy": False}


def _tasklist(every=10.0):
    """The process list, lower case. tasklist takes most of a second, and the check runs between every two iterations
    (on the critical path: about 20% of a steady iteration), so after the first call it is refreshed on a background
    thread at most every `every` seconds and the last list is used meanwhile."""
    import subprocess, threading
    if os.name != "nt":   # a Mac that only trains: no tasklist, and no games to wait for (the PAUSE file still works)
        return ""

    def fetch():
        try:
            _TL["out"] = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, creationflags=0x08000000, text=True).stdout.lower()
            _TL["t"] = time.time()
        finally:
            _TL["busy"] = False
    if _TL["out"] is None:
        _TL["busy"] = True; fetch()
    elif time.time() - _TL["t"] > every and not _TL["busy"]:
        _TL["busy"] = True; threading.Thread(target=fetch, daemon=True).start()
    return _TL["out"]


def game_running(procs=()):
    """Name of a game being played on this PC, or None: Steam's RunningAppID, plus any of `procs` (exe names)."""
    if os.path.exists(PAUSE_FILE) and not os.environ.get("YOMI_IGNORE_PAUSE"):   # a manual hold, e.g. a quiet machine for a benchmark (YOMI_IGNORE_PAUSE: the benchmark itself)
        return "the pause file data/full/PAUSE"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            app = winreg.QueryValueEx(k, "RunningAppID")[0]
        if app:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Valve\Steam\Apps\{app}") as k:
                    return winreg.QueryValueEx(k, "Name")[0]
            except OSError:
                return f"Steam app {app}"
    except (OSError, ImportError):
        pass
    out = _tasklist()
    for p in procs:
        if f'"{p.lower()}"' in out:
            return p
    for name in GAME_NAMES:   # games outside Steam (EA app and others): any process whose name contains these
        if name in out:
            return name
    return None


def wait_while_gaming(procs=(), poll=30):
    """Block while a game is running (frees cached GPU memory first). Returns seconds waited."""
    name = game_running(procs)
    if not name:
        return 0.0
    t = time.time()
    print(f"paused: {name} is running", flush=True)
    free_cache(pick_device())
    while game_running(procs):
        time.sleep(poll)
    print(f"resumed after {time.time() - t:.0f}s", flush=True)
    return time.time() - t


def games_summary(res, agents="net vs net", decisions=0):
    """Per-iteration game mix in the shape the dashboard aggregates from batch shards."""
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = json.load(open(os.path.join(os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "full", "vocab.json")))
    ch, gm = _VOCAB["characters"], _VOCAB["gems"] + ["Orange", "Diamond"][max(0, len(_VOCAB["gems"]) - 6):]   # 2026-12-17: the eight-gem island draws Orange and Diamond too (engine gem numbers 6 and 7)
    out = {"games": len(res), "turns": int(sum(r["turns"] for r in res)), "decisions": int(decisions),
           "errors": 0, "unfinished": int(sum(r["winner"] not in (0, 1) for r in res)),
           "matchups": {}, "gems": {}, "agents": {agents: len(res)}}
    for r in res:
        k = f"{ch[r['c0']]}|{ch[r['c1']]}"
        m = out["matchups"].setdefault(k, [0, 0, 0, 0])
        m[0] += 1; m[1 if r["winner"] == 0 else 2 if r["winner"] == 1 else 3] += 1
        for g in (r["g0"], r["g1"]):
            out["gems"][gm[g]] = out["gems"].get(gm[g], 0) + 1
        if r.get("label") == "net vs net":   # 2026-12-18: only the learner against its own current net; the gem tallies are derived from this (runlog.derive_gems)
            tally_pair(out, ch[r["c0"]], ch[r["c1"]], gm[r["g0"]], gm[r["g1"]], int(r["winner"]))
    return out


def opp_force(a, seat):
    """--opp-char: the engine option that gives the learner's opponent (the learner sits in seat) its character, as a tuple to append; empty without --opp-char. Pure."""
    return () if a.opp_char is None else (f"--c{1 - seat} {a.opp_char}",)


def own_force(own, o, seat):
    """--own-chars: the engine option that gives the learner (in seat) its character against the pool net o, as a tuple to append. own: {normalized path: character}. Pure."""
    c = own.get(os.path.normcase(os.path.abspath(o))) if own else None
    return () if c is None else (f"--c{seat} {c}",)


def check_opp_char(a):
    if a.opp_char is not None and (a.league_frac > 0 or a.group_mix or a.hard_frac > 0 or a.pool_frac < 1):
        raise SystemExit("--opp-char: only with --pool-frac 1 and no league, group mix or Hard AI games")


class AuxSum:
    """Several auxiliary losses for ppo_update, in order (each loss(net) may run its own forward pass, so the order matters for those that read net.last_h)."""
    def __init__(self, auxes):
        self.auxes = auxes

    def prepare(self, x):
        for a_ in self.auxes: a_.prepare(x)

    def loss(self, net):
        return sum(a_.loss(net) for a_ in self.auxes)


class BeliefAux:
    """--belief-aux: the hand guesser's loss on the policy's last hidden layer, for ppo_update (aux.prepare(x) sees the
    minibatch with its hidden-information columns, before they are zeroed; aux.loss(net) runs after the policy's
    forward pass). Accumulates this iteration's loss and the uniform-redraw baseline in stats."""
    def __init__(self, weight, oracle_from, cols, stats):
        self.w, self.o, self.cols, self.stats = weight, oracle_from, cols, stats

    def prepare(self, x):
        from belief import NR as BNR, OFF_UNSEEN, OPP_REVEALED
        o = self.o
        first = x[:, self.cols[0]] > 0
        sel = first | (x[:, self.cols[1]] > 0)
        hand = (4 * x[:, o:o + BNR]).round(); table = x[:, o + BNR:o + 2 * BNR].round()
        rev = (4 * x[:, OPP_REVEALED:OPP_REVEALED + BNR]).round()
        hid = (hand + (~first)[:, None] * table - rev).clamp_min(0).float()
        U = (4 * x[:, OFF_UNSEEN + BNR:OFF_UNSEEN + 2 * BNR]).round().float()
        self.sel = sel & (hid.sum(1) > 0) & (hid <= U).all(1)
        self.hid, self.U = hid, U

    def loss(self, net):
        sel, hid, U = self.sel, self.hid, self.U
        if not sel.any():
            return 0.0
        prior = torch.log(U[sel].clamp_min(1e-9)) + (U[sel] <= 0) * -1e9
        z = net.bel(net.last_h[sel]).float()
        lb_sum = -(hid[sel] * torch.log_softmax(z + prior, -1)).sum()
        with torch.no_grad():
            self.stats[0] += lb_sum.item(); self.stats[2] += hid[sel].sum().item()
            self.stats[1] += -(hid[sel] * torch.log_softmax(prior, -1)).sum().item()
        return self.w * lb_sum / hid[sel].sum()



def shrink_perturb(net, shrink, noise):
    """Shrink and perturb (Ash & Adams 2020; periodic form as in D'Oro et al. 2023): every weight := shrink * weight +
    noise * a fresh initialization of it. Done in place per leaf module with reset_parameters (no deepcopy: the net holds
    non-leaf tensors such as last_h). Parameters of other modules (e.g. zero-initialized adapters) are left as they are."""
    with torch.no_grad():
        for m in net.modules():
            if m is net or not hasattr(m, "reset_parameters") or any(True for _ in m.children()):
                continue
            ps = [p for p in m.parameters(recurse=False) if p.requires_grad]
            if not ps:
                continue
            old = [p.detach().clone() for p in ps]
            m.reset_parameters()
            for p, o in zip(ps, old):
                p.mul_(noise).add_(o, alpha=shrink)


class Dormancy:
    """Dormant units (Sokar et al. 2023) of the policy body: the inputs of the update's first forward passes (up to
    `rows`) are kept by a pre-hook on the net, then result() recomputes each hidden layer's ReLU output (with the
    character adapters when the net has them, as char_adapter.forward_body). A unit's score is its mean activation
    divided by the layer's mean; dormant = score <= 0.025, dead = never active. Also the policy's weight norm."""
    def __init__(self, net, rows=16384):
        self.net = net; self.xs = []; self.n = 0; self.rows = rows; self.scores = []
        self.hook = net.register_forward_pre_hook(self._pre)

    def _pre(self, mod, args):
        if self.n < self.rows:
            x = args[0].detach()[: self.rows - self.n]
            self.xs.append(x); self.n += x.shape[0]

    def _acts(self, x):
        net = self.net; lins = [mod for mod in net.body if isinstance(mod, nn.Linear)]
        lns = [mod for mod in net.body if isinstance(mod, nn.LayerNorm)]
        ad = getattr(net, "ad", None); m = ad.mask(x) if ad is not None else None
        h, out = x, []
        if ad is None:   # plain body (any layout, e.g. with LayerNorm): every ReLU's output
            for mod in net.body:
                h = mod(h)
                if isinstance(mod, nn.ReLU):
                    out.append(h)
            return out
        for i, lin in enumerate(lins):
            z = lin(h)
            if ad is not None and i >= ad.first:
                z = z + ad.delta(i - ad.first, h, m)
            h = torch.relu(lns[i](z) if lns else z); out.append(h)
        return out

    def result(self):
        self.hook.remove()
        out = {"weight_norm": float(torch.sqrt(sum(p.detach().float().square().sum() for p in self.net.parameters())))}
        if not self.xs:
            return out
        sums = None
        with torch.no_grad():
            for x in self.xs:
                acts = [a_.float().sum(0) for a_ in self._acts(x.float())]
                sums = acts if sums is None else [s + a_ for s, a_ in zip(sums, acts)]
        for j, s in enumerate(sums):
            mean = s / self.n; score = mean / mean.mean().clamp_min(1e-12)
            out[f"dormant_l{j}"] = float((score <= 0.025).float().mean()); out[f"dead_l{j}"] = float((mean == 0).float().mean())
            self.scores.append(score)
        self.last_xs, self.xs = self.xs, []   # redo(..., xs=) uses them for active-at-birth biases
        return out


def redo(net, opt, scores, tau, xs=None, max_frac=1.0):
    """ReDo (Sokar et al. 2023, "The Dormant Neuron Phenomenon in Deep RL"): every hidden unit whose dormancy score
    (Dormancy.scores) is <= tau gets fresh incoming weights and bias (and a zero adapter row), and zero outgoing weights
    (the next layer, its adapter input, or the heads reading the last hidden layer), so the policy is unchanged at the
    moment of reset. Returns the number of units reset per layer.
    xs=None: fresh bias, Adam moments of the touched entries zeroed (the first version). xs (the Dormancy pass's inputs,
    --redo-init active): each reset unit's bias is set so it is active on half of those positions (its pre-activation's
    median becomes 0; a random unit fed non-negative ReLU outputs is otherwise often negative everywhere, i.e. born
    dead), and the touched entries' Adam second moments are set to their parameter's mean instead of 0 (zero second
    moments make the first steps of a reset unit about 3x the normal size).
    LayerNorm nets (2026-12-13): a unit's output is relu(gain * (z - mean) / std + shift), the mean and std taken over the layer. Rewiring a unit
    moves those statistics for every other unit (a measured reset of 51 of 1,024 units changed the logits by about 28%), so a unit is repaired the way
    it died: its LayerNorm gain is set to 1 and its shift to minus the median of its normalized value over the Dormancy inputs, so it fires on half of
    the positions, with its incoming weights kept (the layer's statistics do not move) and its outgoing weights zeroed (invisible: measured change
    0.000). Only a unit whose normalized value hardly varies with the input (std < 0.05) is also rewired. The LayerNorm's Adam entries are reset.
    max_frac caps how much of a layer is reset at once, the lowest scores first."""
    lins = [m for m in net.body if isinstance(m, nn.Linear)]
    lns = [m for m in net.body if isinstance(m, nn.LayerNorm)]
    ad = getattr(net, "ad", None)
    counts = []
    X = torch.cat(xs).float() if xs else None
    with torch.no_grad():
        h_in = X
        mask = ad.mask(X) if (ad is not None and X is not None) else None
        for j, s in enumerate(scores):
            u = (s <= tau).nonzero().flatten()
            if u.numel() > max_frac * s.numel():
                u = u[s[u].argsort()[: max(1, int(max_frac * s.numel()))]]
            counts.append(int(u.numel()))
            lin = lins[j]
            if u.numel():
                fresh = nn.Linear(lin.in_features, lin.out_features, device=lin.weight.device)
                touched = []
                rewire = u
                if lns:
                    ln = lns[j]
                    if h_in is not None:
                        z = h_in @ lin.weight.float().t() + lin.bias.float()
                        if ad is not None and j >= ad.first:
                            z = z + ad.delta(j - ad.first, h_in, mask)
                        n_ = (z[:, u] - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, unbiased=False, keepdim=True) + ln.eps)
                        rewire = u[n_.std(0) < 0.05]   # input-insensitive units get fresh incoming weights too
                    ln.weight[u] = 1.0; ln.bias[u] = 0.0
                    if rewire.numel():
                        lin.weight[rewire] = fresh.weight[rewire].to(lin.weight.dtype); lin.bias[rewire] = fresh.bias[rewire].to(lin.bias.dtype)
                        touched += [(lin.weight, (rewire,)), (lin.bias, (rewire,))]
                    if h_in is not None:
                        z = h_in @ lin.weight.float().t() + lin.bias.float()
                        if ad is not None and j >= ad.first:
                            z = z + ad.delta(j - ad.first, h_in, mask)
                        n_ = (z[:, u] - z.mean(1, keepdim=True)) / torch.sqrt(z.var(1, unbiased=False, keepdim=True) + ln.eps)
                        ln.bias[u] = (-n_.median(0).values).to(ln.bias.dtype)
                    touched += [(ln.weight, (u,)), (ln.bias, (u,))]
                else:
                    lin.weight[u] = fresh.weight[u].to(lin.weight.dtype); lin.bias[u] = fresh.bias[u].to(lin.bias.dtype)
                    touched = [(lin.weight, (u,)), (lin.bias, (u,))]
                if lns:
                    pass
                elif h_in is not None:
                    pre = h_in @ lin.weight[u].float().t()
                    lin.bias[u] = (-pre.median(0).values).to(lin.bias.dtype)
                if ad is not None and j >= ad.first:
                    ad.B[j - ad.first][u] = 0; touched.append((ad.B[j - ad.first], (u,)))
                if j + 1 < len(lins):
                    nxt = lins[j + 1]; nxt.weight[:, u] = 0; touched.append((nxt.weight, (slice(None), u)))
                    if ad is not None and j + 1 >= ad.first:
                        A_ = ad.A[j + 1 - ad.first]; A_[:, u] = 0; touched.append((A_, (slice(None), u)))
                else:
                    act = getattr(net, "act", None)
                    for head in (net.pi, net.v, getattr(net, "bel", None), getattr(act, "u", None)):
                        if head is not None:
                            head.weight[:, u] = 0; touched.append((head.weight, (slice(None), u)))
                for p, idx in touched:
                    st_ = opt.state.get(p, {})
                    if "exp_avg" in st_:
                        st_["exp_avg"][idx] = 0
                    if "exp_avg_sq" in st_:
                        st_["exp_avg_sq"][idx] = st_["exp_avg_sq"].mean() if h_in is not None else 0
            if h_in is not None:   # the next layer's input, with this layer as it is now (as forward_body)
                z = lin(h_in)
                if ad is not None and j >= ad.first:
                    z = z + ad.delta(j - ad.first, h_in, mask)
                h_in = torch.relu(lns[j](z) if lns else z)
    return counts


def iteration_tags(games, paused, game, row):
    """The numbers of an iteration for its span. The row wins where it has a name too: after a pause it holds paused_s (as keyword arguments that was an error, which stopped D r53)."""
    return {"games": games, "paused_s": paused, "t_play": game.get("t_play"), "t_wait": game.get("t_wait"),
            **{k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}


class Trainer:
    """One run of the trainer, in phases: __init__ (setup), evaluate, plan and start_play (the games), set_lr,
    take_games (one iteration's results), update (PPO and the weight-space extras), eval_checkpoint, log_iteration.
    run() is the loop that orders them, overlapping each update with the next iteration's games."""

    # --- setup ------------------------------------------------------------------------------------------------
    def __init__(self, a):
        self.a = a
        torch.manual_seed(a.seed if a.init_seed is None else a.init_seed)   # the random initial weights (--init-seed) apart from the games' seed
        self.fixed_w = None
        self.elite = set()
        if a.group_mix and a.elite_list and os.path.exists(a.elite_list):   # 2026-12-19: the elite group of --group-mix
            import json as _json
            self.elite = {os.path.normcase(os.path.abspath(m["path"])) for m in _json.load(open(a.elite_list))["members"]}
        self.own_chars = {os.path.normcase(os.path.abspath(k)): int(v) for k, v in (x.rsplit("=", 1) for x in a.own_chars)}
        if self.own_chars and not a.group_mix:
            raise SystemExit("--own-chars: only with --group-mix")
        if a.league_weights:
            self.fixed_w = {(k if k == "builtin" else os.path.normcase(os.path.abspath(k))): float(v)
                            for k, v in json.load(open(a.league_weights)).items()}
        self.dev = dev = pick_device()
        set_precision(a.precision)
        self.ac = autocast(dev, a.precision)   # the update's autocast: --precision bf16 everywhere; bf16-critic for the critic's passes only
        os.makedirs(a.out, exist_ok=True)
        self.log = RunLog(a.out, config=vars(a), game="full")   # the config row is the namespace as parsed

        if not a.hub:
            raise SystemExit("full_stream.py plays through the hub: pass --hub")
        check_opp_char(a)
        from hub import Hub
        self.hub = Hub(workdir=os.path.join(a.out, "_hub"))   # also gives the encoder's feature and action counts
        self.NF, self.NA = NF, NA = self.hub.F, self.hub.A
        self._setup_nets()
        self.pool = ([a.init] if a.init and not a.pool_only else []) + list(a.pool)
        self.best = -1.0
        self.rng = np.random.default_rng(a.seed)
        self.wr = {}           # opponent -> recent win rate of the learner (EMA over training games and evals)
        self.last_rate = {}    # eval matchup name -> last eval win rate
        self.recent, self.stop_hist, self.stop_why = loop_rule.Recent(), [], None   # --stop-main, --stop-exploiter
        self.ema = Ema(self.net, a.ema) if a.ema > 0 else None
        print(f"features {NF}, actions {NA}, device {dev}, out {a.out}", flush=True)
        self.field = []
        for f in (a.field or []):
            name, _, path = f.partition("=")
            self.field.append((name, path or name))

    def _setup_nets(self):
        """Policy (from --init, plus adapters/act head), magnet, belief head, optimizer, oracle critic. The order of
        the random initializations (policy, guesser head, critic) is the seeded run's."""
        a, dev, NF, NA = self.a, self.dev, self.NF, self.NA
        init_sd = load_sd(a.init, NF, dev) if a.init else None
        if a.widen_to:
            if init_sd is None or not is_ln(init_sd):
                raise SystemExit("--widen-to needs a LayerNorm --init net")
            init_sd = widen_ln(init_sd, a.widen_to)
        if init_sd is not None and (a.widen_to or "ln_groups" in init_sd):   # a widened net (or an --init that already is one) keeps its groups
            kw = net_kwargs(init_sd)
        else:
            kw = dict(hidden=a.hidden, layers=a.layers, act=False, ad=False, ln=False, groups=None)
        if init_sd is not None and "ad.dims" in init_sd:
            kw["ad"] = net_kwargs(init_sd)["ad"]
        elif a.char_adapters:
            rank = [int(v) for v in str(a.adapter_rank).split(",")]   # RC or RC,RG; --adapter-gem-rank overrides RG
            rc, rg = rank[0], (rank[1] if len(rank) > 1 else 4)
            if a.adapter_gem_rank is not None:
                rg = a.adapter_gem_rank
            kw["ad"] = {"rc": rc, "rg": rg, "first": a.adapter_first}
        kw.update(act=a.act_head, ln=a.layernorm or (init_sd is not None and is_ln(init_sd)))
        self.net = net = Net(NF, NA, **kw).to(dev)
        self.net_kw = kw   # the critic is built like the policy
        if a.init:
            missing, unexpected = net.load_state_dict(init_sd, strict=False)
            if unexpected or any(not k.startswith(("act.", "ad.")) for k in missing):
                raise SystemExit(f"--init does not fit: missing {missing}, unexpected {unexpected}")
        self.magnet = copy.deepcopy(net).eval()
        if a.magnet:
            self.magnet = load_net(a.magnet, NF, NA, dev); a.magnet_every = 0
        if a.magnet_best:
            a.magnet_every = 0
        self.bel_cols = self.bel_stats = None
        if a.belief_aux:   # hand guesser trained with the policy: a head on the policy's hidden layer
            if not a.oracle_from:
                sys.exit("--belief-aux needs --oracle-from (the hidden hand is the target)")
            from belief import NR as BNR, opener_cols
            net.bel = nn.Linear(net.pi.in_features, BNR).to(dev)
            nn.init.zeros_(net.bel.weight); nn.init.zeros_(net.bel.bias)
            self.bel_cols = opener_cols()
            self.bel_stats = [0.0, 0.0, 0.0]   # this iteration: loss sum, uniform loss sum, hidden cards
        self.cfaux = None
        if a.cf_aux:   # heads on counterfactual rollout outcomes (python/cf_aux.py)
            import cf_aux
            which = [w for w in a.cf_aux.split(",") if w]
            cf_aux.make_heads(net, which); net.cf.to(dev)
            self.cfaux = cf_aux.CFAux([p_ for p_ in a.cf_data.split(",") if p_], which, a.cf_weight, NF, NA, dev, distill=a.cf_distill)
        if a.adapters_only:
            if not hasattr(net, "ad"):
                sys.exit("--adapters-only needs adapters (--char-adapters)")
            for n_, p_ in net.named_parameters():
                p_.requires_grad_(n_.startswith("ad."))
        self.opt = torch.optim.Adam([p_ for p_ in net.parameters() if p_.requires_grad], lr=a.lr, fused=dev.type == "cuda")   # fused: one kernel per step (2026-12-15, speed)
        self.critic = self.opt_c = None
        if a.oracle_from:
            a.feature_limit = min(a.feature_limit or a.oracle_from, a.oracle_from)
            self.critic = critic = None if a.no_critic else Net(NF, NA, **dict(self.net_kw, act=False)).to(dev)   # adapters too when the policy has them
            if a.init and critic is not None:
                r = critic.load_state_dict(load_sd(a.init, NF, dev), strict=False)   # start from the policy's own value head
                bad = [k for k in r.missing_keys + r.unexpected_keys if not k.startswith(("ad.", "act."))]
                if bad:
                    sys.exit(f"critic init: mismatched keys {bad}")
            self.opt_c = torch.optim.Adam(critic.parameters(), lr=a.lr, fused=dev.type == "cuda") if critic is not None else None

    def note(self, opp_key, rate, w=0.3):
        self.wr[opp_key] = rate if opp_key not in self.wr else (1 - w) * self.wr[opp_key] + w * rate

    def pause(self):
        """Seconds spent waiting for a game on this PC to end (0 with --no-pause)."""
        return 0.0 if self.a.no_pause else wait_while_gaming(self.a.pause_procs)

    # --- checkpoints ------------------------------------------------------------------------------------------
    def save_policy(self, path, sd=None):
        a = self.a
        sd = self.net.state_dict() if sd is None else sd
        if a.belief_aux:   # the guesser goes to its own file (python/belief.py BeliefNet layout, for YOMI_BELIEF)
            from hub import save_weights
            bsd = {k: v for k, v in sd.items() if k.startswith("body.")}
            bsd["body.0.weight"] = bsd["body.0.weight"][:, :a.oracle_from]
            bsd["out.weight"] = sd["bel.weight"]; bsd["out.bias"] = sd["bel.bias"]
            save_weights(bsd, path[:-3] + ".belief.bin")
            sd = {k: v for k, v in sd.items() if not k.startswith("bel.")}
        sd = {k: v for k, v in sd.items() if not k.startswith("cf.")}   # --cf-aux heads stay out of checkpoints
        if a.oracle_from:   # never ship the (zero, unused) oracle columns: the checkpoint is a public-input net
            sd = dict(sd); sd["body.0.weight"] = sd["body.0.weight"][:, :a.oracle_from].clone()
        torch.save(sd, path)

    def save_ema(self, it=None):   # ema.pt always; at an eval also ema-<it>.pt beside net-<it>.pt (arm.sh scores and deletes them)
        if self.ema is not None:
            sd = self.ema.state_dict()
            self.save_policy(os.path.join(self.a.out, "ema.pt"), sd)
            if it is not None and it % 500 == 0:   # only where arm.sh scores them (PANEL_CKPTS are multiples of 500)
                self.save_policy(os.path.join(self.a.out, f"ema-{it:05d}.pt"), sd)

    # --- --resume ---------------------------------------------------------------------------------------------
    STATE = ("best", "since_best", "wr", "last_rate", "stop_hist", "pool", "bel_stats")   # plain values; the rest is in save_state

    def save_state(self, it):
        """Everything iteration it + 1 needs, written after iteration it's eval, before the next games start."""
        s = {"it": it, "plain": {k: getattr(self, k) for k in self.STATE}, "recent": self.recent.d, "rng": self.rng.bit_generator.state,
             "torch_rng": torch.get_rng_state(), "net": self.net.state_dict(), "opt": self.opt.state_dict(), "magnet": self.magnet.state_dict(),
             "critic": self.critic.state_dict() if self.critic is not None else None, "opt_c": self.opt_c.state_dict() if self.opt_c is not None else None,
             "ema": self.ema.sd if self.ema is not None else None}
        if self.dev.type in ("cuda", "mps"):
            s["dev_rng"] = getattr(torch, self.dev.type).get_rng_state()
        p = os.path.join(self.a.out, "state.pt")
        torch.save(s, p + ".tmp"); os.replace(p + ".tmp", p)

    def load_state(self):
        """The iteration state.pt was written after, with everything restored; 0 without one."""
        p = os.path.join(self.a.out, "state.pt")
        if not os.path.exists(p):
            return 0
        s = torch.load(p, map_location="cpu", weights_only=False)   # our own file
        for k, v in s["plain"].items():
            setattr(self, k, v)
        self.recent.d = s["recent"]; self.rng.bit_generator.state = s["rng"]
        for name in ("net", "opt", "magnet", "critic", "opt_c"):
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
        a, net, field, last_rate = self.a, self.net, self.field, self.last_rate
        net.eval()

        def ng(name, n):
            if not a.eval_scale or name not in last_rate:
                return n
            return max(16, int(round(n * min(1.0, max(0.25, 2 * (1 - last_rate[name]))))))
        matches = [("hard", "builtin", seat, ng("hard", a.eval_games), 1_000_000 + it * 10_000) for seat in (0, 1)]
        matches += [(name, spec, seat, ng(name, a.field_games), 2_000_000 + it * 10_000) + opp_force(a, seat) for name, spec in field for seat in (0, 1)]
        specs, lseat, opp, wjob = plan_matches([m[1:] for m in matches], a.workers,
                                               a.hard_cost, is_net=lambda o: o.endswith(".pt"))
        seat_of = np.array([m[2] for m in matches])
        res, _ = self.hub.play(net, specs, lseat, opp, k=a.k, record=False, feature_limit=a.feature_limit,
                               seed=a.seed * 1_000_003 + it * 2 + 1)
        won, played = np.zeros(len(matches)), np.zeros(len(matches))
        for r in res:
            j = wjob[r["worker"]]; played[j] += 1; won[j] += r["winner"] == seat_of[j]
        rate = won / np.maximum(played, 1)
        out = {f"vs_hard_p{seat}": float(rate[seat]) for seat in (0, 1)}
        out["vs_hard"] = (out["vs_hard_p0"] + out["vs_hard_p1"]) / 2
        last_rate["hard"] = out["vs_hard"]; self.note("builtin", out["vs_hard"])
        out["eval_games"] = int(played.sum())
        if field:
            rates = {"hard": out["vs_hard"]}
            for i, (name, _) in enumerate(field):
                rates[name] = float(rate[2 + 2 * i] + rate[3 + 2 * i]) / 2
                out[f"vs_{name}"] = rates[name]; last_rate[name] = rates[name]
                spec = dict(field)[name]
                if spec.endswith(".pt"):
                    self.note(spec, rates[name])
            out["field_mean"] = float(np.mean(list(rates.values())))
            out["field_min"] = float(min(rates.values()))
            out["field_worst"] = min(rates, key=rates.get)
        net.train()
        return out

    # --- play -------------------------------------------------------------------------------------------------
    def plan(self, it):
        """Iteration it's games: (groups, specs, wgroup, learner_of)."""
        a, pool, rng = self.a, self.pool, self.rng
        # (agent0, agent1, learner seat or None for both, games, opponent checkpoint, label, relative cost per game)
        if a.group_mix:
            return self.plan_groups(it)
        if a.league_frac > 0:
            league = ["builtin"] + list(dict.fromkeys(pool))
            if self.fixed_w is not None:   # --league-weights: e.g. the population's Nash mixture (PSRO-style)
                w = np.array([self.fixed_w.get(os.path.normcase(os.path.abspath(o)) if o != "builtin" else "builtin", 0.0)
                              for o in league]) + 1e-3
            else:
                w = np.array([(1 - self.wr.get(o, 0.5)) ** 2 + 0.01 for o in league])
            w /= w.sum()
            if a.league_uniform > 0:
                w = (1 - a.league_uniform) * w + a.league_uniform / len(league)
            picks = rng.choice(len(league), size=min(a.league_opps, len(league)), replace=False, p=w)
            n_league = int(a.games * a.league_frac) // 2 * 2
            share = w[picks] / w[picks].sum()
            per = np.maximum(2, (share * n_league / 2).round().astype(int) * 2)
            # --hard-frac adds a fixed share of Hard AI games on top of the league's weighted picks
            n_hard = int(a.games * a.hard_frac) // 2 * 2
            blk, sk = [], (self.char_skill(league) if a.char_opps > 0 else None)
            if sk:   # 2026-12-15: league games in blocks per opponent character, opponents drawn by their skill with it (python/charskill.py)
                import charskill
                blk = charskill.blocks(league, w, sk, a.char_opps, n_league, a.char_opp_nets, rng, sk.chars, sk.gems, a.char_blocks)
                picks = []
            groups = [("net", "net", None, max(0, a.games - (sum(b[3] for b in blk) if sk else int(per.sum())) - n_hard), None, "net vs net", 1.0)]
            for seat in (0, 1):
                if n_hard:
                    groups.append(("net" if seat == 0 else "builtin", "builtin" if seat == 0 else "net", seat, n_hard // 2,
                                   None, "net vs hard", a.hard_cost))
            for seat, c, g, n_o, oi in blk:   # the learner's seat, the opponent's character and gem (forced for the block), games, league entry
                o, force = league[oi], f"--c{1 - seat} {c} --g{1 - seat} {g}"
                if o == "builtin":
                    groups.append(("net" if seat == 0 else "builtin", "builtin" if seat == 0 else "net", seat, n_o, None, "net vs hard", a.hard_cost, force))
                else:
                    groups.append(("net", "net", seat, n_o, o, "net vs past net", 1.3, force))
            for o_i, n_o in zip(picks, per):
                o = league[o_i]
                for seat in (0, 1):
                    if o == "builtin":
                        groups.append(("net" if seat == 0 else "builtin", "builtin" if seat == 0 else "net", seat, n_o // 2,
                                       None, "net vs hard", a.hard_cost))
                    else:
                        groups.append(("net", "net", seat, n_o // 2, o, "net vs past net", 1.3))
        else:
            n_pool = int(a.games * a.pool_frac) // 2 * 2 if pool else 0
            n_hard = int(a.games * a.hard_frac) // 2 * 2
            groups = [("net", "net", None, a.games - n_pool - n_hard, None, "net vs net", 1.0)]
            for seat in (0, 1):
                if n_pool:
                    groups.append(("net", "net", seat, n_pool // 2, pool[rng.integers(len(pool))], "net vs past net", 1.3) + opp_force(a, seat))
                if n_hard:
                    groups.append(("net" if seat == 0 else "builtin", "builtin" if seat == 0 else "net", seat, n_hard // 2,
                                   None, "net vs hard", a.hard_cost))
        groups = [g for g in groups if g[3] > 0]
        # Share the worker processes by expected work, at least one each, and play every group at once.
        work = np.array([g[3] * g[6] for g in groups]); nw = np.maximum(1, np.floor(work / work.sum() * a.workers)).astype(int)
        while nw.sum() < a.workers:
            nw[np.argmax(work / nw)] += 1
        specs, wgroup = [], []
        for gi, (g, n_w) in enumerate(zip(groups, nw)):
            n_w = min(n_w, g[3])
            for j in range(n_w):
                specs.append((g[0], g[1], g[3] // n_w + (1 if j < g[3] % n_w else 0))); wgroup.append(gi)
        wgroup = np.array(wgroup)
        learner_of = np.array([-1 if g[2] is None else g[2] for g in groups])
        return groups, specs, wgroup, learner_of

    def group_of(self, o):
        """The --group-mix group of a pool net: elite (in the elite list), snap (an exploiter snapshot), recent (the rest of this island's own nets: its mains and this stage's
        checkpoints), or None (other islands' nets that are not elite, base nets: they get no games of their own)."""
        k = os.path.normcase(os.path.abspath(o))
        if k in self.elite:
            return "elite"
        if os.path.basename(o).startswith("snapshot") or (getattr(self.a, "group_exploiters", False) and "exploiter" in os.path.basename(os.path.dirname(k))):
            return "snap"
        own = [os.path.dirname(self.a.out.rstrip("/\\")), *(getattr(self.a, "group_own", None) or [])]
        return "recent" if k.startswith(tuple(os.path.normcase(os.path.abspath(d)) + os.sep for d in own)) else None

    def plan_groups(self, it):
        """--group-mix (2026-12-19, Cale): the games by group with fixed shares, so the number of near-identical entries (this stage's checkpoints) no longer sets the share of
        the old strong nets. Same return as plan()."""
        a, rng = self.a, self.rng
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.group_mix.split(","))}
        picks_n = {k: int(v) for k, v in (kv.split("=") for kv in a.group_picks.split(","))}
        tot = sum(mix.values()); mix = {k: v / tot for k, v in mix.items()}
        games = a.games
        n_hard = int(games * mix.get("hard", 0)) // 2 * 2
        groups = []
        used = n_hard
        for g in ("elite", "snap", "recent"):
            members = [o for o in dict.fromkeys(self.pool) if self.group_of(o) == g]
            n_g = int(games * mix.get(g, 0)) // 2 * 2
            if not members or n_g < 2:
                continue
            w = np.array([(1 - self.wr.get(o, 0.5)) ** 2 + 0.01 for o in members]); w /= w.sum()
            if a.league_uniform > 0:
                w = (1 - a.league_uniform) * w + a.league_uniform / len(members)
            picks = rng.choice(len(members), size=min(picks_n.get(g, 3), len(members)), replace=False, p=w)
            share = w[picks] / w[picks].sum()
            per = np.maximum(2, (share * n_g / 2).round().astype(int) * 2)
            used += int(per.sum())
            for pi, n_o in zip(picks, per):
                for seat in (0, 1):
                    groups.append(("net", "net", seat, int(n_o) // 2, members[pi], "net vs past net", 1.3) + own_force(getattr(self, "own_chars", None), members[pi], seat))
        groups.insert(0, ("net", "net", None, max(0, games - used), None, "net vs net", 1.0))   # self-play takes the remainder
        for seat in (0, 1):
            if n_hard:
                groups.append(("net" if seat == 0 else "builtin", "builtin" if seat == 0 else "net", seat, n_hard // 2, None, "net vs hard", a.hard_cost))
        groups = [g for g in groups if g[3] > 0]
        work = np.array([g[3] * g[6] for g in groups]); nw = np.maximum(1, np.floor(work / work.sum() * a.workers)).astype(int)
        while nw.sum() < a.workers:
            nw[np.argmax(work / nw)] += 1
        specs, wgroup = [], []
        for gi, (g, n_w) in enumerate(zip(groups, nw)):
            n_w = min(n_w, g[3])
            for j in range(n_w):
                specs.append((g[0], g[1], g[3] // n_w + (1 if j < g[3] % n_w else 0))); wgroup.append(gi)
        wgroup = np.array(wgroup)
        learner_of = np.array([-1 if g[2] is None else g[2] for g in groups])
        return groups, specs, wgroup, learner_of

    def char_skill(self, league):
        """charskill.Skill of the league entries (cached per league), or None when the deal lists or the per-character panel data are missing."""
        key = tuple(league)
        if getattr(self, "_skill_key", None) != key:
            self._skill_key, self._skill = key, None
            try:
                import charskill, deal
                L = deal.lists()
                tab = charskill.table(league, L["chars"], L["gems"]) if L else {}
                if len(tab) >= 3:
                    self._skill = charskill.Skill(league, tab, L["chars"], L["gems"])
                print(f"char-opps: skill for {len(tab)} of {len(league)} league nets", flush=True)
            except Exception as e:
                print(f"char-opps: off ({e!r})", flush=True)
        return self._skill

    def start_play(self, it):
        """Plays iteration it's games on a thread, with a frozen copy of the current weights."""
        a, hub = self.a, self.hub
        p = self.plan(it)
        groups, specs, wgroup, learner_of = p
        self.play_net.load_state_dict(self.net.state_dict())
        box = {}

        def run():
            try:
                ts = time.time()
                # deals (characters, gems, shuffles) come from game seeds: fresh every iteration, and a different
                # sequence for each --seed (seed 0, the league's, keeps the original 1, 2, 3, ...)
                s0 = np.cumsum([0] + [s[2] for s in specs])[:-1] + 1 + it * a.games + a.seed * 100_000_000
                box["res"], box["rows"] = hub.play(self.play_net, [s + (int(b),) + ((a.aug_frac, a.aug_turns) if a.aug_frac > 0 and groups[g][5] == "net vs net" else (0.0, 0) if len(groups[g]) > 7 else ()) + ((groups[g][7],) if len(groups[g]) > 7 else ()) for s, b, g in zip(specs, s0, wgroup)],
                                                   [int(learner_of[g]) for g in wgroup], [groups[g][4] for g in wgroup],
                                                   k=a.k, record=True, feature_limit=a.feature_limit,
                                                   **({"record_limit": 0} if a.oracle_from else {}),
                                                   seed=a.seed * 1_000_003 + it * 2, dense=False)
                box["t"] = time.time() - ts; box["prof"] = hub.prof
            except BaseException as e:   # re-raised on the main thread
                box["err"] = e
        th = threading.Thread(target=run, daemon=True); th.start()
        return p, th, box

    def take_games(self, pending):
        """Waits for a start_play and tallies its games: (game, res, rows, labels, lw, lp_). game holds the plan's
        groups, the play and wait seconds and the hub's profile; lw/lp_ are the learner's wins/games per opponent,
        which also update the win-rate estimates the league weights come from."""
        (groups, specs, wgroup, learner_of), th, box = pending
        tw = time.time(); th.join(); t_wait = time.time() - tw
        if "err" in box:
            raise box["err"]
        res, rows = box["res"], box["rows"]
        game = {"t_play": box["t"], "t_wait": t_wait, "hub_prof": box["prof"]}
        labels, lw, lp_ = {}, {}, {}
        for r in res:
            g = groups[wgroup[r["worker"]]]
            r["label"] = g[5]; labels[r["label"]] = labels.get(r["label"], 0) + 1
            if g[2] is not None:
                o = g[4] or "builtin"
                lp_[o] = lp_.get(o, 0) + 1; lw[o] = lw.get(o, 0) + (r["winner"] == g[2])
        for o in lp_:
            self.note(o, lw[o] / lp_[o], w=min(0.5, lp_[o] / 400)); self.recent.add(o, lw[o], lp_[o])
        return game, res, rows, labels, lw, lp_

    # --- update -----------------------------------------------------------------------------------------------
    def set_lr(self, it):
        a = self.a
        lr_now = None
        if a.lr_sched:
            s0, s1, over, n0 = (float(x) for x in a.lr_sched.split(","))
            lr_now = s0 + min(1.0, (n0 + it - 1) / over) * (s1 - s0)
        if a.lr_final is not None:   # (overrides --lr-sched when both are given)
            lr_now = a.lr + (it - 1) / max(1, a.iters - 1) * (a.lr_final - a.lr)
        if lr_now is not None:
            for o_ in (self.opt, self.opt_c):
                for gr in (o_.param_groups if o_ is not None else []): gr["lr"] = lr_now

    def update(self, it, res, rows, game):
        """PPO on iteration it's rows, then the EMA, magnet refresh, shrink-and-perturb and ReDo.
        Returns the iteration's log row and progress message (the eval adds to both)."""
        from hub import densify
        a, net, dev, NF, critic = self.a, self.net, self.dev, self.NF, self.critic
        tu = time.time()
        parts = {}   # YOMI_UPD_TRACE=1: where the update's seconds go (synchronizes after each part, so it also slows the update a little)

        def part(name):
            if os.environ.get("YOMI_UPD_TRACE") == "1":
                sync(dev)
                now = time.time(); parts[name] = round(now - part.t, 3); part.t = now
        part.t = tu
        t_play = game["t_play"]
        winner = {r["worker"] * 1_000_000 + r["game"]: r["winner"] for r in res}
        key, actor = rows["key"], rows["actor"]
        wv = np.array([winner.get(k, -1) for k in key])
        ret = np.where(wv == actor, 1.0, np.where((wv == 0) | (wv == 1) | ((wv == -1) if a.cap_loss else False), -1.0, 0.0)).astype(np.float32)   # --cap-loss: no winner (move cap) = a loss for both
        # Features stay sparse on the GPU (float16 values) and each minibatch is made dense when used: the same
        # numbers as a dense float16 matrix, without gigabytes of it sitting on the GPU through the update.
        FS, M, A, LPo, V = rows["fs"], rows["m"], rows["a"], rows["lp"], rows["v"]
        if self.log.db is not None and self.log.db.on and self.log.db.stage:   # 2026-12-21: a sample of the combat boundaries for the resource ledger (python/ledger_log.py)
            import ledger_log
            game["ledger_rows"] = ledger_log.record(self.log.db.rel, it, key, actor, wv, FS, NF, densify, dev)
        rows.clear()
        G = torch.from_numpy(ret).to(dev)
        n = len(G)
        ADV = None
        part("prep")
        if critic is not None:   # the oracle critic's values replace the ones recorded with the policy
            with torch.no_grad(), self.ac(critic=True):
                V = torch.cat([critic(densify(FS, torch.arange(b, min(b + a.batch, n), device=dev), NF),
                                      M[b:min(b + a.batch, n)])[1] for b in range(0, n, a.batch)])
        part("critic_prepass")
        if a.gae_lambda < 1:
            adv_np, tgt_np = gae(key, actor, ret, V.float().cpu().numpy(), a.gae_lambda)
            ADV = torch.from_numpy(adv_np).to(dev); G = torch.from_numpy(tgt_np).to(dev)
        del V
        part("gae")
        net.train()
        aux = BeliefAux(a.belief_aux, a.oracle_from, self.bel_cols, self.bel_stats) if self.bel_cols is not None else None
        if self.cfaux is not None:
            aux = self.cfaux if aux is None else AuxSum([aux, self.cfaux])   # the cf heads' forward pass runs after the guesser's loss (it overwrites net.last_h)

        def mine_only(net_):   # --adapter-keys mine (pair): B starts at zero, so a column without gradient stays off
            keep = net_.ad.nc * net_.ad.rc * (2 if a.adapter_keys == "pair" else 1)   # mine: my character's slots; pair: also the opponent character's
            for B_ in net_.ad.B:
                B_.grad[:, keep:] = 0
        redo_now = bool(a.redo_every) and it % a.redo_every == 0
        dorm = Dormancy(net) if redo_now or (a.dormant_every and (it == 1 or it % a.dormant_every == 0)) else None
        st = ppo_update(net, self.opt, self.magnet, n, lambda i: (densify(FS, i, NF), M[i]), A, LPo, G, ADV,
                        clip=a.clip, alpha=a.alpha, epochs=a.epochs, batch=a.batch, dev=dev, ac=self.ac,
                        critic=critic, opt_c=self.opt_c,
                        hide_from=a.oracle_from, aux=aux,
                        grad_hook=mine_only if a.adapter_keys in ("mine", "pair") and hasattr(net, "ad") else None,
                        gns=GradNoise() if a.gns else None)
        part("ppo_update")
        del FS, M, A, LPo, G
        free_cache(dev)   # hand this iteration's freed blocks back, so the GPU peak isn't held between updates
        if self.ema is not None:
            self.ema.update(net)
        if a.magnet_every and it % a.magnet_every == 0:
            refresh_magnet(self.magnet, net)   # the magnet has no guesser head
        if a.sp_every and it % a.sp_every == 0 and it < a.iters:   # never perturb the final net
            shrink_perturb(net, a.sp_shrink, a.sp_noise)   # after the EMA and magnet updates; the next games use it
        row = {"decisions": n, "play_seconds": t_play, "decisions_per_s": n / t_play, "kl": st["kl"], "entropy": st["entropy"],
               "p0_win": float(np.mean([r["winner"] == 0 for r in res if r["label"] == "net vs net"])),
               "draws": float(np.mean([r["winner"] not in (0, 1) for r in res])),
               "games": games_summary(res, "net vs net", n),
               # matchups by game type (self-play / past nets / Hard AI), for a pure self-play matchup chart: label -> "A|B": [games, wins of A, wins of B, draws]
               "matchups_by": {lb: games_summary([r for r in res if r["label"] == lb])["matchups"] for lb in sorted({r["label"] for r in res})}}
        msg = f"iter {it}: {n:,} decisions in {t_play:.0f}s ({n / t_play:,.0f}/s), kl {row['kl']:.4f}, entropy {row['entropy']:.3f}"
        if self.cfaux is not None:   # held-out quality of each head, once per iteration
            net.eval(); rep = self.cfaux.report(net); net.train()
            for k, r_ in rep.items():
                row[f"cf_{k}_r2"] = r_["r2"]; row[f"cf_{k}_best"] = r_["head_best"]; row[f"cf_{k}_pol_best"] = r_["pol_best"]
                msg += f", cf {k}: held-out R2 {r_['r2']:+.3f}, head picks the measured best {r_['head_best']:.0%}, policy's best of the options is it {r_['pol_best']:.0%} (n={r_['n']})"
        bel_stats = self.bel_stats
        if self.bel_cols is not None and bel_stats[2] > 0:   # guesser: share of nats saved vs uniform redraw
            row["belief_gain"] = 1 - bel_stats[0] / bel_stats[1]; msg += f", belief gain {row['belief_gain']:+.1%}"
            bel_stats[:] = [0.0, 0.0, 0.0]
        row["wait_seconds"] = game["t_wait"]
        if dorm is not None:
            dres = dorm.result(); row.update(dres)
            msg += ", dormant " + "/".join(f"{dres[k]:.1%}" for k in sorted(dres) if k.startswith("dormant_")) + f", |w| {dres['weight_norm']:.0f}"
            if redo_now:   # the policy is unchanged by the reset, so games already in flight are unaffected
                row["redo_units"] = redo(net, self.opt, dorm.scores, a.redo_tau, xs=dorm.last_xs if a.redo_init == "active" else None, max_frac=a.redo_max_frac); msg += f", ReDo reset {row['redo_units']}"
        row.update({k: v for k, v in st.items() if k.startswith("gns_")})
        if a.gns:
            msg += f", noise scale pg {st.get('gns_pg_B', float('nan')):,.0f} all {st.get('gns_all_B', float('nan')):,.0f}"
        row["update_seconds"] = time.time() - tu
        part("post")
        if parts:
            row["update_parts"] = parts
        return row, msg

    def eval_checkpoint(self, it, row, msg):
        """An eval iteration: score, save net-<it>.pt (and best.pt on a new best), grow the pool. Returns the message
        and whether --patience says to stop."""
        a = self.a
        ev = self.evaluate(it); row.update(ev)
        msg += f", vs Hard AI {ev['vs_hard']:.3f} (P0 {ev['vs_hard_p0']:.3f}, P1 {ev['vs_hard_p1']:.3f})"
        ck = os.path.join(a.out, f"net-{it:05d}.pt")
        self.save_policy(ck); self.save_ema(it)
        if not a.pool_fixed:
            self.pool.append(ck)
        score = ev.get("field_mean", ev["vs_hard"])
        if self.field:
            msg += f", field mean {ev['field_mean']:.3f}, worst {ev['field_min']:.3f} ({ev['field_worst']})"
        stop = False
        if score > self.best:
            self.best = score; self.save_policy(os.path.join(a.out, "best.pt"))
            if a.magnet_best:
                refresh_magnet(self.magnet, self.net)   # the magnet has no guesser head
            msg += " (best)"
            self.since_best = 0
        else:
            self.since_best += 1
            stop = a.patience > 0 and self.since_best >= a.patience and it >= a.min_iters
        return msg, stop

    def loop_stop(self, it, row):
        """--stop-main, --stop-exploiter: why this stage has trained enough ("goal", "stuck") or None; the numbers go into the logged row."""
        a = self.a
        if a.stop_main:
            rates = {o: self.recent.rate(o) for o in dict.fromkeys(self.pool) if self.group_of(o) == "snap"}
            why, v = loop_rule.main_verdict(it, rates, self.stop_hist, a.stop_main)
            if v is not None:
                self.stop_hist.append((it, v)); row["loop_value"], row["loop_worst"] = round(v, 4), round(min(rates.values()), 4)
            row["loop_open"] = sum(r is None or r < a.stop_main for r in rates.values())   # exploiters it does not hold yet
            return why
        name = self.field[0][0]
        if f"vs_{name}" in row:
            self.stop_hist.append((it, row[f"vs_{name}"]))
            return loop_rule.exploiter_verdict(it, self.stop_hist, a.stop_exploiter)
        return None

    # --- logging ----------------------------------------------------------------------------------------------
    def log_iteration(self, it, row, msg, game, res, labels, lw, lp_, paused):
        a = self.a
        row["games"]["agents"] = labels
        if paused:
            row["paused_s"] = paused
        row["hub"] = {kk: round(v, 3) if isinstance(v, float) else v for kk, v in game["hub_prof"].items()}
        if a.league_frac > 0 or a.group_mix:
            row["league_hard_share"] = labels.get("net vs hard", 0) / max(1, len(res))
            row["league_wr_hard"] = self.wr.get("builtin", float("nan"))
            # per opponent this iteration: [games, learner wins, learner's running win-rate estimate]
            short = lambda o: "hard" if o == "builtin" else os.path.relpath(o, "data/full").replace("\\", "/").removesuffix(".pt")
            row["league"] = {short(o): [lp_[o], lw[o], round(self.wr.get(o, float("nan")), 4)] for o in lp_}
        self.log.log(it, **row)
        print(msg + f"  [{time.time() - self.t0:.0f}s]", flush=True)

    # --- the loop ---------------------------------------------------------------------------------------------
    def run(self):
        a = self.a
        self.t0 = time.time()
        if a.resume and self.log.db is not None and self.log.db.on:
            raise SystemExit("--resume is for runs outside the run database (a restarted stage there starts from scratch)")
        self.pause()
        self.since_best, stop = 0, False
        done = self.load_state() if a.resume else 0
        if not done:
            self.first_eval()
        self.play_net = copy.deepcopy(self.net).eval()   # the weights the games in flight are played with

        paused = self.pause()
        pending = self.start_play(done + 1) if done < a.iters else None
        stage = ddspan.stage_name(a.out)
        for it in range(done + 1, a.iters + 1):
          # Datadog APM (python/ddspan.py, off unless data/full/DDTRACE exists): one trace per iteration
          with ddspan.span("train.iteration", resource=stage, root=True, stage=stage, iteration=it) as dds:
            self.set_lr(it)
            with ddspan.span("train.wait_games", iteration=it):
                game, res, rows, labels, lw, lp_ = self.take_games(pending)
            # The next iteration's games start now (opponents picked with these results), played with the weights
            # from before this update, which runs meanwhile; an eval iteration waits, since the hub plays one call at a time.
            do_eval = it % a.eval_every == 0 or it == a.iters
            pending = None
            if it < a.iters and not do_eval:
                paused += self.pause()
                pending = self.start_play(it + 1)
            with ddspan.span("train.update", iteration=it):
                row, msg = self.update(it, res, rows, game)
            del rows
            if do_eval:
                paused += self.pause()
                with ddspan.span("train.eval", iteration=it):
                    msg, stop = self.eval_checkpoint(it, row, msg)
            if do_eval and (a.stop_main or a.stop_exploiter):   # judged at the evals: best.pt, the EMA and the last net are then of this iteration
                self.stop_why = self.loop_stop(it, row); stop = stop or bool(self.stop_why)
                if self.stop_why:
                    row["loop_stop"] = self.stop_why
            if a.resume and do_eval and not stop:
                self.log_iteration(it, row, msg, game, res, labels, lw, lp_, paused); paused = 0.0   # logged before the state says it is done
                self.save_state(it)
            if pending is None and it < a.iters and not stop:
                paused += self.pause()
                pending = self.start_play(it + 1)
            if not (a.resume and do_eval and not stop):
                self.log_iteration(it, row, msg, game, res, labels, lw, lp_, paused)
            if dds is not None:
                ddspan.tags(dds, **iteration_tags(len(res), paused, game, row))
            paused = 0.0
            if stop:
                print(f"loop: {self.stop_why} at iteration {it}" if self.stop_why else f"no new best in {self.since_best} evals: stopping at iteration {it}", flush=True)
                break
        self.save_policy(os.path.join(a.out, "last.pt")); self.save_ema()
        self.log.finish()   # the stage is finished in the run database (it used to be inferred from last.pt by the supervisor)
        self.hub.close()

    def first_eval(self):
        a = self.a
        ev = self.evaluate(0); self.log.log(0, **ev)
        self.best = ev.get("field_mean", ev["vs_hard"]); self.save_policy(os.path.join(a.out, "best.pt"))
        print(f"iter 0: win rate vs Hard AI {ev['vs_hard']:.3f} (P0 {ev['vs_hard_p0']:.3f}, P1 {ev['vs_hard_p1']:.3f})"
              + (f", field mean {ev['field_mean']:.3f}, worst {ev['field_min']:.3f} ({ev['field_worst']})" if self.field else ""), flush=True)
        if a.stop_exploiter:
            self.stop_hist.append((0, ev[f"vs_{self.field[0][0]}"]))


def main(argv=None):
    Trainer(stream_config.parse(argv)).run()


if __name__ == "__main__":
    main()
