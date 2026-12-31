"""Evaluation games on the GPU hub (selfplay-hub, src/Yomi.Headless/SelfPlayHub.cs) instead of the Python bridge.

panel.py, ladder.py, char_breakdown.py and the round-end reader-vs-steady match (league_two_pop.head_to_head) play their
games here, and full_stream's in-training eval plans its matches with plan() below. Checked against the old Python
bridge on 2026-12-06 (two round-31/32 nets, every script): win rates agreed within sampling noise. Results before
then (panel.jsonl rows without "engine", data/full/ladder.json) are bridge games. The games are set up the same way (same
game seeds, balanced schedule, seats), but the moves are sampled on the GPU with other random numbers, so a hub
result is not the same games as a bridge result: compare numbers from one engine only.

    ev = HubEval()
    res = ev.play(("a.pt", 0), [("builtin", 0, 512, 11_000_000), (("b.pt", 1413), 1, 512, 12_000_000)])
    # -> per match, the result rows (game, seed, winner, turns, c0, c1, g0, g1) of the first net in seat 0 or 1
    ev.close()

Nets are (path, feature_limit): a limit zeroes the net's first-layer weights on the inputs from that column on,
which is the same as hiding those inputs from it (the steady population and old nets: 1413). The hub applies its
own feature limit only to the net in the learner slot, so the zeroed weights are what make limits work for
opponents too.
"""
import contextlib, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine
from hub import Hub, save_weights, RESULT_FIELDS

AGENTS = {"builtin", "aggro", "block", "throw", "greedy", "speed", "random"}


def split(jobs, workers):
    """Worker specs for jobs [(agent0, agent1, games, seed, cost)]: workers shared by expected work, at least one
    each; a job's seeds stay consecutive over its workers. Returns (specs, job index of each worker)."""
    work = np.array([j[2] * j[4] for j in jobs], dtype=float)
    nw = np.maximum(1, np.floor(work / work.sum() * workers)).astype(int)
    while nw.sum() < workers:
        nw[np.argmax(work / nw)] += 1
    specs, wjob = [], []
    for ji, (j, n_w) in enumerate(zip(jobs, nw)):
        n_w = min(n_w, j[2]); s0 = j[3]
        for k in range(n_w):
            n = j[2] // n_w + (1 if k < j[2] % n_w else 0)
            specs.append((j[0], j[1], n, s0)); wjob.append(ji); s0 += n
    return specs, np.array(wjob)


def plan(matches, workers, hard_cost=4.0, is_net=lambda o: not isinstance(o, str) or o not in AGENTS):
    """Hub specs for matches [(opponent, the learner's seat, games, first seed)] of the learner net against agents
    (builtin = Hard AI, scripted bots) or other nets, the games of each match split over workers by expected cost
    (Hard AI games about hard_cost net games of worker CPU, nets 1.3, bots 1). Returns (specs, learner seat per
    spec (-1: the learner plays every net seat), the opponent net per spec (None for an agent), match per spec).
    The trainer's in-training eval (full_stream) and the evaluation scripts (HubEval) both plan with this."""
    jobs = []
    for o, seat, n, s0, *_ in matches:
        if is_net(o):
            jobs.append(("net", "net", n, s0, 1.3))
        else:
            jobs.append(("net" if seat == 0 else o, o if seat == 0 else "net", n, s0, hard_cost if o == "builtin" else 1.0))
    specs, wjob = split(jobs, max(workers, len(jobs)))
    # a match's optional 5th element fixes a seat's character/gem for its games (engine options, e.g. "--c1 5 --g1 2"; see SelfPlayHub.ForceArgs)
    specs = [sp + (0.0, 0, matches[j][4]) if len(matches[j]) > 4 and matches[j][4] else sp for sp, j in zip(specs, wjob)]
    net_m = [is_net(m[0]) for m in matches]
    lseat = [int(matches[j][1]) if net_m[j] else -1 for j in wjob]
    opp = [matches[j][0] if net_m[j] else None for j in wjob]
    return specs, lseat, opp, wjob


def parse(spec):
    """'name=path[:limit]' -> (name, path, limit)."""
    name, rest = spec.split("=", 1)
    path, limit = rest.rsplit(":", 1) if rest.rsplit(":", 1)[-1].isdigit() else (rest, "0")
    return name, path, int(limit)


def public_inputs():
    """How many inputs a net has where the evaluation runs without the hidden hands: 2,521 with the two extra gems' inputs, 2,515 without (nets.GEM_NET)."""
    from nets import GEM_NET
    return GEM_NET if os.environ.get("YOMI_GEM_INPUTS") == "1" else GEM_NET - 6


@contextlib.contextmanager
def compact_engine(on):
    """While the hub starts: the settings with which it plays on the compact engine (SelfPlayHub.Engine.cs), which knows only the full set of inputs. The games are the same ones;
    the columns this process's encoder would not have get zero weights (HubEval.file). This process keeps its own settings: nets.load_sd reads them."""
    new = {"YOMI_ENGINE": "1", "YOMI_ORACLE": "1", "YOMI_GEM_INPUTS": "1"} if on else {}; old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                del os.environ[k]
            else:
                os.environ[k] = v


SHARE = None   # one_process.py: a dict, in which the evaluation hub stays open for the next scores with the same settings ("key", "hub", "dir", "files")


def let_go():
    """Closes the hub that is kept open."""
    import shutil
    if SHARE:
        kept = dict(SHARE); SHARE.clear(); kept["hub"].close(); shutil.rmtree(kept["dir"], ignore_errors=True)


class HubEval:
    def __init__(self, workers=24, k=64, exe=None):
        # Evaluation hubs take no remote workers (a test hub would grab the league's port; slow remotes only add a
        # tail to short calls). Set YOMI_HUB_LISTEN yourself to let them in.
        os.environ.setdefault("YOMI_HUB_LISTEN", "off")
        self.public = public_inputs() if os.environ.get("YOMI_EVAL_ENGINE") == "1" else 0   # 0: this process's own encoder
        self.shared = SHARE is not None
        with compact_engine(self.public):
            key = (exe or engine.exe_path(), sorted((k, v) for k, v in os.environ.items() if k.startswith(("YOMI_", "HUB_", "DD_")) and k != "YOMI_EVAL_ENGINE")) if self.shared else None   # all a hub reads when it starts
            if self.shared and SHARE.get("key") != key:
                let_go(); d = tempfile.mkdtemp(prefix="yomi-eval-"); SHARE.update(key=key, dir=d, files={}, hub=Hub(workdir=d, exe=exe))
            self.dir = SHARE["dir"] if self.shared else tempfile.mkdtemp(prefix="yomi-eval-")
            self.hub = SHARE["hub"] if self.shared else Hub(workdir=self.dir, exe=exe)
        self.F, self.A = self.hub.F, self.hub.A
        self.workers, self.k = workers, k
        self.files = SHARE["files"] if self.shared else {}
        self.models = []   # nets (path, limit) that stand in for the opponent in the look-ahead planner's copies (YOMI_MAIN_PLANNER=net:...,3,<count>)
        self.model_rows = 0   # decisions they made in the last call
        self.swap = None      # (net, any columns, not, ranges): decisions of `me` that this other net makes (SelfPlayHub.cs "swap", python/swap_test.py)
        self.thin = None      # (columns, share, characters, gems, moves of each character and gem): moves `me` plays less often (SelfPlayHub.cs "thin", python/thin_test.py)
        self.thin_rows = 0
        self.swap_share = 0.0   # the share of the learner's decisions it made in the last call

    def file(self, net):
        """The hub weights file of a net (path, limit), converted once."""
        path, limit = net; st = os.stat(path) if SHARE is not None else None; key = (path, limit, self.public, st and (st.st_mtime_ns, st.st_size, st.st_ino))   # the file as it is now: a kept hub outlives a new best.pt
        if key not in self.files:
            import torch
            from nets import load_sd
            sd = load_sd(path, self.public or self.F, "cpu")   # with the compact engine too, a net sees what it sees without: the inputs behind stay zero
            if self.public:
                w = sd["body.0.weight"]; sd["body.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], self.F - w.shape[1])], 1)
            sd = {k: v for k, v in sd.items() if not k.startswith("bel.")}
            if sd["body.0.weight"].shape[1] > self.F:
                raise SystemExit(f"{path}: {sd['body.0.weight'].shape[1]} inputs, the engine has {self.F}")
            if limit:
                if any(k.startswith(("act.", "ad.")) for k in sd):
                    raise SystemExit(f"{path}: a feature limit for a net with a move-feature head or adapters "
                                     "(they read the inputs directly); use --engine bridge")
                w = sd["body.0.weight"].clone(); w[:, limit:] = 0; sd["body.0.weight"] = w
            out = os.path.join(self.dir, f"net{len(self.files)}.bin")
            save_weights(sd, out)
            self.files[key] = out
        return self.files[key]

    def play(self, me, matches, seed=None):
        """Net `me` (path, limit) against each match's opponent, in one hub call. matches: [(opponent, my seat,
        games, first game seed)], opponent an agent name (builtin = Hard AI, or a scripted bot) or a net (path,
        limit). Returns per match the result rows (dicts), winner 0/1 = seat (-1: no winner)."""
        engine.hold_for_pause()
        for m in matches:
            if isinstance(m[0], str) and m[0] not in AGENTS:
                raise SystemExit(f"unknown agent {m[0]!r}")
        specs, lseat, opp, wjob = plan(matches, self.workers)
        lf = self.file(me)
        nets = {"learner": [lf, lf]}
        keys = [None if o is None else self.file(o) for o in opp]
        for kk in keys:
            if kk is not None:
                nets[kk] = [kk, kk]
        mk = [self.file(m) for m in self.models]
        nets.update({x: [x, x] for x in mk})
        swap = {}
        if self.swap:
            sf = self.file(self.swap[0]) + "#swap"; nets[sf] = [sf[:-5], sf]   # a key of its own: the same net may sit in another seat
            swap = {"swap": {"net": sf, "any": list(self.swap[1]), "not": bool(self.swap[2]), "ranges": [list(x) for x in self.swap[3]]}}
        if self.thin:
            swap["thin"] = dict(zip(("any", "share", "chars", "gems", "moves"), self.thin))
        r = self.hub._call({"cmd": "play", **({"models": mk} if mk else {}), **swap, "nets": nets, "k": self.k, "record": False, "feature_limit": 0,
                            "greedy": False, "seed": int(seed if seed is not None else matches[0][3]),
                            "rows": os.path.join(self.dir, "rows.bin"), "gather_frac": 0.5, "gather_ms": 0.5,
                            "profile": False, "rows_shm": True, "chunk": 64,
                            "specs": [[s[0], s[1], int(s[2]), int(s[3]), int(ls), kk] + ([0.0, 0, str(s[6])] if len(s) > 6 else []) for s, ls, kk in zip(specs, lseat, keys)]})
        self.model_rows = r.get("model_rows", 0)
        self.swap_share = r.get("swap_rows", 0) / max(1, r.get("learner_rows", 0))
        self.thin_rows = r.get("thin_rows", 0)
        out = [[] for _ in matches]
        for x in r["results"]:
            d = dict(zip(RESULT_FIELDS, x))
            out[wjob[d["worker"]]].append(d)
        for (o, seat, games, *_), rs in zip(matches, out):
            if len(rs) != games:
                raise RuntimeError(f"hub returned {len(rs)} of {games} games vs {o}")
        return out

    def close(self):
        if self.shared:
            return   # the next scores use it (let_go)
        self.hub.close()
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)


def rate(rows, seat):
    return float(np.mean([r["winner"] == seat for r in rows]))
