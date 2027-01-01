"""One place for the league's named nets, opponent sets, island layout and the standard training recipe.

Used by full_stream (--recipe), league_two_pop, panel, and (through the CLI below) the supervisor (python/yomi/supervisor.py), arm.sh and the
spec scripts. Paths are relative to the repo root, exactly as the scripts wrote them, and the pool functions look for
files relative to the current directory (run them from the repo root, as the scripts do).

    python python/registry.py base                  # BASE pool: the fixed old nets every pool starts with
    python python/registry.py field                 # the eval field, as full_stream --field arguments
    python python/registry.py recipe league         # the standard main-stage flags (also: full_stream --recipe league)
    python python/registry.py recipe exploiter      # an exploiter stage's flags (fixed pool, no magnet)
    python python/registry.py pool <island> <round> # a league round's training pool (BASE, the island's earlier mains
                                                    #   and exploiters, the other islands' finished mains)
    python python/registry.py arm-pool              # an A/B arm's pool (BASE, every finished A main/exploiter, B/C mains)
    python python/registry.py spec-pool <round>     # BASE and A's rounds 1..<round> (the spec scripts)
    python python/registry.py island <I> <key>      # an island's dir, seed, first (round) or anchor ("--anchor" or nothing)
Output is one space-separated line (LF only), for $(...) in bash.
"""
import fnmatch, glob, json, os, re, sys

F = "data/full"

# Named nets (paths relative to the repo root)
NETS = {
    "sp6": f"{F}/sp6/best.pt",
    "r04s": f"{F}/twopop/r04-steady-main/best.pt",
    "r04r": f"{F}/twopop/r04-reader-main/best.pt",
    "imitw": f"{F}/imitw/net.pt",
    "vshard": f"{F}/exp/vshard/last.pt",
    "sp1": f"{F}/sp1/last.pt",
    "sp2": f"{F}/sp2/last.pt",
    "sp2peak": f"{F}/sp2/net-00170.pt",
}
BASE = [NETS["sp6"], NETS["r04s"], NETS["r04r"]]   # in every training pool
BOTS = ["aggro", "block", "throw", "greedy", "speed"]
# The eval field during training (full_stream --field): scripted bots and old nets no league trains against, plus sp6
FIELD = BOTS + [f"imit={NETS['imitw']}", f"sp1={NETS['sp1']}", f"sp2peak={NETS['sp2peak']}", f"sp2last={NETS['sp2']}",
                f"sp6={NETS['sp6']}"]
# The held-out panel's net opponents (python/panel.py; besides Hard AI and the bots). None is in any training pool.
PANEL = {k: NETS[k] for k in ("imitw", "vshard", "sp1", "sp2")}

# Islands: directory, seed net (round 1), first round number, whether the reader is anchored to steady
NO_END = float("inf")   # as maxround and budget of the loops (2026-12-31, Cale: "the loops should just keep running"): they only stop when data/full/ISLANDS leaves them out
ISLANDS = {
    "A": dict(dir=f"{F}/twopop2", seed=None, first=27, anchor=True),
    "B": dict(dir=f"{F}/islandB", seed=NETS["sp6"], first=1, anchor=False),
    "C": dict(dir=f"{F}/islandC", seed=f"{F}/exp/vshard/last.pt", first=1, anchor=True),
    "D": dict(dir=f"{F}/fresh", seed=f"{F}/imitln/net.pt", first=1, anchor=True, isolated=True, elite=True, elite_exploit=True, no_shared=True),   # from round 44 (2026-12-22, Cale) S's regimen: the group pool with the elite set, exploiters from strong nets, no shared exploiters   # isolated: the new islands D, E, F exchange nothing; D, E still draw on BASE and the old islands A-C
    # F (2026-12-10, Cale): zero start, no Hard imitation, to see whether self-play bootstraps past Hard. Random LayerNorm net; isolated:
    # its pool is its own earlier rounds only (no BASE nets, no other islands) and its mains are in nobody else's pool;
    # E (2026-12-10, Cale): D's recipe again from another Hard-imitation net (new game seeds and net seed), to see whether imitation ends in the same place.
    "E": dict(dir=f"{F}/seedE", seed=f"{F}/imitE/net.pt", first=1, anchor=True, isolated=True),
    # G, H (2026-12-11, Cale): forks of E, to see whether the same run diverges: G starts from E's round-2 reader main, H from round 4,
    # each with fresh seeds, E's recipe and learning-rate position (data/full/lr-schedule-g|h.json start where E stood), and E's own
    # earlier rounds in the pool (inherit). Eight rounds each (Cale 2026-12-12), 16 since 2026-12-21 (Cale: both were still gaining); G's round n is E's round n+2, H's is E's n+4.
    "G": dict(dir=f"{F}/forkG", seed=f"{F}/seedE/r02-reader-main/best.pt", first=1, anchor=True, isolated=True, inherit=(f"{F}/seedE", 2), maxround=16),
    "H": dict(dir=f"{F}/forkH", seed=f"{F}/seedE/r04-reader-main/best.pt", first=1, anchor=True, isolated=True, inherit=(f"{F}/seedE", 4), maxround=16),
    # L (2026-12-12, Cale): AlphaStar's league: three mains from three random starts (the F recipe with seeds 1-3) in one league, so each plays the
    # others' rounds, a main exploiter each plus two league exploiters (restarted every round, against every main), and it also plays the finished mains of
    # D, E, F, G, H (share_all). Its nets went into no other pool until 2026-12-14; now its mains are guests of D, E, F, G, H every third round (guests()). Compare with F (same kind of start, isolated). Not scored by python/island_status.py:
    # the supervisor runs one L round per pass while "L" is in data/full/ISLANDS.
    "L": dict(dir=f"{F}/league", seed=f"{F}/randln/net.pt", first=1, anchor=False, isolated=True, nobase=True, share_all=True),
    # I (2026-12-15, Cale): F's start again (a random LayerNorm net, randln4: new weights, seed 4) with the character and gem adapters on from round 1
    # (data/full/adapt.reader-args: --char-adapters --adapter-rank 16,8, as D had them from round 24) and every current procedure: the AlphaStar mix,
    # reset exploiters, guests, the stopping rule. Isolated and nobase like F. Folder "adapt" (not island?: arm-pool globs island?/r*-main).
    "I": dict(dir=f"{F}/adapt", seed=f"{F}/randln4/net.pt", first=1, anchor=True, isolated=True, nobase=True),
    # J, K, M (2026-12-15, Cale): L's three mains as separate islands, history included (scripts/split_league.py moved league/rNN-mK-* to lmK/rNN-reader-*). Each continues its main (round 24 next) as a single-population,
    # F-style island with L's trainer options (data/full/lm1|2|3.reader-args), its own main exploiter, L's whole history (all L nets up to round 23) in its pool,
    # and its own lineage: guests from the other islands every third round, its mains guests of theirs. L stops training; its league exploiters are replaced
    # by cross-island exploiters.
    "J": dict(dir=f"{F}/lm1", seed=f"{F}/lm1/r23-reader-main/best.pt", first=1, anchor=False, isolated=True, nobase=True,
          inherit=[(f"{F}/lm2", 23), (f"{F}/lm3", 23), (f"{F}/league", 23)]),   # its own rounds 1-23 are in lm1; the siblings' and the league exploiters' are history it keeps
    "K": dict(dir=f"{F}/lm2", seed=f"{F}/lm2/r23-reader-main/best.pt", first=1, anchor=False, isolated=True, nobase=True,
          inherit=[(f"{F}/lm1", 23), (f"{F}/lm3", 23), (f"{F}/league", 23)]),   # its own rounds 1-23 are in lm2; the siblings' and the league exploiters' are history it keeps
    "M": dict(dir=f"{F}/lm3", seed=f"{F}/lm3/r23-reader-main/best.pt", first=1, anchor=False, isolated=True, nobase=True,
          inherit=[(f"{F}/lm1", 23), (f"{F}/lm2", 23), (f"{F}/league", 23)]),   # its own rounds 1-23 are in lm3; the siblings' and the league exploiters' are history it keeps
    # N (2026-12-17, Cale): the eight-gem island. E's round-23 main continued with the encoder's Orange and Diamond inputs (YOMI_GEM_INPUTS, six columns after the speed block: the public inputs are 2521 wide, so
    # --oracle-from 2521) and games that draw all eight gems (YOMI_GEMS8; about a quarter use Orange or Diamond). E's history (rounds 1-23) is its pool. No guests, no shared exploiters, in nobody's pool (python/nets.py
    # load_sd drops the gem columns when a consumer's encoder has none). Its panel plays the six base gems so it is comparable with the others.
    "N": dict(dir=f"{F}/gems8", seed=f"{F}/seedE/r23-reader-main/best.pt", first=1, anchor=True, isolated=True, gems8=True, no_shared=True, inherit=(f"{F}/seedE", 23)),
    # P, Q (2026-12-19, Cale): an A/B of the exploiter scheme. Both continue E's round-25 reader main at the LR floor with E's history as pool, 8 rounds each, in nobody's pool and no shared exploiters.
    # P keeps the current scheme (chunked random-start main exploiters); Q uses the old per-round exploiters, a new one every round started from the main it attacks (fast_exploit).
    # Stopped at P r10 and Q r6 (2026-12-23, Cale): the time goes to T against D and then to two islands.
    "P": dict(dir=f"{F}/exabP", seed=f"{F}/seedE/r25-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=10, inherit=(f"{F}/seedE", 25), random_exploit=True),   # random_exploit: keeps the old exploiter scheme (random starts), P for the comparison with Q, R for the one with P (Cale 2026-12-21)
    # R (2026-12-19, Cale): P's other arm: the same fork and exploiter scheme, but the league is played by groups with an elite set of strong, different nets from every island
    # (python/elite.py: hard / elite / snapshots / recent / self shares, data/full/GROUPMIX), not one hardness-weighted list that this stage's own checkpoints fill.
    "R": dict(dir=f"{F}/exabR", seed=f"{F}/seedE/r25-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=16, random_exploit=True, inherit=(f"{F}/seedE", 25), elite=True),
    "Q": dict(dir=f"{F}/exabQ", seed=f"{F}/seedE/r25-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=6, inherit=(f"{F}/seedE", 25), fast_exploit=True),
    # S (2026-12-21, Cale): can the group pool push past the best old nets? H's round-8 main (panel 0.877, the best with E's round 10) continued at the LR floor with R's group pool and an exploiter
    # that starts from a strong net, keeps training across rounds until its win rate against the main is flat or reaches 80%, and only then resets to the next strong net of the elite list. History: H's rounds and E's 1-4.
    "S": dict(dir=f"{F}/exabS", seed=f"{F}/forkH/r08-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=8, inherit=[(f"{F}/forkH", 8), (f"{F}/seedE", 4)], elite=True,
              elite_exploit=True),
    # T (2026-12-22, Cale): does an exploiter in the pool every round keep weaknesses from staying open? D's round-48 main continued with D's recipe, pool, history and current exploiter; the one difference: every
    # round's exploiter joins the pool, however strong it is (D: only at 70%, or at a plateau from 40%). T's round n compares with D's round 48+n.
    "T": dict(dir=f"{F}/exabT", seed=f"{F}/fresh/r48-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=60, budget=(9, 60000), apart=("U",), pool_of=("D", 49), gems8=17, elite=True, elite_exploit=True, every_exploiter=True),
    # U (2026-12-24, Cale): the alternating loop (python/loop_league.py) from T's round-8 main, with T's pool and history. T itself goes on with its fixed rounds from round 9 as the comparison.
    # budget=(first round, iterations): the two take turns so that both have trained the same number of iterations (a loop round can be six times a fixed one), and each stops when its own are used up;
    # apart: the other's nets are left out of this one's elite list, so that neither trains against the other.
    "U": dict(dir=f"{F}/exabU", seed=f"{F}/exabT/r08-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=NO_END, budget=(1, NO_END), apart=("T", "V"), pool_of=("T", 9), gems8=11, elite=True, loop=True, peers=("W", "X")),
    # V (2026-12-26, Cale: "yes, try with the opponent mix"): is U ahead of T because of its opponents? T's round-22 main continued with T's recipe, fixed rounds, pool, history and current exploiter; the one
    # difference: the main plays by U's shares (mix, picks: loop_league.py's --group-mix and --group-picks), 0.42 of the games against exploiters where T has 0.15. T is paused; the third number of the budget is
    # what T had trained, so that V takes T's turns next to U.
    "V": dict(dir=f"{F}/exabV", seed=f"{F}/exabT/r22-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=10, budget=(1, 24000, 14000), apart=("U",), pool_of=("T", 23), gems8=True,
              elite=True, elite_exploit=True, every_exploiter=True, mix="hard=0.08,elite=0.25,snap=0.42,recent=0.10,self=0.15", picks="elite=3,snap=6,recent=2"),
    # W and X (2026-12-26, Cale: AlphaStar as a basis, 2 or 3 islands each doing the loop, for more variety in opponents): loops like U that continue nets of two other families, N's round 13 (E's family)
    # and F's round 27 (from random weights). peers: while one of them trains, a loop's strong nets are its peers' mains and their exploiters are in its pool. The third number of the budget is what U had
    # trained when they started, so that the three take turns.
    "W": dict(dir=f"{F}/exabW", seed=f"{F}/gems8/r13-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=NO_END, budget=(1, NO_END, 20000), pool_of=("N", 14), gems8=True, elite=True, loop=True, peers=("U", "X")),
    "X": dict(dir=f"{F}/exabX", seed=f"{F}/zero/r27-reader-main/best.pt", first=1, anchor=True, isolated=True, no_shared=True, maxround=NO_END, budget=(1, NO_END, 20000), pool_of=("F", 28), gems8=True, elite=True, loop=True, peers=("U", "W")),
    # gems8=<round> (2026-12-25, Cale: "We need to add Orange and Diamond to our general training regime"): from that round the encoder has the Orange and Diamond inputs and games draw all eight gems (True: from round 1).
    "F": dict(dir=f"{F}/zero", seed=f"{F}/randln/net.pt", first=1, anchor=True, isolated=True, nobase=True),   # nobase: not even the BASE nets   # nobase: not even the BASE nets   # the fresh-start league (2026-12-09): LayerNorm imitation net
}


def gems8(I, n=None):
    """Whether island I trains with all eight gems in round n (None: the island at all)."""
    g = ISLANDS[I].get("gems8")
    return bool(g) and (g is True or n is None or n >= g)


def public_inputs(I, n=None):
    """How many inputs a net of island I may see in round n: the hidden-hand columns start there (--oracle-from)."""
    return 2521 if gems8(I, n) else 2515

STEADY_LIMIT = 1413   # steady populations see only the original inputs

# Training recipes: full_stream defaults that --recipe NAME sets (explicit flags still override). Keys are argparse
# dests. "league" is the main-stage recipe the A/B arms and spec tests use; "exploiter" a fixed-pool exploiter stage.
RECIPES = {
    "league": dict(hub=True, workers=24, hidden=1024, layers=3, gae_lambda=0.95, league_frac=0.4, league_uniform=0.3,
                   hard_frac=0.1, eval_scale=True, field=FIELD, eval_every=50, eval_games=512, oracle_from=2515,
                   belief_aux=0.5),
    "exploiter": dict(pool_only=True, pool_fixed=True, pool_frac=1.0, alpha=0.02, magnet_every=0, gae_lambda=0.95, ema=0.0),
}
RECIPES["league-nooracle"] = {k: v for k, v in RECIPES["league"].items() if k not in ("oracle_from", "belief_aux")}   # arm.sh NOORACLE=1


def recipe_argv(name):
    """A recipe as full_stream command-line flags (what --recipe NAME sets)."""
    out = []
    for k, v in RECIPES[name].items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            out.append(flag)
        elif isinstance(v, list):
            out += [flag, *v]
        else:
            out += [flag, str(v)]
    return out


# The pool functions answer "does this net exist" and "which stage folders match" from the database (tables nets and stages), not from the files
# (2026-12-18: the database is authoritative; until then python/yomi/pools.py swapped these two functions to check a mirror against the file version).
# The supervisor runs the catalog (nets in the stage folders into the table) before it builds a round's pool; `python registry.py ...` does it itself.
_cache = {"t": 0.0, "nets": {}, "stages": []}


def _load(ttl=3.0):
    import time
    if time.time() - _cache["t"] > ttl:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from yomi import db as D
        c = D.connect()
        _cache["nets"] = {r[0]: r[1] for r in c.execute("SELECT path, mtime FROM nets WHERE state='present'")}
        _cache["stages"] = [F + "/" + r[0] for r in c.execute("SELECT dir FROM stages")]
        _cache["done"] = {F + "/" + r[0] for r in c.execute("SELECT dir FROM stages WHERE status='done'")}
        _cache["state"] = {r[0]: (r[1] if r[1] is not None else 1) for r in c.execute("SELECT key, since FROM exploit_state")}   # exploiters that train across rounds: key -> first round
        _cache["snap"] = {}
        for stage, isl in c.execute("SELECT stage, island FROM snapshot_targets"):
            _cache["snap"].setdefault(F + "/" + stage, []).append(isl)
        c.close()
        _cache["t"] = time.time()
    return _cache


def use_fixture(nets=(), stages=(), snap=None, state=None, done=()):
    """For tests: answer the pool questions from these nets ({path: mtime} or paths), stage folders and snapshot targets instead of the database.
    Call with no arguments, or set `_cache["t"] = 0`, to go back to the database."""
    _cache.update(t=float("inf"), nets=dict(nets) if isinstance(nets, dict) else {n: 0 for n in nets}, stages=list(stages), snap=dict(snap or {}), state=dict(state or {}), done=set(done))


def refresh():
    """Run the database catalog and drop the cache: the next pool sees every net that exists now."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from yomi import db as D
    D.catalog()
    _cache["t"] = 0.0


def _exists(p):
    """A net file (.pt) exists when the nets table has it present; other paths are asked of the file system."""
    p = p.replace("\\", "/")
    return p in _load()["nets"] if p.endswith(".pt") else os.path.exists(p)


def _exploiter_since(d, name):
    """The first round of the exploiter `name` (reader-exploiter, league-exploiter1) of the league folder d when it trains across rounds (a row in the
    exploit_state table; was <d>/<name>.state), else None."""
    return _load()["state"].get(os.path.relpath(d, F).replace("\\", "/") + "/" + name)


def _glob(pattern):
    """Matches of a relative pattern, with forward slashes, sorted by name with round 100 after round 99: a pattern ending in .pt matches nets, any other matches stage folders."""
    pattern = pattern.replace("\\", "/")
    names = _load()["nets"] if pattern.endswith(".pt") else _load()["stages"]
    return sorted((n for n in names if fnmatch.fnmatch(n, pattern)), key=lambda n: re.sub(r"/r(\d\d)-", r"/r0\1-", n))


def active_islands(default=()):
    """The islands that train now: data/full/ISLANDS (set from the dashboard or scripts/islands.sh), or `default` when the file is not there."""
    try:
        return open(os.path.join(F, "ISLANDS")).read().split()
    except OSError:
        return list(default)


def spent(island):
    """Training iterations (exploiters and mains, every one of 2,048 games) of an island since the first round of its budget; without a budget None."""
    b = ISLANDS[island].get("budget")
    if not b:
        return None
    from yomi import db as D
    c = D.connect()
    n = c.execute("SELECT SUM(last_step) FROM stages WHERE dir LIKE ? AND round>=?", (os.path.relpath(ISLANDS[island]["dir"], F).replace("\\", "/") + "/r%", b[0])).fetchone()[0]
    c.close()
    return (n or 0) + sum(b[2:])   # a third number: what the island it takes over from had trained


def next_by_budget(cand, used=None):
    """Of islands that all have a budget, the one that has trained least (the loop first when level); None when one of them has none."""
    if not cand or any(not ISLANDS[i].get("budget") for i in cand):
        return None
    used = used or {i: spent(i) for i in cand}
    return min(cand, key=lambda i: (used[i], not ISLANDS[i].get("loop")))


def history_dirs(island):
    """The folders of the islands whose history this one continues (pool_of, and theirs)."""
    out, p = [], ISLANDS[island].get("pool_of")
    while p:
        out.append(ISLANDS[p[0]]["dir"]); p = ISLANDS[p[0]].get("pool_of")
    return out


def peers(island):
    """The other loops this one trains with, while at least one of them is switched on; else none."""
    p = ISLANDS[island].get("peers") or ()
    return p if set(p) & set(active_islands()) else ()


def peer_mains(island):
    """The peers' newest mains and the ones GUEST_BACK rounds earlier: the strong nets of a loop with peers. A peer without a round of its own counts with the net it starts from."""
    out = []
    for j in peers(island):
        m = [d + "/best.pt" for d in finished_mains(j)]
        out += [m[-1], *m[-1 - GUEST_BACK:-GUEST_BACK]] if m else [ISLANDS[j]["seed"]]
    return out


def finished_mains(island, last=None):
    """The finished reader mains of an island (folders with last.pt and best.pt in the nets table), oldest first, newest `last` of them if given."""
    ms = [m for m in _glob(ISLANDS[island]["dir"] + "/r*-reader-main") if _exists(m + "/last.pt") and _exists(m + "/best.pt")]
    return ms[-last:] if last else ms


def round_of(path):
    """The league round in a stage or net path (.../r07-reader-main/best.pt -> 7), or 0 when it has none. The one place that reads the round out of a name."""
    m = re.search(r"/r(\d+)-", str(path).replace("\\", "/"))
    return int(m.group(1)) if m else 0


HOLDOUT_FROM, HOLDOUT_EVERY = 9, 3   # 2026-12-14: from round 9 of a snapshot-taking island, every 3rd exploiter snapshot is kept out of every pool
HOLDOUT_UNTIL = F + "/fresh/r56-reader-main"   # 2026-12-23 (Cale): once this stage is done nothing is held out any more, and the snapshots held until then join the pools


def holdout_snapshots(d):
    """The exploiter snapshots of the island in d that no pool contains: of the snapshots taken from round HOLDOUT_FROM on (in round order, then
    folder name), every HOLDOUT_EVERY-th (the 3rd, 6th, ...). A snapshot's place in the order does not depend on later ones, so a round's pool is the same
    however many rounds exist. None on an island whose test is that every exploiter joins (T), and none anywhere once the stage HOLDOUT_UNTIL is done."""
    if HOLDOUT_UNTIL in _load().get("done", ()):
        return []
    if any(v.get("every_exploiter") and v["dir"] == d for v in ISLANDS.values()):
        return []
    snaps = sorted(p for p in _glob(f"{d}/r*-*exploiter*/snapshot.pt")
                   if round_of(p) >= HOLDOUT_FROM)
    return snaps[HOLDOUT_EVERY - 1::HOLDOUT_EVERY]


def finished_rounds(d, upto):
    """Rounds 1..upto of the league in d: each population's main (best.pt) and exploiter (last.pt), if there.
    (Until 2026-12-09 the scripts listed rounds with `seq -w 1 upto`, which pads to the width of upto: for upto < 10
    the names came out unpadded, r1-..., and matched nothing, so islands B and C trained rounds 2-5 without their own
    earlier rounds in the pool; fixed from each island's round 6.)"""
    if any(v.get("loop") and v["dir"] == d for v in ISLANDS.values()):   # the alternating loop (python/loop_league.py): several exploiters a round, those that beat the main left a snapshot
        out = [f"{d}/r{r:02d}-reader-main/best.pt" for r in range(1, upto + 1)] + [p for p in _glob(f"{d}/r*-*exploiter*/snapshot.pt") if round_of(p) <= upto]
        return [p for p in out if _exists(p)]
    out, held = [], set(holdout_snapshots(d))
    for r in range(1, upto + 1):
        for p in ("steady", "reader", "m1", "m2", "m3"):
            if _exists(f"{d}/r{r:02d}-{p}-main/best.pt"):
                out.append(f"{d}/r{r:02d}-{p}-main/best.pt")
            ex = f"{d}/r{r:02d}-{p}-exploiter"
            since = _exploiter_since(d, f"{p}-exploiter")
            if since is not None and r >= since:   # main exploiters that train across rounds: only their snapshots join
                if _exists(ex + "/snapshot.pt") and ex + "/snapshot.pt" not in held:
                    out.append(ex + "/snapshot.pt")
            elif _exists(ex + "/last.pt"):
                out.append(ex + "/last.pt")
    for r in range(1, upto + 1):   # league exploiters (island L)
        for k in (1, 2, 3):
            e = f"{d}/r{r:02d}-league-exploiter{k}"
            if r >= 3 and _exploiter_since(d, f"league-exploiter{k}") is not None:   # snapshot mode (from L round 3): only the snapshots taken at 70% join the pool
                if _exists(e + "/snapshot.pt") and e + "/snapshot.pt" not in held:
                    out.append(e + "/snapshot.pt")
            elif _exists(e + "/last.pt"):   # rounds 1-2: one fresh exploiter a round, all in the pool
                out.append(e + "/last.pt")
    return out


def pool_for(island, rnd, record=False, thin=True, elite=True):
    """The training pool of an island's round: BASE, its rounds before rnd, and the other islands' finished mains
    (migration)."""
    me = ISLANDS[island]
    pool = ([] if me.get("nobase") else list(BASE)) + finished_rounds(me["dir"], rnd - 1)
    inh = me.get("inherit")   # a fork: the parent's rounds up to the fork point are its own history (a list of (dir, last round) for J, K, M: their siblings and L's league exploiters)
    for d0, upto in ([] if not inh else [inh] if isinstance(inh[0], str) else inh):
        pool += finished_rounds(d0, upto)
    for j in ISLANDS:
        if j != island and not me.get("nobase") and not ISLANDS[j].get("isolated"):
            pool += [m + "/best.pt" for m in _glob(ISLANDS[j]["dir"] + "/r*-*-main") if _exists(m + "/last.pt")]
    if me.get("share_all"):   # the league island plays every other island's finished mains
        for j in ISLANDS:
            if j != island:
                pool += [m + "/best.pt" for m in _glob(ISLANDS[j]["dir"] + "/r*-reader-main") if _exists(m + "/last.pt")]
    if me.get("pool_of"):   # T: another island's whole pool as it was for one of its rounds (its history, guests and shared snapshots), without that island's elite list: its own is read below
        pool += [p for p in pool_for(*me["pool_of"], thin=thin, elite=False) if p not in pool]
    if elite and me.get("elite"):   # 2026-12-19: the elite set's members (every island's strong, different mains; python/elite.py writes data/full/elite/<island>.json each round)
        try:
            pool += [m["path"] for m in json.load(open(f"{F}/elite/{island}.json"))["members"] if _exists(m["path"])]
        except (OSError, ValueError, KeyError):
            pass
    if elite:
        for j in peers(island):   # the exploiters of the loops it trains with
            pool += [p for p in _glob(f"{ISLANDS[j]['dir']}/r*-*exploiter*/snapshot.pt") if p not in pool]
    g = guests(island, rnd, record)
    if thin:   # 2026-12-15: near-duplicate mains (python/yomi/thin.py) leave the draw of an island whose switch is on; guests and base nets stay
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from yomi import thin as T
        if T.switched_on(island):
            out = T.thinned_set()
            gs = {x.replace("\\", "/") for x in g}   # a net that is also a guest stays (guests are never thinned)
            pool = [p for p in pool if p in BASE or p.replace("\\", "/") not in out or p.replace("\\", "/") in gs]
    # 2026-12-15: shared exploiters (python/shared_exploiter.py): a snapshot joins the pool of each island it targeted
    for snap in _glob(f"{F}/xexp/e*-g*-c*/snapshot.pt"):
        if island in _load()["snap"].get(os.path.dirname(snap), []):   # table snapshot_targets: the islands a shared exploiter's snapshot joined
            pool.append(snap)
    have = {x.replace("\\", "/") for x in pool}   # J, K, M: a sibling's latest main is both in the history it inherits and a guest; a net counts once
    return without_sealed(pool + [x for x in g if x.replace("\\", "/") not in have])


def _key(p):
    return os.path.normpath(os.path.abspath(p)).replace("\\", "/").lower()


def sealed_paths():
    """The sealed panel members (python/panel_members.py): strong nets no pool or exploiter opponent list may contain, so the panel's win rates against them stay comparable."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from yomi.db import sealed_members
        return {_key(m["path"]) for m in sealed_members()}
    except Exception:
        return set()


def without_sealed(paths):
    s = sealed_paths()
    return [p for p in paths if not (isinstance(p, str) and _key(p) in s)] if s else list(paths)


# Cross-island migration (2026-12-12, Cale: pollinate without merging, so islands keep their own style). Every MIGRATE_EVERY-th round of an
# island, its pool also holds guests: from every island of another lineage the latest finished main and the one GUEST_BACK rounds earlier.
# In the other rounds the island evolves on its own. Lineages: a fork shares its parent's (G and H are E's).
LINEAGE = {"D": "D", "E": "E", "G": "E", "H": "E", "F": "F", "I": "I", "J": "J", "K": "K", "M": "M"}
MIGRATE_EVERY = 3
GUEST_BACK = 4


def _new_guests(island):
    """The guests an island would be sent now: from every island of another lineage the latest finished main and the one GUEST_BACK rounds earlier,
    and L's three mains the same way."""
    out = []
    for j, lin in LINEAGE.items():
        if lin == LINEAGE[island]:
            continue
        mains = [m for m in _glob(ISLANDS[j]["dir"] + "/r*-reader-main") if _exists(m + "/last.pt")]
        if mains:
            out += [mains[-1] + "/best.pt"]
            if len(mains) > GUEST_BACK:
                out += [mains[-1 - GUEST_BACK] + "/best.pt"]
    # (2026-12-15: L's three mains continue as the islands J, K, M, so they are in the loop above; L itself no longer trains.)
    return out


def guests(island, rnd, record=False):
    """Guests are permanent (2026-12-14, Cale): every MIGRATE_EVERY-th round sends new guests, and each set stays in the island's pool for all its later
    rounds. A set is whatever was the latest at its round, so it is stored in the database (table guests) the first time the supervisor builds that round
    (record=True); later rounds read it back. The files' state is only used to pick a new set."""
    if island not in LINEAGE:
        return []
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from yomi import db as D
    c = D.connect()
    have = {}
    for r, p in c.execute("SELECT round, path FROM guests WHERE island=? AND round<=? ORDER BY round, rowid", (island, rnd)):
        have.setdefault(r, []).append(p)
    if rnd % MIGRATE_EVERY == 0 and rnd not in have:
        fresh = _new_guests(island)
        if record and fresh:
            c.executemany("INSERT OR IGNORE INTO guests(island, round, path) VALUES(?,?,?)", [(island, rnd, p) for p in fresh]); c.commit()
        if fresh:
            have[rnd] = fresh
    out = []
    for r in sorted(have):
        out += [p for p in have[r] if p not in out]
    return out


def arm_pool():
    """An A/B arm's pool: BASE, every finished main (best.pt) and exploiter (last.pt) of island A, and B's and C's mains."""
    pool = list(BASE)
    for pat in (f"{F}/twopop2/r*-main", f"{F}/twopop2/r*-exploiter", f"{F}/island?/r*-main"):
        for d in _glob(pat):
            if _exists(d + "/last.pt"):
                pool.append(d + ("/last.pt" if d.endswith("exploiter") else "/best.pt"))
    return pool


def main(argv):
    cmd, rest = argv[0], argv[1:]
    if cmd in ("pool", "arm-pool", "spec-pool"):
        refresh()   # a net that finished a minute ago is in the pool
    if cmd == "base":
        out = BASE
    elif cmd == "field":
        out = FIELD
    elif cmd == "recipe":
        out = recipe_argv(rest[0])
    elif cmd == "pool":
        out = pool_for(rest[0], int(rest[1]))
    elif cmd == "arm-pool":
        out = arm_pool()
    elif cmd == "island":   # island <I> dir|seed|first|anchor (anchor: "--anchor" or nothing)
        v = ISLANDS[rest[0]].get(rest[1])
        out = ["--anchor"] if v is True else [] if v in (False, None) else [str(v)]
    elif cmd == "spec-pool":
        out = BASE + finished_rounds(ISLANDS["A"]["dir"], int(rest[0]))
    else:
        sys.exit(__doc__)
    sys.stdout.buffer.write((" ".join(out) + "\n").encode())   # LF only: bash word-splits it


if __name__ == "__main__":
    main(sys.argv[1:] or ["help"])
