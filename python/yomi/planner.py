"""How settled each island is, from four signals measured round by round with 95% confidence intervals, and which island to train next.

  python -m yomi plan [--islands D E F G H] [--json out.json]     # table
  python -m yomi plan plan --islands F E G H                      # island letters to train this pass, least settled first (settled ones left out)

Signals, each an estimate of change with a 95% half-width (the data's own noise: binomial errors of the games behind it, or the residual scatter of the round series):
  matchup   real change of the character matchup table per cell, per round (python/matchup_drift.py), the excess of mean z^2 over noise pooled over 3 rounds
  selfplay  how far the net still beats its own previous round's main during training: win rate - 0.5 over the last half of each round, pooled over 3 rounds
  exploit   the exploiter win rate against the main. While the exploiter resets (every island since 2026-12-15) its win rate climbs from a fresh net and drops at each reset,
            so the raw slope over rounds says little; from 2026-12-16 the signal is the change per round at the SAME chunk age: win rate at the end of each round's chunk =
            a level per chunk number (1st chunk after a reset, 2nd, ...) + a slope per round, fitted over the last 12 rounds (needs 6 rounds and a chunk number seen twice).
            Rising = the main gets easier to exploit. Every round with a chunk counts, so it needs no finished cycle (the time to reach 70%, used 12-15 to 12-16, did).
            Islands without the chunk record keep the raw slope over the last 6 rounds.
  panel     the held-out panel mean: slope per round over the last 6 rounds
The score of a signal is (|estimate| + half-width) / margin: the largest change the data cannot rule out, in units of the change we still call flat
(MARGIN, a decision). Score <= 1 for all four means "flat enough with 95% confidence"; the island's score is the largest. A noisy or short series has a wide
interval, so it is unsettled for lack of evidence, never settled by luck. An island needs at least 6 finished rounds. The plan puts unsettled
islands first by their score and drops settled ones.
"""
import argparse, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # python/ (registry.py)
import registry

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # python/
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # python/yomi/planner.py -> the repo
ISL = {"D": "fresh", "E": "seedE", "F": "zero", "G": "forkG", "H": "forkH", "L": "league", "I": "adapt", "J": "lm1", "K": "lm2", "M": "lm3", "N": "gems8", "P": "exabP", "Q": "exabQ", "R": "exabR", "S": "exabS", "T": "exabT", "U": "exabU", "V": "exabV", "W": "exabW", "X": "exabX"}   # L: three mains (m1 m2 m3) per round, scored together
L_POPS = ("m1", "m2", "m3")
# Margins: the largest change per round that still counts as flat (a decision, not a measurement). An island is settled when, for every signal, the
# 95% interval of its change lies inside the margin: |estimate| + half-width <= margin. A wide interval (noisy or few rounds) therefore counts as unsettled.
MARGIN = dict(matchup=0.005, selfplay=0.04, exploit=0.005, panel=0.004, tte=40)   # tte: iterations per round (one 400-iteration chunk in ten rounds)
MIN_ROUNDS = 6; MAX_REPEAT = 3
# What each signal is called and measured in: the dashboard shows these, taken from here (python/dashboard.py settledness), so the card cannot drift from the score.
LABELS = dict(matchup=("Matchups", "per cell, per round", "Matchups"), selfplay=("Self-play", "win rate above 0.5", "Self-play"), exploit=("Exploiter win rate", "per round, same chunk age", "Exploiter"),
              tte=("Time to exploit", "iterations, per round", "Exploiter"), panel=("Sealed score", "per round", "Sealed score"))   # (name, unit, column heading)


def slots(sig, ratios):
    """The four columns of an island's score, in order: matchup, self-play, the exploiter signal (time to exploit once the island has it, else the win-rate
    slope), panel; each with its label, unit, margin, value (estimate, half-width) and ratio. status() scores exactly these four."""
    ex = "tte" if "tte" in sig else "exploit"
    return [dict(key=k, label=LABELS[k][0], unit=LABELS[k][1], head=LABELS[k][2], margin=MARGIN[k], value=sig.get(k), ratio=ratios.get(k)) for k in ("matchup", "selfplay", ex, "panel")]


def peers(p):
    """The main stages of one round: the path itself, or for island L (m1) the three mains."""
    return [p.replace("-m1-main", f"-{q}-main") for q in L_POPS] if p.endswith("-m1-main") else [p]


def reader_runs(d):
    """{round: path of the round's (first) main}; for L only rounds in which all three mains finished."""
    out = {}
    pat = "r*-m1-main" if d == "league" else "r*-reader-main"
    for p in glob.glob(os.path.join(ROOT, "data", "full", d, pat)):
        if all(os.path.exists(os.path.join(q, "last.pt")) for q in peers(p)):
            out[registry.round_of(p)] = p
    return out


def matchup_drift(d, rounds):
    """{round: real change per cell vs the previous round}, as in python/matchup_drift.py (all game types pooled)."""
    T = {}
    for r, p0 in rounds.items():
        M = T.setdefault(r, {})
        for p in peers(p0):
          for line in open(os.path.join(p, "metrics.jsonl")):
            if '"step"' in line:
                for k, v in json.loads(line).get("games", {}).get("matchups", {}).items():
                    c = M.setdefault(k, [0, 0]); c[0] += v[1]; c[1] += v[2]
    return _drift_from(T)


def _drift_from(T):
    """{round: (mean z^2, noise sd, spread)} from {round: {"A|B": [wins A, wins B]}}."""
    chars = sorted({c for M in T.values() for k in M for c in k.split("|")}); ix = {c: i for i, c in enumerate(chars)}; n = len(chars)
    def tab(M):
        W = np.zeros((n, n)); G = np.zeros((n, n))
        for k, (x0, x1) in M.items():
            i, j = (ix[c] for c in k.split("|")); W[i, j] += x0; W[j, i] += x1; G[i, j] += x0 + x1; G[j, i] += x0 + x1
        return W, G
    out = {}; prev = None
    for r in sorted(T):
        W, G = tab(T[r])
        if prev and prev[0] == r - 1:
            m = np.triu((G > 30) & (prev[2] > 30), 1); p, p0 = W[m] / G[m], prev[1][m] / prev[2][m]
            v = p * (1 - p) / G[m] + p0 * (1 - p0) / prev[2][m]
            out[r] = (float(np.mean((p - p0) ** 2 / v)), float(np.sqrt(np.mean(v))), float(np.sqrt(2.0 / m.sum())))   # mean z^2, noise sd per cell, its spread under no change
        prev = (r, W, G)
    return out


def selfplay_gain(d, rounds):
    """{round: win rate against the previous round's main during the last half of the round, minus 0.5}."""
    out = {}
    for r, p0 in rounds.items():
        if r - 1 not in rounds:
            continue
        g = w = 0
        for p in peers(p0):   # each main against its own previous round
            pop = "m1" if "-m1-main" in p else "m2" if "-m2-main" in p else "m3" if "-m3-main" in p else "reader"
            key = f"{d}/r{r - 1:02d}-{pop}-main/best"; rows = [json.loads(l) for l in open(os.path.join(p, "metrics.jsonl")) if '"league"' in l]
            rows = rows[len(rows) // 2:]
            for o in rows:
                v = o["league"].get(key)
                if v:
                    g += v[0]; w += v[1]
        if g >= 200:
            out[r] = (w / g - 0.5, g)
    return out


def panel_and_exploit(d, letter):
    pan = {}; ex = {}
    pp = os.path.join(ROOT, "data", "full", "panel.jsonl")
    acc = {}
    for line in open(pp):
        o = json.loads(line); m = re.match(rf"^{letter}-r(\d+)$", o.get("tag", ""))
        nm = str(o.get("name", ""))
        if m and (nm.endswith("r") or (letter == "L" and re.search(r"m[123]$", nm))) and isinstance(o.get("sealed"), (int, float)):
            acc.setdefault(int(m.group(1)), {})[nm] = o["sealed"]
    pan = {r: float(np.mean(list(v.values()))) for r, v in acc.items() if letter != "L" or len(v) == 3}   # L: the mean over its three mains
    lp = os.path.join(ROOT, "data", "full", d + ".log")
    txt = open(lp).read() if os.path.exists(lp) else ""
    if letter == "L":
        by = {}
        for m in re.finditer(r"round (\d+): exploiter vs m[123] best ([\d.]+)", txt):
            by.setdefault(int(m.group(1)), []).append(float(m.group(2)))
        ex = {r: float(np.mean(v)) for r, v in by.items() if len(v) == 3}
    else:
        for m in re.finditer(r"round (\d+): exploiter vs reader best ([\d.]+)", txt):
            ex[int(m.group(1))] = float(m.group(2))
    return pan, ex


# ---- the same four readers over the SQLite mirror (python/yomidb.py), 2026-12-13: no file scanning, no last.pt counting ----
FULL = os.path.join(ROOT, "data", "full")


def _rel(p):
    return os.path.relpath(p, FULL).replace(os.sep, "/")


def reader_runs_db(db, d):
    out = {}
    pop = "m1" if d == "league" else "reader"
    rows = db.execute("SELECT round, dir FROM stages WHERE dir LIKE ? AND role='main' AND pop=? AND status='done'", (d + "/r%", pop)).fetchall()
    for r, rel in rows:
        p = os.path.join(FULL, rel)
        if all(db.execute("SELECT 1 FROM stages WHERE dir=? AND status='done'", (_rel(q),)).fetchone() for q in peers(p)):
            out[r] = p
    return out


def matchup_drift_db(db, d, rounds):
    T = {}
    for r, p0 in rounds.items():
        M = T.setdefault(r, {})
        for p in peers(p0):
            for a, b, wa, wb in db.execute("SELECT m.a, m.b, m.wins_a, m.wins_b FROM stage_matchups m JOIN stages s ON s.id=m.stage_id WHERE s.dir=? AND m.label='all'", (_rel(p),)):
                c = M.setdefault(f"{a}|{b}", [0, 0]); c[0] += wa; c[1] += wb
    return _drift_from(T)


def selfplay_gain_db(db, d, rounds):
    out = {}
    for r, p0 in rounds.items():
        if r - 1 not in rounds:
            continue
        g = w = 0
        for p in peers(p0):
            pop = "m1" if "-m1-main" in p else "m2" if "-m2-main" in p else "m3" if "-m3-main" in p else "reader"
            key = f"{d}/r{r - 1:02d}-{pop}-main/best"
            sid = db.execute("SELECT id FROM stages WHERE dir=?", (_rel(p),)).fetchone()
            if not sid:
                continue
            steps = [x[0] for x in db.execute("SELECT DISTINCT step FROM league_play WHERE stage_id=? ORDER BY step", (sid[0],))]
            half = steps[len(steps) // 2:]
            if not half:
                continue
            for gg, ww in db.execute("SELECT games, wins FROM league_play WHERE stage_id=? AND opp=? AND step>=? AND games>0", (sid[0], key, half[0])):
                g += gg; w += ww
        if g >= 200:
            out[r] = (w / g - 0.5, g)
    return out


def panel_and_exploit_db(db, d, letter):
    # 2026-12-21 (Cale): the sealed score, not the old panel mean. Scores compare within a panel generation, so the newest generation with 4 rounds of this island is used
    from yomi.db import sealed_rows
    gens = {}
    for _, tag, nm, _, pm, g in sealed_rows(db, "tag LIKE ?", (f"{letter}-r%",)):
        m = re.match(rf"^{letter}-r(\d+)$", tag or "")
        if m and (str(nm).endswith("r") or (letter == "L" and re.search(r"m[123]$", str(nm)))) and isinstance(pm, (int, float)):
            gens.setdefault(int(g), {}).setdefault(int(m.group(1)), {})[str(nm)] = pm
    enough = [g for g in gens if len(gens[g]) >= 4] or list(gens)
    acc = gens[max(enough)] if enough else {}
    pan = {r: float(np.mean(list(v.values()))) for r, v in acc.items() if letter != "L" or len(v) == 3}
    ex = {}
    by = {}
    for r, pop, best in db.execute("SELECT round, pop, best FROM exploit_results WHERE island=?", (letter,)):
        if letter == "L":
            if re.match(r"m[123]$", pop):
                by.setdefault(r, []).append(best)
        elif pop == "reader":
            ex[r] = best
    if letter == "L":
        ex = {r: float(np.mean(v)) for r, v in by.items() if len(v) == 3}
    return pan, ex


Z = 1.96
SIGMA0 = dict(exploit=0.0114, panel=0.0062, tte=280)   # tte: iterations (0.7 of a 400-iteration chunk)   # per-round noise of the exploiter win rate (D's plateau, rounds 15-29) and of the sealed score (sampling: 6 mains x 1,024 games; 0.0044 for rows from 2026-12-21, with 2,048); a floor on the residual sd of short windows
WINDOW = 3          # rounds pooled for the matchup and self-play estimates
SLOPE_ROUNDS = 6    # rounds in the slope fits
TTE_ROUNDS = 12     # rounds of finished exploiter cycles in the time-to-exploit fit
TTE_MIN = 4         # cycles it needs


def tte_cycles_db(db, letter):
    """[(round the cycle ended, iterations it took)] of the exploiters that reset (round_stats <pop>_exploit_chunks: 1, 2, ... then back to 1 at the reset;
    <pop>_exploit_iters from 2026-12-15, before it each chunk was 400 iterations)."""
    pops = L_POPS if letter == "L" else ("reader",)
    out = []
    for pop in pops:
        ch = {r: v for r, v in db.execute("SELECT round, value FROM round_stats WHERE island=? AND key=?", (letter, f"{pop}_exploit_chunks"))}
        it = {r: v for r, v in db.execute("SELECT round, value FROM round_stats WHERE island=? AND key=?", (letter, f"{pop}_exploit_iters"))}
        for r in sorted(ch):
            if r + 1 in ch and ch[r + 1] <= ch[r]:
                out.append((r, it.get(r, ch[r] * 400)))
    return sorted(out)


def tte_slope(cycles, r):
    """(chunks per round, half-width of its 95% interval) over the cycles that ended in the last TTE_ROUNDS rounds up to r; None if fewer than TTE_MIN."""
    pts = [(x, y) for x, y in cycles if r - TTE_ROUNDS < x <= r]
    if len(pts) < TTE_MIN or len({x for x, _ in pts}) < 3:
        return None
    xs = np.array([p[0] for p in pts], float); y = np.array([p[1] for p in pts], float)
    c = np.polyfit(xs, y, 1)
    sd = max(float(np.std(y - np.polyval(c, xs), ddof=2)), SIGMA0["tte"])
    return float(c[0]), Z * sd / float(np.sqrt(((xs - xs.mean()) ** 2).sum()))


AGE_ROUNDS = 12     # rounds in the same-age exploiter fit
AGE_MIN = 6         # observations it needs


def age_obs_db(db, letter):
    """{round: (chunk number within the reset cycle, the exploiter's win rate at the end of the chunk)} from round_stats (<pop>_exploit_chunks, <pop>_exploit_last): the
    exploiters that reset every cycle, one observation per round (the main exploiter of the single reader population; L's three: the mean win rate by chunk number)."""
    out = {}
    for pop in (L_POPS if letter == "L" else ("reader",)):
        ch = {r: v for r, v in db.execute("SELECT round, value FROM round_stats WHERE island=? AND key=?", (letter, f"{pop}_exploit_chunks"))}
        la = {r: v for r, v in db.execute("SELECT round, value FROM round_stats WHERE island=? AND key=?", (letter, f"{pop}_exploit_last"))}
        starts = {r for r, in db.execute("SELECT round FROM round_stats WHERE island=? AND key=?", (letter, f"{pop}_exploit_start"))}   # rounds whose exploiter began from a strong net
        strong = False
        for r in sorted(ch):
            strong = r in starts or (strong and ch[r] > 1)
            if r in la and pop in ("reader", "m1"):
                out[r] = (int(ch[r]) + (STRONG if strong else 0), float(la[r]))
    return out


STRONG = 1000   # 2026-12-21: added to the chunk number of an exploiter that started from a strong net, so its chunks are a level of their own beside the random starts' (0.7 against 0.15 at chunk 1)


def same_start(ex, age, r):
    """(series, its last round) for the raw slope of the exploiter's win rate up to r, over rounds with one kind of start: the current kind once it has 4 rounds, until then the
    rounds before the change (the jump from a random to a strong start is not the main getting easier to exploit)."""
    kind = lambda x: age[x][0] > STRONG if x in age else False
    xs = sorted(x for x in ex if x <= r)
    cut = next((i for i in range(len(xs) - 1, 0, -1) if kind(xs[i]) != kind(xs[i - 1])), 0)
    use = xs[cut:] if len(xs) - cut >= 4 or not cut else xs[:cut]
    return {x: ex[x] for x in use}, (use[-1] if use else r)


def age_slope(obs, r):
    """(change of the exploiter's win rate per round at the same chunk age, half-width of its 95% interval) over the last AGE_ROUNDS rounds up to r:
    win rate = a level per chunk number + b * round, least squares (2026-12-16, Cale: a smoother and earlier signal than the time to reach 70%, which
    needs a finished cycle: every round with a chunk contributes, the reset cycle's rise from a fresh net is taken out by the per-age levels).
    None if fewer than AGE_MIN rounds, or no chunk number seen twice."""
    pts = [(x, *obs[x]) for x in range(r - AGE_ROUNDS + 1, r + 1) if x in obs]
    ages = sorted({k for _, k, _ in pts})
    if len(pts) < AGE_MIN or all(sum(1 for _, k, _ in pts if k == a) < 2 for a in ages):
        return None
    X = np.array([[1.0 if k == a else 0.0 for a in ages] + [float(x - r)] for x, k, _ in pts]); y = np.array([w for _, _, w in pts])
    if np.linalg.matrix_rank(X) < X.shape[1] or len(pts) - X.shape[1] < 2:
        return None
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    sd = max(float(np.sqrt(((y - X @ beta) ** 2).sum() / (len(pts) - X.shape[1]))), SIGMA0["exploit"])
    return float(beta[-1]), Z * sd * float(np.sqrt(np.linalg.inv(X.T @ X)[-1, -1]))


def slope_ci(series, r, name, k=SLOPE_ROUNDS):
    """(slope per round, half-width of its 95% interval) over the last k rounds up to r; None if fewer than 4 rounds."""
    xs = [x for x in range(r - k + 1, r + 1) if x in series]
    if len(xs) < 4:
        return None
    y = np.array([series[x] for x in xs]); c = np.polyfit(xs, y, 1)
    sd = max(float(np.std(y - np.polyval(c, xs), ddof=2)), SIGMA0[name])
    return float(c[0]), Z * sd / float(np.sqrt(sum((x - np.mean(xs)) ** 2 for x in xs)))


SOURCE = "files"   # "db": read the SQLite mirror (python/yomidb.py) instead of the files


def estimates(letter):
    """Per round, the four signals as (estimate, half-width of its 95% interval), each over the last few rounds up to that round."""
    d = ISL[letter]
    if SOURCE == "db":
        from yomi import db as yomidb
        db = yomidb.connect(); rounds = reader_runs_db(db, d)
        md, sp = matchup_drift_db(db, d, rounds), selfplay_gain_db(db, d, rounds); pan, ex = panel_and_exploit_db(db, d, letter); cyc = tte_cycles_db(db, letter); age = age_obs_db(db, letter)
    else:
        rounds = reader_runs(d)
        md, sp = matchup_drift(d, rounds), selfplay_gain(d, rounds); pan, ex = panel_and_exploit(d, letter); cyc = []; age = {}
    out = {}
    for r in sorted(rounds):
        sig = {}
        W = [x for x in range(r - WINDOW + 1, r + 1) if x in md]
        if len(W) == WINDOW:   # real change per cell: sqrt(noise^2 * excess z^2), the excess pooled over the window
            z2 = np.mean([md[x][0] for x in W]); sd = np.mean([md[x][1] for x in W]); tol = np.mean([md[x][2] for x in W]) / np.sqrt(WINDOW)
            est = sd * np.sqrt(max(0.0, z2 - 1)); hi = sd * np.sqrt(max(0.0, z2 - 1 + Z * tol))
            sig["matchup"] = (float(est), float(hi - est))
        W = [x for x in range(r - WINDOW + 1, r + 1) if x in sp]
        if len(W) == WINDOW:   # win rate against the previous round's main, pooled over the window
            G = sum(sp[x][1] for x in W); gain = sum(sp[x][0] * sp[x][1] for x in W) / G
            sig["selfplay"] = (float(gain), float(Z * 0.5 / np.sqrt(G)))
        for name, s in (("exploit", ex), ("panel", pan)):
            c = slope_ci(*(same_start(s, age, r) if name == "exploit" else (s, r)), name)
            if c:
                sig[name] = c
        t = age_slope(age, r)
        if t:   # the exploiter resets: its win rate follows the reset cycle, so the change at the same chunk age stands in for the raw slope
            sig["exploit"] = t
        out[r] = sig
    return rounds, out


def status(letter):
    rounds, est = estimates(letter)
    if not rounds:
        return dict(island=letter, rounds=0, settled=False, score=None, history={}, last_round=None)
    hist = {}
    for r, sig in est.items():
        ub = {k: (max(v[0], 0.0) if k == "exploit" else abs(v[0])) + v[1] for k, v in sig.items()}   # the largest change the data cannot rule out; a FALLING exploiter win rate (harder to exploit) is not change that unsettles an island (2026-12-17)
        hist[r] = dict(signals={k: list(v) for k, v in sig.items()}, ratios={k: ub[k] / MARGIN[k] for k in ub},
                       score=max(ub[k] / MARGIN[k] for k in ub) if len(ub) == 4 else None)   # matchup, selfplay, panel, and exploit or tte
    rs = sorted(rounds); s = hist.get(rs[-1], {}).get("score")
    return dict(island=letter, rounds=len(rs), last_round=rs[-1], settled=len(rs) >= MIN_ROUNDS and s is not None and s <= 1, score=s, history=hist)


def plan_order(islands, source="db"):
    """Island letters to train, least settled first (settled ones left out); an unscored island (too few rounds) counts as the least settled."""
    global SOURCE
    SOURCE = source
    if source == "db":
        from yomi import db as yomidb; yomidb.connect()
    live = [s for s in (status(i) for i in islands if i in ISL) if not s["settled"]]
    top = float(np.max([s["score"] for s in live if s["score"] is not None] or [1.0]))   # 2026-12-21 (Cale) the largest again (2026-12-17 to 12-21 the median); 2026-12-15 (Cale): an island with no score yet counts as the least settled, it does not jump the queue
    live.sort(key=lambda s: -(s["score"] if s["score"] is not None else top))
    return [s["island"] for s in live]


def weights(islands, source="db", power=None):
    """Unsettled islands with their selection weight: score ** power (power 1 = in proportion to unsettledness; data/full/PLANPOWER or YOMI_PLAN_POWER
    sets it, e.g. 0.5 flattens a very unsettled island's lead). An island with no score yet (too few rounds) gets the weight of the least settled scored island
    (2026-12-15, Cale: it competes by score like the others; before, it was trained first until it had 6 rounds)."""
    global SOURCE
    SOURCE = source
    if source == "db":
        from yomi import db as yomidb; yomidb.connect()
    if power is None:
        try:
            power = float(os.environ.get("YOMI_PLAN_POWER") or open(os.path.join(ROOT, "data", "full", "PLANPOWER")).read().split()[0])
        except (OSError, ValueError, IndexError):
            power = 1.0
    got = [(i, status(i)) for i in islands if i in ISL]
    got = [(i, s) for i, s in got if not s["settled"]]
    top = float(np.max([s["score"] for _, s in got if s["score"] is not None] or [1.0]))   # 2026-12-21 (Cale: N was not scheduled enough to get scored): the least settled scored island again; 2026-12-17 (Cale: the new eight-gem island should take about an eighth of the rounds): the median score, not the largest (island I's 20 would have given a new island 40%)
    return [(i, max(s["score"] if s["score"] is not None else top, 1e-9) ** power) for i, s in got]


def pick(islands, rng=None, source="db", picked=()):
    """The island to train next: a random unsettled island with probability proportional to its weight (2026-12-13, Cale: variety instead of always the
    least settled; an island with no score yet weighs as much as the least settled scored one since 2026-12-15). Returns (island, shares)."""
    import random
    rng = rng or random
    w = weights(islands, source)
    if not w:
        return None, {}
    tot = sum(x for _, x in w)
    shares = {i: x / tot for i, x in w}
    r = rng.random() * tot
    for i, x in w:
        r -= x
        if r <= 0:
            return i, shares
    return w[-1][0], shares


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", nargs="?", default="table"); ap.add_argument("--islands", nargs="*", default=list(ISL)); ap.add_argument("--json", default=""); ap.add_argument("--picked", nargs="*", default=[]); ap.add_argument("--source", default="db", choices=["files", "db"])
    a = ap.parse_args()
    global SOURCE; SOURCE = a.source
    if a.source == "db":
        from yomi import db as yomidb; yomidb.connect()   # bring the mirror up to date first (incremental)
    S = [status(i) for i in a.islands if i in ISL]
    if a.cmd == "plan":
        live = [s for s in S if not s["settled"]]
        top = max([s["score"] for s in live if s["score"] is not None] or [1.0])   # an unscored island (too few rounds) counts as the least settled
        live.sort(key=lambda s: -(s["score"] if s["score"] is not None else top))
        print(" ".join(s["island"] for s in live)); return
    for s in S:
        print(f"== {s['island']} ({ISL[s['island']]}): {s['rounds']} rounds, {'SETTLED' if s['settled'] else 'unsettled'}, score {'-' if s['score'] is None else round(s['score'], 2)}  (<= 1: flat within the margins {MARGIN})")
        for r in sorted(s["history"])[-5:]:
            h = s["history"][r]; f = lambda k: "         -         " if k not in h["signals"] else f"{h['signals'][k][0]:+.4f}+-{h['signals'][k][1]:.4f} ({h['ratios'][k]:4.1f})"
            print(f"   round {r:2d}: matchup {f('matchup')}  selfplay {f('selfplay')}  exploit {f('tte') if 'tte' in h['signals'] else f('exploit')}{' (tte, iterations)' if 'tte' in h['signals'] else ''}  panel {f('panel')}  score {'  -  ' if h['score'] is None else format(h['score'], '5.2f')}")
    if a.json:
        json.dump(S, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
