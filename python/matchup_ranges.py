"""What each character matchup is worth, and how far exploiters open it, from the loops' own training games (2026-12-30, Cale: "regularly report the estimated matchup values, bounded by exploiter
evidence"). No games of its own: the run database (table stage_matchups) has everything, so the numbers are new after every round. On the dashboard: /api/matchupranges, web/src/MatchupRanges.svelte.

Estimate: the loops' mains against themselves over their last ROUNDS main rounds, each loop counting the same. Range: an exploiter that attacks one character C of a main plays every character A
against it. What it wins is an upper limit on A's chance against C, and what it leaves is a lower limit on C's. Any net sets a limit (python/matchup_limits.py), so the tightest of the loops counts,
each with its latest exploiter of C. Only exploiters whose whole run played RUN_GAMES or more (1,000 iterations): U's first ones trained for 500 and won far less than the later ones
(against Rook 0.53, X's levelled-off one 0.75), so they would make a range look narrow. A matchup has a limit on both sides once both its characters were attacked. A favorite holds if its lower limit is above half.

Limits: a stronger exploiter widens a range, and a loop whose exploiter of C was weak makes it look narrower than it is. The exploiter's rate is the mean over its last training stage (500 iterations),
so a little under its final strength. Mirror matches are left out: the games are stored by seat, which does not say who the exploiter was.

  python python/matchup_ranges.py     # the summary and the favorites that hold"""
import contextlib, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi import db as yomidb

ROUNDS = 5
RUN_GAMES = 2_000_000   # of an exploiter's turns against the character together
KEEP_SECONDS = 60
_kept = [0.0, None]


def by_pair(rows):
    """{(A, B): [games, A's wins]}, both ways round, from rows (a, b, games, wins of a, wins of b, draws); a draw is half a win."""
    t = {}
    for a, b, n, wins_a, wins_b, draws in rows:
        if a != b:
            for pair, w in (((a, b), wins_a), ((b, a), wins_b)):
                c = t.setdefault(pair, [0, 0.0]); c[0] += n; c[1] += w + draws / 2
    return t


def attacked(pairs):
    """The character that is in every matchup of an exploiter's games, or None (an exploiter of the whole main)."""
    common = set.intersection(*map(set, pairs)) if pairs else set()
    return common.pop() if len(common) == 1 else None


def ranges(own, attacks):
    """own: {loop: by_pair of its mains against themselves}; attacks: {(loop, C): (round, {A: the exploiter's win rate with A against the loop's C})}.
    {(A, B): {"est", "low", "high", "games"}} for every ordered pair; low or high None: B or A has not been attacked."""
    limit = {}
    for (loop, c), (_, rates) in attacks.items():
        for a, rate in rates.items():
            limit[a, c] = min(rate, limit.get((a, c), 1.0))
    out = {}
    for pair in {p for t in own.values() for p in t}:
        cells = [t[pair] for t in own.values() if t.get(pair, [0])[0]]
        if cells:
            a, b = pair; leaves = limit.get((b, a))
            out[pair] = {"est": sum(w / n for n, w in cells) / len(cells), "low": None if leaves is None else 1 - leaves, "high": limit.get(pair), "games": sum(n for n, _ in cells)}
    return out


def summary(cells):
    """How many matchups (A against B once) have limits, how wide the ranges are, and the favorites that hold: [(A, B)], clearest first."""
    once = [v for (a, b), v in cells.items() if a < b]; width = [v["high"] - v["low"] for v in once if v["low"] is not None and v["high"] is not None]
    return {"matchups": len(once), "both": len(width), "one": sum((v["low"] is None) != (v["high"] is None) for v in once), "width": sum(width) / len(width) if width else None,
            "holds": sorted((p for p, v in cells.items() if v["low"] is not None and v["low"] > 0.5), key=lambda p: -cells[p]["low"])}


def read(db):
    """(own, attacks) for ranges(), from the run database. The loops: the islands with exploiters of single characters."""
    own, attacks = {}, {}
    rows = lambda sid, label: db.execute("SELECT a, b, n, wins_a, wins_b, draws FROM stage_matchups WHERE stage_id=? AND label=?", (sid, label)).fetchall()
    for key, in db.execute("SELECT DISTINCT key FROM exploit_snap WHERE key LIKE 'exab_/loop-chars'").fetchall():
        folder = key.split("/")[0]; loop = folder[4:]
        mains = [s for s, in db.execute("SELECT id FROM stages WHERE dir GLOB ? ORDER BY round DESC", (f"{folder}/r[0-9]*-reader-main",)) if rows(s, "net vs net")][:ROUNDS]
        own[loop] = by_pair([r for s in mains for r in rows(s, "net vs net")])
        runs = {}   # (character, round): [games, [(stage, its games)]] of the turns that make up one exploiter's run
        for scope, in db.execute("SELECT scope FROM exploit_snap WHERE key=? AND win_rate>=0", (key,)).fetchall():
            d = re.sub(r"^.*data/full/", "", scope.replace("\\", "/")); stage = db.execute("SELECT id FROM stages WHERE dir=?", (d,)).fetchone(); m = re.search(r"/r(\d+)-", d)
            games = rows(stage[0], "all") if stage and m else []; c = attacked([(a, b) for a, b, *_ in games if a != b])
            if c:
                run = runs.setdefault((c, int(m[1])), [0, []]); run[0] += sum(g[2] for g in games); run[1].append((stage[0], by_pair(games)))
        for (c, rnd), (played, turns) in sorted(runs.items()):
            if played >= RUN_GAMES:   # the last turn of the latest run
                attacks[loop, c] = rnd, {a: w / n for (a, b), (n, w) in max(turns, key=lambda x: x[0])[1].items() if b == c and n}
    return own, attacks


def report():
    """What the dashboard shows: names (best average estimate first), cells {"A|B": [estimate, low, high, games]}, the summary, and every attack: how much the main's character kept."""
    if _kept[1] and time.time() - _kept[0] < KEEP_SECONDS:
        return _kept[1]
    with contextlib.closing(yomidb.connect()) as db:
        own, attacks = read(db)
    cells = ranges(own, attacks); names = {a for a, _ in cells}; mean = lambda v: sum(v) / len(v)
    names = sorted(names, key=lambda a: -mean([v["est"] for (x, _), v in cells.items() if x == a])); s = summary(cells)
    kept = [{"char": c, "loop": loop, "round": r, "own": mean([w / n for (a, _), (n, w) in own[loop].items() if a == c]) if any(a == c for a, _ in own[loop]) else None, "kept": 1 - mean(list(rates.values()))}
            for (loop, c), (r, rates) in attacks.items()]
    r3 = lambda x: None if x is None else round(x, 3)
    _kept[:] = time.time(), {"names": names, "cells": {f"{a}|{b}": [r3(v["est"]), r3(v["low"]), r3(v["high"]), v["games"]] for (a, b), v in cells.items()}, "loops": sorted(own), "rounds": ROUNDS,
                             "summary": {**s, "width": r3(s["width"]), "holds": [list(p) for p in s["holds"]]}, "attacks": sorted(kept, key=lambda x: (x["char"], x["loop"]))}
    return _kept[1]


if __name__ == "__main__":
    d = report(); s = d["summary"]; show = lambda x: "  - " if x is None else f"{100 * x:3.0f}%"
    print(f"loops {', '.join(d['loops'])}: {s['both']} of {s['matchups']} matchups with limits on both sides, {s['one']} on one; mean width {show(s['width'])}")
    print("favorites that hold:"); [print(f"  {a:>10} over {b:<10} {show(e)}  range {show(lo)} to {show(hi)}") for a, b in s["holds"] for e, lo, hi, _ in [d["cells"][f"{a}|{b}"]]]
    print("attacked characters, the main's average with them: against itself, against the exploiter"); [print(f"  {x['char']:>10} {x['loop']} r{x['round']:<3} {show(x['own'])} {show(x['kept'])}") for x in d["attacks"]]
