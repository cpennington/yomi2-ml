"""One turn of the alternating loop (2026-12-24, Cale: "have it run 500 iteration rounds either net or exploiter, based on who's losing"). The supervisor runs it instead of league_two_pop.py for
an island with loop=True in registry.py; stages, logs and folders are the same as there. Round 1 of island U ran the first form, stages without a fixed length (git log, docs/research-log.md).

  1. The current exploiter's win rate against the current main, over TURN_GAMES games, says whose turn it is (loop_rule.turn): at half or more the main is losing and trains, below that the
     exploiter does, always --turn-iters iterations.
  2. A side that has had loop_rule.PATIENCE turns in a row and moved that win rate by less than loop_rule.GAIN is stuck: a new exploiter takes over and trains next. It starts in turn from a copy of the
     main (finds what is near) and from the best net of another family among the elite list and the pool's exploiters that has not been used yet.
  3. An exploiter that wins half or more after its turn joins the pool (snapshot.pt), so the main meets it in its turn, among the older ones and the elite nets.

A league round is every turn up to and including one of the main: a turn of the exploiter ends without a new main, and the supervisor calls this again for the same round. At most MAX_TURNS exploiter
turns make a round, then the main trains whoever is losing. The main's weight average (ema.pt) is what the next turn uses.
With --char-exploiters (2026-12-25, after a question of Cale's and queue job 0418qj) an exploiter that starts a run attacks one character of the main: weakest()
picks it among the named ones, the exploiter trains only against it, its win rate is the one against it, and in the main's turn the main plays that character in the games with that exploiter.
A run against the whole main comes first. The characters its exploiter does best against, beyond the main itself, are then attacked one after another, ROW of them, each run starting from
that exploiter; then the whole main again (Cale, 2026-12-26; before that one character and the whole main took turns). One more character of the row is drawn at random, at a random place in
it: it shows whether the ranking finds better targets than chance (Cale, 2026-12-28; hists["random"]: the ones drawn so far). An exploiter does not hand over at half: it trains on until it
has levelled off (loop_rule.levelled, looser for a single character; Cale, 2026-12-27) and joins the pool only then. The main still plays every character in all its other games. Which character an exploiter attacks is in the row
"<island>/loop-chars" (snaps: {its folder: character number}; hist: what the runs attacked, -1 the whole main; hists["queue"]: the characters still to come; hists["level"]: what an exploiter that
has not handed over yet won after each turn of its run; cont: the last exploiter of the whole main).
With --together N (2026-12-28, Cale; 1: one at a time, but with the fixed share) the main waits until N exploiters of the row have levelled off, each on a character of its own, and then trains against all of them at once: they share --focus-share
of its games equally. After each of its turns they are all measured; the main goes on while any wins half or more. One that wins less than loop_rule.REST rests: its part goes to the others until it wins half again,
and the main meets it like any other net of the pool (2026-12-30, Cale). "<island>/loop-group": snaps {exploiter: its win rate}, hist [1] once the main trains, hists {exploiter: [1]} for those that rest.
With --together all (2027-01-01, Cale: "train all of them, and then ... train against all of the exploiters together, balanced by how much they are losing") the loop goes in cycles instead of rows:
the main stands still while one exploiter for every character trains until it has levelled off, whatever it wins; what they win then is the map of the main's holes ("<island>/loop-map", hists
"<cycle>", "<cycle> self", "<cycle> after" and "<cycle> after self": win rates in the order of the characters). Then the main trains against all of them, their parts of --focus-share following how much
more each wins than the main itself does against its own play with that character (beyond(): half is no goal for a character that is weak or strong by itself), SLOTS of them in an iteration
(loop_rule.focus_weights), the beaten ones resting, until loop_rule.cast_done; then the next cycle. No exploiter of the whole main, no ranking. An exploiter starts from the net that wins most against
that character: the last exploiter of the whole main, this loop's last one against that character, or the main itself. "<island>/loop-group" hists "cycle": [the cycle's number].
With --char-turn-iters N (2026-12-30, Cale) a turn of a single-character exploiter is N iterations long; the rule for levelling off stays, so its whole run is shorter too; its most turns are as many iterations as before (loop_rule.char_rule). All other turns keep --turn-iters.
The state between turns is the row "<island>/loop-turns" of the exploiters' state table: cont (the current exploiter), win_rate (its last measured rate), hist (the rates since this side took over),
gen (exploiters so far), chunks (exploiter turns in this round), round, snaps (starts used).

  python python/loop_league.py --init data/full/x/r01-reader-main/best.pt --round 2 --pool ... --elite-list data/full/elite/U.json --out data/full/x
"""
import argparse, importlib, json, os, random, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import league_two_pop as L
import loop_rule
import one_copy
from registry import FIELD, recipe_argv

TURN_GAMES, MAX_TURNS, CHAR_GAMES, WHOLE = 4096, 8, 4096, -1   # games behind each decision (standard error 0.008); exploiter turns in one round; games per character in weakest() (0.011 on a difference)
ALL = -1   # --together all
SLOTS = 3   # with --together all: how many of the exploiters play in an iteration, drawn by their parts
ROW = 5   # characters attacked one after another before the whole main is again, and one more drawn at random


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


def load_torch_early(after=20):
    """Imports what win_rates needs while the stage trains, not after it: 2.5 to 5 s a turn (2026-12-31, speed). after: seconds, past the trainer's own start."""
    t = threading.Timer(after, lambda: importlib.import_module("hub_eval")); t.daemon = True; t.start()


def win_rates(target, nets, games, seed, chars=None):
    """{net: its win rate against the target}, both seats, on the hub. chars: {net: the only character the target plays against it}."""
    import hub_eval
    ev = hub_eval.HubEval()
    try:
        res = ev.play((target, 0), [((p, 0), s, games // 2, seed, *((f"--c{s} {chars[p]}",) if chars and p in chars else ())) for p in nets for s in (0, 1)])
    finally:
        ev.close()
    return {p: sum(r["winner"] == 1 - s for s in (0, 1) for r in res[2 * i + s]) / (games // 2 * 2) for i, p in enumerate(nets)}


def folder(p):
    return os.path.dirname(os.path.relpath(p)).replace("\\", "/")


def weakest(target, nets, chars, seed):
    """[(character, how much more the nets win against the target playing it than the target itself does)], the largest first. The target against itself shows how strong the character is,
    the rest is the target's own weakness with it (2026-12-25, Cale: "Is there a way to figure out if weakness is from the net or the overall character?")."""
    import hub_eval
    ev = hub_eval.HubEval(); m = [(c, p, s) for c in chars for p in [target, *nets] for s in (0, 1)]
    try:
        res = ev.play((target, 0), [((p, 0), s, CHAR_GAMES // 2 * (len(nets) if p == target else 1), seed, f"--c{s} {c}") for c, p, s in m])
    finally:
        ev.close()
    w = {}
    for (c, p, s), rows in zip(m, res):
        q = w.setdefault((c, p == target), [0, 0]); q[0] += sum(r["winner"] == 1 - s for r in rows); q[1] += len(rows)
    return sorted(((c, w[c, False][0] / w[c, False][1] - w[c, True][0] / w[c, True][1]) for c in chars), key=lambda x: -x[1])


def self_rates(target, chars, seed):
    """{character: what the target wins against itself playing it}: how strong the character is."""
    import hub_eval
    ev = hub_eval.HubEval()
    try:
        res = ev.play((target, 0), [((target, 0), s, CHAR_GAMES // 2, seed, f"--c{s} {c}") for c in chars for s in (0, 1)])
    finally:
        ev.close()
    return {c: sum(r["winner"] == 1 - s for s in (0, 1) for r in res[2 * i + s]) / (CHAR_GAMES // 2 * 2) for i, c in enumerate(chars)}


def beyond(won, own):
    """What an exploiter wins more than the main itself with that character, on top of GOAL, so that loop_rule's rules for win rates apply to it: GOAL is no hole. Pure."""
    return loop_rule.GOAL + won - own


def last_against(char, char_of):
    """This loop's latest exploiter of a character that still has its net, or None. char_of: {folder: character}. Pure but for the look at the disk."""
    import re
    c = [(int(m[1]), int(m[2] or 1), f) for f, x in char_of.items() if x == char and (m := re.search(r"/r(\d+)-(?:reader-exploiter|league-exploiter(\d+))$", f)) and os.path.exists(f + "/last.pt")]
    return max(c)[2] + "/last.pt" if c else None


def pick_row(rates, n=ROW, seen=None):
    """The characters to attack one after another: the n the exploiter does best against, without those it does no better against than the main itself, but at least one.
    rates: as weakest() gives them. seen: the characters this loop has attacked before; the others then come first, whatever the exploiter wins against them (the weakest first),
    and the usual choice fills what is left of the n. None: off. Pure."""
    new = [c for c, _ in rates if seen is not None and c not in seen][:n]
    return new + [c for c, v in rates if c not in new and v > 0][:n - len(new)] or [rates[0][0]]


def add_random(row, chars, seed):
    """(the row with one more character at a random place, that character), drawn from those not in the row; (row, None) when there are none. The same seed gives the same draw, so a turn run again
    after a crash attacks the same characters. Pure."""
    rng = random.Random(seed); rest = [c for c in chars if c not in row]
    if not rest:
        return list(row), None
    c, k = rng.choice(rest), rng.randrange(len(row) + 1)
    return [*row[:k], c, *row[k:]], c


def adopt_ema(out):
    """The stage's weight average becomes best.pt, in place of the field's pick (nothing ever used that one, so it is not kept). Can be repeated after a crash."""
    for suf in (".pt", ".belief.bin"):
        b, e = (os.path.join(out, n + suf) for n in ("best", "ema"))
        if os.path.exists(e):
            one_copy.link(e, b)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="the main this round starts from and the exploiters attack")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--pool", nargs="*", default=[])
    ap.add_argument("--elite-list", required=True)
    ap.add_argument("--group-own", nargs="*", default=[], help="folders of the parent island: its history counts as this island's own")
    ap.add_argument("--turn-iters", type=int, default=500, help="iterations of a turn")
    ap.add_argument("--char-turn-iters", type=int, default=0, help="iterations of an exploiter's turn against a single character; 0: --turn-iters")
    ap.add_argument("--turn-games", type=int, default=TURN_GAMES)
    ap.add_argument("--group-mix", default="hard=0.08,elite=0.25,snap=0.42,recent=0.10,self=0.15")
    ap.add_argument("--group-picks", default="elite=3,snap=6,recent=2")
    ap.add_argument("--start-games", type=int, default=512, help="games of each possible start against the main")
    ap.add_argument("--games", type=int, default=2048); ap.add_argument("--eval-every", type=int, default=10); ap.add_argument("--eval-games", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5, help="the main's learning rate")
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--char-exploiters", nargs="*", default=[], help="character names, or all: exploiters attack one of these at a time; none: the whole main")
    ap.add_argument("--together", type=lambda s: ALL if s == "all" else int(s), default=0, help="with --char-exploiters: all: cycles over the whole cast; a number: the main trains against this many of the row's exploiters at once, with --focus-share of its games; 0: off, drawn like any other")
    ap.add_argument("--focus-share", type=float, default=0.3, help="with --together: the part of the main's games they get, shared equally")
    ap.add_argument("--peer-chars", action="store_true", help="the main plays the attacked character also against the other loops' single-character exploiters, not only against its own")
    ap.add_argument("--cover", action="store_true", help="a new row takes the characters this loop has never attacked first, until there are none")
    ap.add_argument("--trainer", nargs=argparse.REMAINDER, default=[], help="everything after this goes to every stage (--hub, --workers, --precision, --oracle-from ...)")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def peer_chars(pool, out):
    """{folder: character} of the pool's exploiters that another loop trained against a single character of its main, as that loop remembers them (its loop-chars state)."""
    from yomi import db as yomidb
    said = {}
    for league in dict.fromkeys(os.path.dirname(folder(p)) for p in pool if is_exploiter(p)):
        if league and league != os.path.relpath(out).replace("\\", "/"):
            said.update((yomidb.load_exploit(yomidb.exploit_key(league, "loop-chars")).get("snaps") or {}))
    return {folder(p): int(said[folder(p)]) for p in pool if folder(p) in said}


def first_exploiter(a, r):
    """For a loop without a state yet: the strongest exploiter that this island's rounds before r left in its folder, or ""."""
    import glob
    c = sorted(p for p in glob.glob(os.path.join(a.out, "r*-*exploiter*", "snapshot.pt")) if int(os.path.basename(os.path.dirname(p))[1:].split("-")[0]) < r)
    if not c:
        return "", None
    w = win_rates(a.init, c, a.turn_games, 71_000_000 + r * 10_000); best = max(w, key=w.get)
    return best, w[best]


def new_start(a, r, gen, used, joined):
    """The net a new exploiter starts from: a copy of the main when gen is odd, else the best of another family that has not been used (the main again when none is left)."""
    if gen % 2:
        return a.init
    elite = [m["path"] for m in json.load(open(a.elite_list))["members"]]
    c = [p for p in candidates(elite, a.pool + joined, a.init, [a.out, *a.group_own]) if os.path.dirname(p) not in used]
    if not c:
        return a.init
    rates = win_rates(a.init, c, a.start_games, 70_000_000 + r * 10_000 + gen)
    print(f"round {r}: {len(rates)} possible starts; the best: " + ", ".join(f"{p} {rates[p]:.3f}" for p in sorted(rates, key=lambda p: -rates[p])[:5]), flush=True)
    return pick_starts(rates, 1)[0]


def main(argv=None):
    from yomi import db as yomidb
    a = parse(argv); t0 = time.time(); r = a.round
    os.environ.setdefault("YOMI_EXE", "auto")
    os.makedirs(a.out, exist_ok=True)
    L.TRAINER_EXTRA[:] = a.trainer or ["--hub"]
    stage = lambda name: os.path.join(a.out, f"r{r:02d}-{name}")
    size = ["--hidden", "1024", "--layers", "3"]
    key = yomidb.exploit_key(a.out, "loop-turns"); st = yomidb.load_exploit(key)
    cur, win, hist, gen, used = st.get("cont") or "", st.get("win_rate"), st.get("hist") or [], st.get("gen", 0), dict(st.get("snaps") or {})
    turns = st.get("chunks", 0) if st.get("round") == r else 0
    if cur and not os.path.exists(cur):
        cur, win, hist = "", None, []
    if not st:
        cur, win = first_exploiter(a, r); hist = [win] if cur else []
    ckey = yomidb.exploit_key(a.out, "loop-chars"); cs = yomidb.load_exploit(ckey); char_of, attacked = {k: int(v) for k, v in (cs.get("snaps") or {}).items()}, [int(x) for x in cs.get("hist") or []]
    row_left = [int(x) for x in (cs.get("hists") or {}).get("queue", [])]   # the characters still to be attacked in this row
    drawn = [int(x) for x in (cs.get("hists") or {}).get("random", [])]
    level = [float(x) for x in (cs.get("hists") or {}).get("level", [])]   # what the exploiter won after each turn of a run that has not handed over yet
    general = cur if cur and folder(cur) not in char_of else cs.get("cont") or ""   # the exploiter that attacked the whole main last
    general = general if general and os.path.exists(general) else ""
    gkey = yomidb.exploit_key(a.out, "loop-group"); gs = yomidb.load_exploit(gkey); every = a.together == ALL and bool(a.char_exploiters)
    names = char_names() if a.char_exploiters else []; chars = list(range(len(names))) if a.char_exploiters == ["all"] else [names.index(c) for c in a.char_exploiters]
    a.together = len(chars) if every else max(0, a.together); several = a.together > 0 and bool(a.char_exploiters); cycle = int(((gs.get("hists") or {}).get("cycle") or [0])[0]) if every else 0
    group, closed = ({p: v for p, v in (gs.get("snaps") or {}).items() if os.path.exists(p)}, bool(gs.get("hist"))) if several else ({}, False)   # the exploiters attacked together; closed: the main trains against them
    rest = set(gs.get("hists") or {}) & set(group)
    own = {c: v for c, v in zip(chars, (gs.get("hists") or {}).get("own", [])) if v >= 0} if every else {}   # in a cycle: what the main wins against itself with each character
    holes = lambda: {p: beyond(v, own.get(char_of[folder(p)], loop_rule.GOAL)) for p, v in group.items()} if every else group
    char_rule = loop_rule.char_rule(a.turn_iters, a.char_turn_iters); max_turns = max(MAX_TURNS, (a.together if several else 1) * char_rule[2] + (MAX_TURNS if every else 0))
    joined = [p for p in (os.path.join(stage(ex_name(k)), "snapshot.pt") for k in range(1, turns + 1)) if os.path.exists(p)]
    save = lambda **k: yomidb.save_exploit(key, {"cont": cur, "win_rate": win, "hist": hist[-12:], "gen": gen, "chunks": turns, "round": r, "snaps": used, **k})
    save_group = lambda: yomidb.save_exploit(gkey, {"cont": "", "snaps": group, "hist": [1.0] if closed else [], "hists": {**{p: [1.0] for p in sorted(rest)}, **({"cycle": [cycle], "own": [own.get(c, -1.0) for c in chars]} if every else {})}}) if several or gs.get("snaps") else None

    who = loop_rule.turn(win if cur else None, hist)
    if who == "main" and level:
        who = "exploiter"   # it wins, but it is still finding more
    fill = False   # another exploiter of the row comes before the main
    if every:
        if not cycle or closed and turns == 0 and loop_rule.cast_done(list(holes().values()) or [0.0], hist):
            group, closed, rest, cycle, row_left, level = {}, False, set(), cycle + 1, list(chars), []
            print(f"round {r}: cycle {cycle} begins: one exploiter for each of {len(chars)} characters", flush=True)
        fill = not closed and not level and bool(row_left)
        who = "exploiter" if fill or level and not closed else "main"
    elif several:
        if turns == 0 and who != "main":   # the main holds them all, or is stuck: the next ones
            group, closed, rest = {}, False, set()
        elif not group and who == "main" and cur and folder(cur) in char_of:   # just switched on: the exploiter in play is the first
            group = {cur: win}
        fill = who == "main" and bool(group) and not closed and len(group) < a.together and bool(row_left)
        who = "exploiter" if fill else "main" if who == "new" and group and not row_left else who
    if turns >= max_turns:
        who, fill = "main", False
    print(f"round {r}, turn {turns + 1}: the exploiter {cur or '(none)'} wins {'-' if win is None else f'{win:.3f}'} (since this side took over: {' '.join(f'{x:.3f}' for x in hist)}): "
          + {"main": "the main trains", "exploiter": "the exploiter trains", "new": "a new exploiter trains"}[who], flush=True)

    if who != "main":
        out = stage(ex_name(turns + 1)); start = cur
        if who == "new":
            gen += 1; start = new_start(a, r, gen, used, joined); hist = []
            if start != a.init:
                used[os.path.dirname(start)] = 1.0
        char = char_of.get(folder(cur)) if cur and who != "new" else None
        begins = who == "new" or fill or not every and (turns == 0 or not attacked)   # a run starts here: the exploiter is new, the main has trained since its last turn, or this was just switched on
        if chars and begins and not row_left and attacked[-1:] != [WHOLE]:   # the row is done, or nothing was attacked yet: the whole main, with the exploiter that attacked it last
            char, hist, level = None, [], []; attacked.append(WHOLE); start = general if who != "new" and general else start
            print(f"round {r}: the exploiter attacks the whole main", flush=True)
        elif chars and begins:
            if not row_left:   # the whole main was attacked last: where did that exploiter win?
                seed = 74_000_000 + r * 10_000 + turns; rates = weakest(a.init, [general or cur], chars, seed); row_left, extra = add_random(pick_row(rates, seen={*char_of.values(), *attacked} if a.cover else None), chars, seed)
                print(f"round {r}: what {general or cur} wins against each character beyond the main itself: " + ", ".join(f"{names[c]} {v:+.3f}" for c, v in rates), flush=True)
                if extra is not None:
                    drawn.append(extra); print(f"round {r}: drawn at random for this row: {names[extra]}", flush=True)
            char, hist, level = row_left.pop(0), [], []; attacked.append(char); start = general if who != "new" and general else start
            if every:
                starts = [p for p in dict.fromkeys([general, last_against(char, char_of), a.init]) if p]
                w = win_rates(a.init, starts, a.turn_games, 76_000_000 + r * 10_000 + turns, dict.fromkeys(starts, char)); start = max(w, key=w.get)
                print(f"round {r}: starts against {names[char]}: " + ", ".join(f"{p} {v:.3f}" for p, v in w.items()), flush=True)
            print(f"round {r}: the exploiter attacks {names[char]}; then " + (", ".join(names[c] for c in row_left) or ("the main trains" if every else "the whole main")), flush=True)
        elif not chars and char is not None:   # switched off again: the exploiter goes on against the whole main
            char, hist = None, []
        load_torch_early()
        L.run(["--init", start, *size, "--pool", a.init, *recipe_argv("exploiter"), *(["--opp-char", str(char)] if char is not None else []), "--field", f"target={a.init}", "--iters", str(a.turn_iters if char is None else a.char_turn_iters or a.turn_iters),
               "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games // 2), "--field-games", str(a.eval_games)], out)
        cur = os.path.join(out, "last.pt"); win = win_rates(a.init, [cur], a.turn_games, 72_000_000 + r * 10_000 + turns, None if char is None else {cur: char})[cur]
        if char is not None:
            char_of[folder(cur)] = char
        level = level + [win] if chars else []
        if (every or win >= loop_rule.GOAL) and loop_rule.levelled(level, loop_rule.LEVEL if char is None else char_rule) or turns + 1 >= max_turns:
            level = []
        if attacked:
            yomidb.save_exploit(ckey, {"cont": cur if char is None else general, "snaps": char_of, "hist": attacked[-30:], "hists": {"queue": row_left, "level": level, "random": drawn[-30:]}})
        ready = every or win >= loop_rule.GOAL   # in a cycle it hands over whatever it wins: no hole is a result too
        if ready and level:
            hist = [win]   # no snapshot yet: the pool gets the exploiter as it is when it hands over
        elif ready:
            one_copy.link(cur, os.path.join(out, "snapshot.pt")); hist = [win]   # the main's turn: its run starts here
            if several and char is not None:
                group[cur] = win
            if char is not None and general:
                queue_look(a.out, r, names[char], general, cur, a.init)
        else:
            hist = hist + [win]
        turns += 1; save(); save_group(); yomidb.record_exploit(a.out, r, "reader", win)
        print(f"round {r}: exploiter turn {turns} from {start}: wins {win:.3f}, " + ("still finding more, trains on" if level and ready else "joins the pool" if ready else "not in the pool") + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
        return

    if group and not closed:
        closed = True
        if every:
            own = draw_map(a, r, cycle, chars, names, {char_of[folder(p)]: v for p, v in group.items()})
        hist = [loop_rule.still_open(holes().values())]
    if group:
        open_ = holes(); rest = loop_rule.resting(open_, rest); rest = rest if len(rest) < len(group) else set()
        said = lambda ps: ", ".join(f"{names[char_of[folder(p)]]} {group[p]:.3f}" + (f" {open_[p] - loop_rule.GOAL:+.3f}" if every else "") for p in ps); on = [p for p in group if p not in rest]
        win = max(group.values()); print(f"round {r}: the main trains against {len(on)} at once, {a.focus_share:.0%} of its games: " + said(on) + (f"; beaten, without a share: {said(p for p in group if p in rest)}" if rest else ""), flush=True)
    kept, focus = [folder(p) + "/snapshot.pt" for p in group], [folder(p) + "/snapshot.pt" for p in group if p not in rest]
    weights = loop_rule.focus_weights({p: v for p, v in open_.items() if p not in rest}) if every and group else {}
    log = L.RunLog(a.out, config=vars(a), game="full"); row = {}
    pool = list(dict.fromkeys([a.init, *a.pool, *joined])); pool += [p for p in kept if folder(p) not in {folder(q) for q in pool if q.endswith("snapshot.pt")}]
    plays = {**(peer_chars(pool, a.out) if a.peer_chars else {}), **char_of}; fixed = [f"{p}={plays[folder(p)]}" for p in pool if folder(p) in plays]
    out = stage("reader-main"); pf = a.out.rstrip("/\\") + ".reader-args"
    extra = open(pf).read().split() if os.path.exists(pf) else ["--no-critic", "--dormant-every", "50"]
    load_torch_early()
    L.run(["--init", a.init, *size, *extra, "--magnet", a.init, "--lr", str(a.lr), "--ema", str(a.ema), "--gae-lambda", "0.95", "--league-uniform", "0",
           "--group-mix", a.group_mix, "--group-picks", a.group_picks, "--elite-list", a.elite_list, "--group-exploiters", *(["--group-own", *a.group_own] if a.group_own else []),
           "--stop-main", str(loop_rule.GOAL), "--eval-scale", *(["--own-chars", *fixed] if fixed else []), *(["--focus", *focus, "--focus-share", str(a.focus_share), *(["--focus-slots", str(SLOTS), "--focus-weights", *(f"{weights[p]:.5f}" for p in group if p not in rest)] if every else [])] if focus else []), "--pool", *pool, "--field", *FIELD, "--iters", str(a.turn_iters),
           "--games", str(a.games), "--eval-every", str(a.eval_every), "--eval-games", str(a.eval_games)], out)
    adopt_ema(out)
    before = win; best = os.path.join(out, "best.pt")
    if group:
        group = win_rates(best, list(group), a.turn_games, 73_000_000 + r * 10_000, {p: char_of[folder(p)] for p in group})
        if every:
            own = self_rates(best, chars, 78_000_000 + r * 10_000)   # the main has changed, so its own rate with each character has too
        open_ = holes(); cur = max(open_, key=open_.get); win = group[cur]   # the hardest one left is the one in play
        hist = hist + [loop_rule.still_open(open_.values())] if every or win >= loop_rule.GOAL else [win]
        print(f"round {r}: after it: " + ", ".join(f"{names[char_of[folder(p)]]} {v:.3f}" for p, v in group.items()), flush=True)
        if every:
            keep_map(a, {f"{cycle} after": {char_of[folder(p)]: v for p, v in group.items()}, f"{cycle} after self": own}, chars)
            print(f"round {r}: beyond the main itself: " + ", ".join(f"{names[char_of[folder(p)]]} {v - loop_rule.GOAL:+.3f}" for p, v in sorted(open_.items(), key=lambda x: -x[1])) + f"; together {hist[-1] - loop_rule.GOAL:.3f}", flush=True)
    elif cur:
        win = win_rates(best, [cur], a.turn_games, 73_000_000 + r * 10_000, {cur: char_of[folder(cur)]} if folder(cur) in char_of else None)[cur]
        hist = hist + [win] if win >= loop_rule.GOAL else [win]   # below half: the exploiter's turn, its run starts here
    save(); save_group()
    pts = L.rows(out); ev = [x for x in pts if "field_mean" in x]; end = [x for x in pts if "loop_open" in x]
    row.update(reader_field_mean=ev[-1]["field_mean"], reader_vs_hard=ev[-1]["vs_hard"], loop_main_iters=pts[-1]["step"], loop_exploit_turns=turns, loop_exploiters=gen, loop_joined=len(joined), round_seconds=time.time() - t0)
    if cur:
        row.update(loop_win_after=win, **({"loop_win_before": before} if before is not None else {}))
    if end:
        row.update(loop_main_open=end[-1]["loop_open"], **{f"loop_main_{k}": end[-1][f"loop_{k}"] for k in ("value", "worst") if f"loop_{k}" in end[-1]})
    log.log(r, **row)
    fmt = lambda x: "-" if x is None else f"{x:.3f}"
    print(f"round {r}: main trained {row['loop_main_iters']} iterations; the exploiter won {fmt(before)} before, {fmt(win)} after; {row.get('loop_main_open')} exploiters still win against it  "
          f"[{row['round_seconds'] / 60:.0f} min]", flush=True)


def keep_map(a, rows, chars):
    """Win rates by character into "<island>/loop-map"; rows: {name: {character: rate}}. -1: that character had no exploiter."""
    from yomi import db as yomidb
    key = yomidb.exploit_key(a.out, "loop-map"); old = yomidb.load_exploit(key).get("hists") or {}
    yomidb.save_exploit(key, {"cont": "", "hists": {**old, **{k: [v.get(c, -1.0) for c in chars] for k, v in rows.items()}}})


def draw_map(a, r, cycle, chars, names, won):
    """The map of the main's holes at the start of a cycle: what each character's exploiter wins (won), and how much more that is than the main itself wins against its own play with that character.
    Returns the latter, {character: rate}."""
    own = self_rates(a.init, chars, 77_000_000 + r * 10_000); hole = {c: won[c] - own[c] for c in won}
    keep_map(a, {str(cycle): won, f"{cycle} self": own}, chars)
    print(f"round {r}: cycle {cycle}, the map (the exploiter's win rate, and how much more than the main itself): " + ", ".join(f"{names[c]} {won[c]:.3f} {hole[c]:+.3f}" for c in sorted(hole, key=lambda c: -hole[c]))
          + f"; mean {sum(won.values()) / len(won):.3f} {sum(hole.values()) / len(hole):+.3f}, biggest {max(hole.values()):+.3f}", flush=True)
    return own


def queue_look(*job):
    """What does the exploiter do differently, and what is that worth? The Mac works it out (python/looks.py; Cale, 2026-12-27). Training never waits for that or fails with it.
    A process of its own: an import would pin looks.py and all it needs with the trainer."""
    import subprocess
    try:
        p = subprocess.run([sys.executable, os.path.join("python", "looks.py"), "add", *map(str, job)], capture_output=True, text=True, timeout=120)
        print(((p.stdout + p.stderr).strip().splitlines() or ["looks.py said nothing"])[-1], flush=True)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"no analysis queued: {e}", flush=True)


def char_names():
    """The full game's character names by number (not through dashboard.py: pinned.py would then smoke-test every dashboard edit)."""
    return json.load(open("data/full/vocab.json", encoding="utf-8"))["characters"]


def ex_name(k):
    """The folder name of a round's k-th exploiter turn: the first is the island's reader-exploiter, as elsewhere, the others are named like league exploiters."""
    return "reader-exploiter" if k == 1 else f"league-exploiter{k}"


if __name__ == "__main__":
    main()
