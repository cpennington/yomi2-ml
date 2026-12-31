"""The lines python/dd_logs.py sends besides scores and pairs: what the pages of the dashboard show, as flat rows (2026-12-22, Cale: move the dashboards to Datadog; the field names were
agreed with the thread that builds them). Rates are 0 to 1. A field without a value is left out. Every function reads the database only."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def flat(kind, **kv):
    """One line: the fields that have a value; numbers rounded to 5 places."""
    return {"kind": kind, **{k: round(v, 5) if isinstance(v, float) else v for k, v in kv.items() if v is not None and v == v}}


def generations(g):
    """g: dashboard.panel_generations(). kind gen_score: every scored round of every panel generation; newest = 1 on the newest generation."""
    top = max((x["gen"] for x in g["gens"]), default=0)
    return [flat("gen_score", generation=int(gen), newest=int(int(gen) == top), island=I, round=int(r), **{k: row.get(k) for k in ("sealed", "hard", "fixed", "field")})
            for gen, isl in g["data"].items() for I, rs in isl.items() for r, row in rs.items()]


def rounds(stats, g):
    """stats: {(island, round): {key: value}} of round_stats. kind round: a finished round's own numbers with its row of the newest panel generation that scored it."""
    best = {}
    for gen in sorted(g["data"], key=int):
        for I, rs in g["data"][gen].items():
            for r, row in rs.items():
                best[I, int(r)] = row
    out = []
    for I, r in sorted(set(stats) | set(best)):
        s, p = stats.get((I, r), {}), best.get((I, r), {})
        sec = s.get("round_seconds") or s.get("seconds")
        out.append(flat("round", island=I, round=r, **{k: p.get(k) for k in ("sealed", "hard", "field")},
                        **{k: s.get("reader_" + k) for k in ("field_mean", "vs_hard", "exploit_best", "exploit_last", "exploit_chunks")}, minutes=sec / 60 if sec else None))
    return out


def settled(rows):
    """rows: dashboard.settledness(). kind settled: one per island; the exploiter's slot is called exploiter whichever of its two signals is in use."""
    out = []
    for x in rows:
        kv = {}
        for s in x.get("slots") or []:
            k = "exploiter" if s["key"] in ("tte", "exploit") else s["key"]; v = s.get("value") or (None, None)
            kv.update({f"{k}_change": v[0], f"{k}_error": v[1], f"{k}_ratio": s.get("ratio")})
        t = x.get("thin") or {}
        out.append(flat("settled", island=x["island"], rounds=x["rounds"], state="too few rounds" if x["score"] is None else "settled" if x["settled"] else "unsettled", score=x["score"],
                        pool=t.get("pool"), near_duplicates=t.get("thinned"), thinning=("on" if t["on"] else "off") if t else None, **kv))
    return out


def shared(x):
    """x: dashboard.shared_exploiters(). kinds shared_exploiter (a chunk) and shared_target (a chunk against one island), the newest 40 chunks of each exploiter."""
    out = []
    for e in x["exploiters"]:
        for c in e["chunks"]:
            key = dict(exploiter=int(e["k"]), generation=c["gen"], chunk=c["chunk"])
            out.append(flat("shared_exploiter", **key, status=c["status"], targets=", ".join(c["targets"]), island=list(c["targets"]), iters=c["iters"], win_rate=c["win_rate"], t=int(c["t"]) if c["t"] else None))
            out += [flat("shared_target", **key, target=I, island=I, win_rate=v) for I, v in (c["per_target"] or {}).items()]
    return out


def loop_turns(I, home, stages, stats, names, state=None):
    """An island of the alternating loop (python/loop_league.py), turn by turn (2026-12-26, Cale: see the exploiter resets and the main getting past each exploiter).
    home: its folder; stages: [(round, role, stage name, first net, attacked character or None, iterations)] in the order they were trained; stats: {(round, key): value} of round_stats and exploit_results
    ("exploit"), or an exploiter's name for the mean of its last evals; names: the characters; state: the loop's stored state.
    kind loop_turn, one per finished turn: turn and total_iters count from the island's start; side: main or exploiter; run: the number of the exploiter in play, one more each time the exploiter
    side takes over again; exploiter, attacks: what that one is called and goes for; win_before, win_after: what the exploiter wins against the main (win_before is missing when the turn starts from
    another net than the one before, or attacks something else); begins 1: a new run starts; reset 1: from a net that is not one of the loop's own exploiters; from_net: that net; past 1: the main got the exploiter under half.
    kind loop_now: the state after the last turn and who trains next (main, exploiter, or new exploiter)."""
    import loop_rule
    folder = lambda p: "/".join((p or "").replace("\\", "/").split("/")[-3:-1])
    out, run, cur, win, total, label, who, last, who_char = [], 0, None, None, 0, "none yet", "-", None, None
    for n, (r, role, name, init, char, iters) in enumerate(stages, 1):
        total += iters; kv = dict(island=I, turn=n, round=r, side=role, iters=iters, total_iters=total)
        if role == "exploiter":
            start = folder(init); own = start.startswith(home + "/") and "exploiter" in start; same = start == cur and char == who_char
            begins = int(not (same and last == "exploiter")); run += begins; before = win if same else None; who_char = char; cur = f"{home}/{name}"
            who = "whole net" if char is None else names[char]
            if begins:
                label = f"{run:02d} {who} (r{r})"
            more = any(s[0] == r and s[1] == "exploiter" for s in stages[n:])   # the measured result is stored for the round's last exploiter turn only
            win = None if more else stats.get((r, "exploit")); win = stats.get((r, name)) if win is None else win
            out.append(flat("loop_turn", **kv, run=run, exploiter=label, attacks=who, win_before=before, win_after=win, begins=begins, reset=int(begins and not own), from_net=start))
        else:
            before, win = stats.get((r, "loop_win_before"), win), stats.get((r, "loop_win_after"), stats.get((r + 1, "loop_win_before")))
            out.append(flat("loop_turn", **kv, run=run, exploiter=label, attacks=who, win_before=before, win_after=win, begins=0, reset=0, still_open=stats.get((r, "loop_main_open")),
                            past=int(win is not None and win < loop_rule.GOAL)))
        last = role
    if out and state:
        h = state.get("hist") or []; nxt = loop_rule.turn(state.get("win_rate"), h)
        out.append(flat("loop_now", island=I, round=out[-1]["round"], turn=out[-1]["turn"], total_iters=total, run=run, exploiter=label, attacks=who, win_rate=state.get("win_rate"),
                        turns_in_a_row=len(h) - 1 if h else 0, next="new exploiter" if nxt == "new" else nxt))
    return out


def recent_rate(played, need=600, every=10):
    """[(step, what the opponent wins)] every `every` steps, over its latest `need` games or a little more; nothing before the first `need`. played: [(step, games, the main's wins)]. (Pure.)"""
    out, q, due = [], [], every
    for s, g, w in played:
        while s > due:
            if sum(x for x, _ in q) >= need:
                out.append((due, 1 - sum(x for _, x in q) / sum(x for x, _ in q)))
            due += every
        q.append((g, w))
        while sum(x for x, _ in q[1:]) >= need:
            q.pop(0)
    if q and sum(x for x, _ in q) >= need:
        out.append((due, 1 - sum(x for _, x in q) / sum(x for x, _ in q)))
    return out


def against_several(turns, trained, groups):
    """The main's turns against several exploiters at once (X, --together 4), corrected: loop_turns() names the one trained last, not the hardest. (Pure.)
    trained: {exploiter's folder: the number of the turn that trained it}; groups: {turn: {exploiter's folder: its curve, as from recent_rate()}}. The hardest is the one that wins most at the end of its curve.
    Returns the turns, and the state after such a turn, with attacks (all the characters, the hardest first) and exploiter (the hardest one's label) put right, and {turn: [curves in that order]}."""
    by, curves, out = {t["turn"]: t for t in turns if t["kind"] == "loop_turn"}, {}, []
    for t in turns:
        if t["kind"] == "loop_now" and t["turn"] in curves:   # the state right after such a turn
            t = dict(t, exploiter=out[-1]["exploiter"], attacks=out[-1]["attacks"])
        g = groups.get(t["turn"]) if t["kind"] == "loop_turn" else None
        order = sorted((d for d in g if g[d] and d in trained), key=lambda d: -g[d][-1][1]) if g else []
        if order:
            own = [by[trained[d]] for d in order]; t = dict(t, exploiter=own[0]["exploiter"], attacks=", ".join(o["attacks"] for o in own)); curves[t["turn"]] = [g[d] for d in order]
        out.append(t)
    return out, curves


def loop_mains(turns, curves, several={}):
    """What the exploiter wins while the main trains against it (2026-12-26, Cale), from the main's training games. turns: loop_turns(); curves: {turn: [(step, the exploiter's win rate)]}.
    kind loop_main: total_iters is the loop's running total at that point, as in loop_turn. An exploiter's own curve is in its iter lines (vs_target).
    several: {turn: curves, the hardest exploiter's first} of the turns against more than one: win_rate is the hardest one's, win_2 and on are the others'."""
    out = []
    for t in turns:
        if t["kind"] != "loop_turn" or t["side"] != "main":
            continue
        first, *others = several.get(t["turn"]) or [curves.get(t["turn"], ())]; others = [dict(c) for c in others]
        out += [flat("loop_main", **{k: t[k] for k in ("island", "turn", "run", "round")}, step=s, total_iters=t["total_iters"] - t["iters"] + s, win_rate=v, **{f"win_{n}": c.get(s) for n, c in enumerate(others, 2)})
                for s, v in first if s <= t["iters"]]
    return out


def loops(db):
    """loop_turns and loop_mains of every island of the alternating loop."""
    import registry
    from yomi import db as yomidb
    names = json.load(open(os.path.join(HERE, "..", "data", "full", "vocab.json"), encoding="utf-8"))["characters"]; out = []
    for I, v in registry.ISLANDS.items():
        if not v.get("loop"):
            continue
        home = os.path.basename(v["dir"]); stats = {(r, k): x for r, k, x in db.execute("SELECT round, key, value FROM round_stats WHERE island=? AND key LIKE 'loop_%' AND value IS NOT NULL", (I,))}
        stats.update({(r, "exploit"): x for r, x in db.execute("SELECT round, best FROM exploit_results WHERE island=? AND pop='reader'", (I,))}); st, curves, cur, trained, groups = [], {}, None, {}, {}
        won = lambda i, folder: recent_rate(db.execute("SELECT step, SUM(games), SUM(wins) FROM league_play WHERE stage_id=? AND opp LIKE ? GROUP BY step ORDER BY step", (i, folder + "/%")).fetchall())
        for i, d, r, cfg, n in db.execute("SELECT id, dir, round, config, last_step FROM stages WHERE dir LIKE ? AND status='done' ORDER BY t_start", (home + "/r%",)).fetchall():
            c = json.loads(cfg or "{}"); name = d.split("/")[1]; role = "exploiter" if "exploiter" in name else "main"; st.append((r, role, name, c.get("init"), c.get("opp_char"), int(n or 0)))
            if role == "main" and cur:
                focus = ["/".join(p.replace("\\", "/").split("/")[-3:-1]) for p in c.get("focus") or []]
                if focus and focus != [cur]:   # several, or the one left of several
                    groups[len(st)] = {f: won(i, f) for f in focus}
                curves[len(st)] = won(i, cur)
            if role == "exploiter":
                cur = f"{home}/{name}"; trained[cur] = len(st)
                e = [x for x, in db.execute("SELECT vs_target FROM iters WHERE stage_id=? AND vs_target IS NOT NULL ORDER BY step DESC LIMIT 5", (i,))]
                if e:
                    stats[r, name] = sum(e) / len(e)
        t = loop_turns(I, home, st, stats, names, yomidb.load_exploit(home + "/loop-turns", db)); t, several = against_several(t, trained, groups); out += t + loop_mains(t, curves, several)
    return out


def league(db):
    """Group 1: every island, after every round."""
    import dashboard as D
    import registry
    g = json.loads(D.panel_generations()); st = {}
    for I, r, k, v in db.execute("SELECT island, round, key, value FROM round_stats WHERE value IS NOT NULL"):
        if I in registry.ISLANDS:
            st.setdefault((I, r), {})[k] = v
    return rounds(st, g) + generations(g) + settled(D.settledness()) + shared(json.loads(D.shared_exploiters())) + loops(db)


# ---- group 3: experiments (after a round and after a queue job)

def job_status(j, now, live):
    """The dashboard's jobStatus: done, held, running (an arm of it logs, or its progress is under 15 minutes old), started but not finished, queued."""
    if j["state"] in ("done", "held"):
        return j["state"]
    if any(a["name"] in live for a in j.get("arms") or []):
        return "running"
    p = j.get("prog")
    if (p and not p.get("finished") and now - p["updated"] < 900) or (j.get("progress") and now - j["progress"]["mtime"] < 900):
        return "running"
    return "started, not finished" if j.get("log") and not j["log"]["done"] else "queued"


def arm_tag(tag):
    """'exp-<arm>[-best|-hub|-<iteration>]' -> (arm, suffix, option, seed), or None; as the dashboard's expTag."""
    import re
    m = re.match(r"^exp-(.+?)(?:-(best|hub|\d+))?$", tag or "")
    if not m:
        return None
    s = re.match(r"^(?:rv-)?(.+?)(?:-s(\d+))?$", m[1])
    return m[1], m[2], s[1], int(s[2]) if s[2] else None


def arms(rows):
    """rows: the panel rows. kinds arm (the final row of each scored arm) and arm_point (its scored checkpoints)."""
    fin, best, pts = {}, {}, []
    for r in rows:
        k = arm_tag(r.get("tag"))
        if not k:
            continue
        if k[1] is None:
            if k[0] not in fin or r["t"] > fin[k[0]][1]["t"]:
                fin[k[0]] = (k, r)
        elif k[1] == "best":
            best[k[0]] = r
        elif k[1].isdigit() and r.get("sealed") is not None:
            pts.append(flat("arm_point", arm=k[0], iteration=int(k[1]), sealed=r["sealed"]))
    return [flat("arm", arm=a, option=k[2], seed=k[3], sealed=r.get("sealed"), hard=r.get("hard"), best_sealed=(best.get(a) or {}).get("sealed")) for a, (k, r) in sorted(fin.items())] + pts


def ladder_elo(L):
    """[(net, elo, standard error, hard)], Elo from the round robin with the first net at 0; the dashboard's ladderElo."""
    import numpy as np
    names = list(dict.fromkeys([*(L.get("hard") or {}), *(n for k in L["h2h"] for n in k.split(" vs "))])); ix = {n: i for i, n in enumerate(names)}
    if not L["h2h"]:
        return []
    a, b = (np.array([ix[k.split(" vs ")[s]] for k in L["h2h"]]) for s in (0, 1)); p = np.array([float(v) for v in L["h2h"].values()])
    K = np.log(10) / 400; r = np.zeros(len(names)); q = lambda: 1 / (1 + np.exp(-K * (r[a] - r[b])))
    for _ in range(3000):
        d = p - q(); g = np.bincount(a, d, len(names)) - np.bincount(b, d, len(names)); r[1:] += 40 * g[1:]
    w = (L.get("games") or 1024) * K * K * q() * (1 - q()); info = np.bincount(a, w, len(names)) + np.bincount(b, w, len(names))
    return [(n, float(r[i]), float(info[i] ** -0.5) if i and info[i] else 0.0, (L.get("hard") or {}).get(n)) for n, i in ix.items()]


REPO = "https://github.com/cpennington/yomi2-ml/blob/main/docs/"


def history(rows, files):
    """rows: (day, title, tags, body) of the experiments table; files: the names in docs/results. kind history: no bodies, one result line and a link to the write-up."""
    import re
    out = []
    for day, title, tags, body in rows:
        f = re.match(r"results: (\S+\.md)$", tags or "")
        res = re.search(r"^Result(?: \([^)]*\))?: *(.+)$", body or "", re.M)
        if f and not res:   # a write-up: the first sentence under Read
            res = re.search(r"^## Read\s+(.+)$", body or "", re.M)
        out.append(flat("history", day=day, title=title, tags=(tags or "-")[:300], result=res[1].strip()[:300] if res else "-",   # Datadog drops a table row that lacks a text column
                       
                        link=REPO + ("results/" + f[1] if f and f[1] in files else "research-log.md")))
    return out


def experiments(db):
    import time
    import dashboard as D
    from yomi import investigations as V
    now = time.time(); E = D.experiments(os.path.join(HERE, "..", "data"))
    live = {d.split("/", 1)[1] for d, in db.execute("SELECT dir FROM stages WHERE status='running' AND dir LIKE 'exp/%' AND t_last > ?", (now - 900,))}
    out = []
    for j in E["jobs"]:
        p = j.get("prog") or {}
        upd = max(j.get("mtime") or 0, p.get("updated") or 0, (j.get("log") or {}).get("mtime") or 0)
        out.append(flat("job", job=j["id"], state=job_status(j, now, live), description=(j.get("comment") or "")[:1000] or "-", arms=", ".join(a["name"] for a in j.get("arms") or []) or "-",
                        percent=round(100 * min(1, p["done"] / p["total"]), 1) if p.get("total") else None, updated=int(upd) or None))
    out += arms(E["panel"])
    for name in sorted(E["ladders"], key=lambda n: -E["ladders"][n]["mtime"])[:3]:
        out += [flat("ladder", ladder=name, net=n, elo=round(e, 1), error=round(se, 1), hard=h) for n, e, se, h in ladder_elo(E["ladders"][name])]
    for e in V.overview(db):
        out.append(flat("investigation", investigation=e["id"], title=e["title"], priority=e["prio"], state=e["state"], next=e["next"], wait=e["wait"] or "-", due=int(e["due"] is not None)))
    docs = os.path.join(HERE, "..", "docs", "results")
    return out + history(db.execute("SELECT day, title, tags, body FROM experiments").fetchall(), set(os.listdir(docs)) if os.path.isdir(docs) else set())


# ---- group 4: one island's opponents, characters and gems (after its round)

ROUNDS = 3   # finished rounds of character and gem results looked at in each send


def owner(opp, letters):
    """Who an opponent of the training mix belongs to: Hard AI, base nets, or '<island> mains' / '<island> exploiters'."""
    import re
    if opp == "hard":
        return "Hard AI"
    d = opp.split("/")[0]
    if not re.match(r"^[^/]+/r\d+-", opp):
        return "base nets"
    return f"{letters.get(d, d)} {'exploiters' if 'exploiter' in opp else 'mains'}"


MIX_ROUNDS = 20   # mix_opponent has about 200 entries a round: only the newest rounds of an island are sent


def mix(I, played, letters):
    """played: [(round, opponent, games, wins)] of the island's mains. kinds mix (games by owner, every round) and mix_opponent (each opponent, the newest MIX_ROUNDS rounds)."""
    tot, own = {}, {}
    for r, o, n, w in played:
        k = owner(o, letters); k = "own " + k.split(" ", 1)[1] if k.split(" ")[0] == I and k != "Hard AI" else k
        tot[r] = tot.get(r, 0) + n; own[r, k] = own.get((r, k), 0) + n
    out = [flat("mix", island=I, round=r, owner=k, games=int(n), share=n / tot[r]) for (r, k), n in sorted(own.items()) if tot[r]]
    newest = set(sorted(tot)[-MIX_ROUNDS:])
    for r, o, n, w in played:
        if n and r in newest:
            k = owner(o, letters); k = "own " + k.split(" ", 1)[1] if k.split(" ")[0] == I and k != "Hard AI" else k
            out.append(flat("mix_opponent", island=I, round=r, opponent=o, owner=k, games=int(n), share=n / tot[r], win_rate=w / n))
    return out


def panel(I, rows):
    """rows: the "panel" list of dashboard.island_detail. kinds panel_opponent (newest row per net of the round series) and panel_part (by character and gem, the newest row of every round that has them)."""
    new = {}
    for r in rows:
        if r.get("series") and r.get("round") is not None:
            new[r["round"], r["net"]] = r   # oldest first: a later row of the same net replaces it
    out = []
    for (rnd, net), r in sorted(new.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        opp = {"Hard AI": r.get("hard"), **{k[3:]: v for k, v in r["opp"].items() if k.startswith("vs ")}}
        out += [flat("panel_opponent", island=I, round=rnd, net=net, opponent=o, win_rate=v) for o, v in opp.items() if v is not None]
    have = {}
    for r in rows:   # a later row of a net can lack them: a new panel generation only adds the new opponents
        if r.get("series") and r.get("round") is not None and r.get("by_char") and (r["round"] not in have or r["t"] > have[r["round"]]["t"]):
            have[r["round"]] = r
    for _, r in sorted(have.items()):
        for part, t in (("character", "c"), ("gem", "g")):
            out += [flat("panel_part", island=I, round=r["round"], part=part, name=n, win_rate=w / g, games=int(g)) for n, (w, g) in r["by_char"][t].items() if g]
    return out


GEM_NUMBER = {g: i + 1 for i, g in enumerate(("White", "Black", "Blue", "Green", "Purple", "Red", "Orange", "Diamond"))}   # best.<Opponent>.gem: Datadog reads numbers only


def best_values(blob):
    """{(character, opponent): (value, gem number)} as gem_chart.chart's blind reading, without its other tables (3 s an island)."""
    import numpy as np
    import gem_chart as G
    tb = {k: v for k, v in G.tables(blob).items() if not np.isnan(v[0]).all()}
    if not tb:
        return {}
    val, X, _ = G.solve_batch(np.stack([G.shrunk(*v)[0] for v in tb.values()]))
    first = lambda x: [round(float(v), 3) for v in x]   # the rounding decides ties
    return {tuple(k.split("|")): (round(float(val[i]), 4), GEM_NUMBER[blob["gems"][(x := first(X[i])).index(max(x))]]) for i, k in enumerate(tb)}


def round_tables(I, rnd, matchups, pairs, best):
    """One finished round's own results, as counts, so that a dashboard can add rounds up (2026-12-24, Cale approved it in the Datadog thread). matchups: [(game type, A, B, wins of A, wins of B)]; pairs: self-play games [(char, gem, char, gem, wins of the first, wins of the second)]. Draws are left out. best: best_values().
    kinds char_round (island, round, games_type, character) and gem_round (island, round, games_type, gem). Gem results are recorded for self-play games only, so the "all" lines have no own, opp
    or gem_round. A mirror game counts for both of its seats."""
    ch, gm = {}, {}
    def add(d, who, part, k, w, n):
        e = d.setdefault(who, dict(wins=0, seats=0))
        if part is None:
            e["wins"] += w; e["seats"] += n
        else:
            c = e.setdefault(part, {}).setdefault(k, [0, 0]); c[0] += w; c[1] += n
    for lb, a, b, wa, wb in matchups:
        t = {"all": "all", "net vs net": "self-play"}.get(lb)
        for c, o, w in ((a, b, wa), (b, a, wb)) if t else ():
            add(ch, (t, c), None, None, w, wa + wb); add(ch, (t, c), "vs", o, w, wa + wb)
    for c0, g0, c1, g1, w0, w1 in pairs:
        for c, g, og, w in ((c0, g0, g1, w0), (c1, g1, g0, w1)):
            add(ch, ("self-play", c), "own", g, w, w0 + w1); add(ch, ("self-play", c), "opp", og, w, w0 + w1)
            add(gm, ("self-play", g), None, None, w, w0 + w1); add(gm, ("self-play", g), "vs", og, w, w0 + w1)
    def cells(e, part, games):
        c = {k: {"wins": int(w), games: int(n)} for k, (w, n) in sorted(e.get(part, {}).items()) if n}
        return {part: c} if c else {}
    out = []
    for (t, c), e in sorted(ch.items()):
        if e["seats"]:
            b = {o: dict(value=v, gem=g) for (a, o), (v, g) in sorted(best.items()) if a == c and t == "all"}
            out.append(flat("char_round", island=I, round=rnd, games_type=t, character=c, wins=int(e["wins"]), seats=int(e["seats"]), **cells(e, "vs", "games"), **cells(e, "own", "seats"),
                            **cells(e, "opp", "seats"), best=b or None))
    return out + [flat("gem_round", island=I, round=rnd, games_type=t, gem=g, wins=int(e["wins"]), seats=int(e["seats"]), **cells(e, "vs", "games")) for (t, g), e in sorted(gm.items()) if e["seats"]]


def matchup_ranges(d):
    """d: matchup_ranges.report(). Kinds matchup_range (one line a character, by average estimate: against every opponent the estimate, the limits that exploiters set, if any, and the games),
    matchup_attack (what a loop's main kept with a character that an exploiter attacked) and matchup_summary (one line). All loops together, only as they are now (2026-12-30, Cale)."""
    has = lambda **kv: {k: v for k, v in kv.items() if v is not None}; s = d["summary"]
    vs = lambda a: {b: has(est=c[0], low=c[1], high=c[2], games=c[3]) for b in d["names"] for c in [d["cells"].get(f"{a}|{b}")] if c}
    return ([flat("matchup_range", character=a, rank=i, vs=vs(a)) for i, a in enumerate(d["names"], 1)]
            + [flat("matchup_attack", island=x["loop"], character=x["char"], round=x["round"], own=x["own"], kept=x["kept"]) for x in d["attacks"]]
            + [flat("matchup_summary", matchups=s["matchups"], both=s["both"], one=s["one"], width=s["width"], rounds=d["rounds"], loops=", ".join(d["loops"]), holds_n=len(s["holds"]),
                    holds=", ".join(f"{a} over {b}" for a, b in s["holds"]) or "none yet")])


def by_round(db, I, newest=ROUNDS):
    """round_tables of the island's newest finished rounds (None: all of them)."""
    import dashboard as D
    ids = {}
    for r, i in db.execute("SELECT round, id FROM stages WHERE island=? AND role='main' AND rows>0 AND status='done' AND round IS NOT NULL ORDER BY round", (I,)):
        ids.setdefault(r, []).append(i)
    out = []
    for r in list(ids)[-newest if newest else 0:]:
        q = ",".join("?" * len(ids[r]))
        pairs = db.execute(f"SELECT c0, g0, c1, g1, SUM(wins0), SUM(wins1) FROM stage_pairs WHERE stage_id IN ({q}) GROUP BY c0, g0, c1, g1", ids[r]).fetchall()
        blob = D.selfplay_blob(db, I, r)[1] if pairs else None
        out += round_tables(I, r, db.execute(f"SELECT label, a, b, SUM(wins_a), SUM(wins_b) FROM stage_matchups WHERE stage_id IN ({q}) GROUP BY label, a, b", ids[r]).fetchall(),
                            pairs, best_values(blob) if blob else {})
    return out


def island(db, I):
    import dashboard as D
    import registry
    d = json.loads(D.island_detail(I)); letters = {os.path.basename(v["dir"]): k for k, v in registry.ISLANDS.items()}
    return mix(I, [(int(r), o, n, w) for r, v in d["mix"]["rounds"].items() for o, n, w in v], letters) + panel(I, d["panel"]) + by_round(db, I)
