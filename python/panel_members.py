"""The sealed panel members (2026-12-16, Cale: a panel of strong opponents, mains and exploiters plus Hard AI, replacing the saturated bots).

Sealed mains are a fixed set of strong nets that no pool contains (registry.pool_for filters them out, for every island), so a net's win rate against them is a yardstick that
stays comparable from round to round. They are kept in the database (table panel_sealed); the panel (python/panel.py) plays them besides Hard AI and the newest held-out
exploiter snapshots. As the islands' nets get stronger a sealed member saturates: `report` shows how often the islands' latest mains beat each member, and `refresh` retires a
member the three best islands beat 70% of the time (back into the pools) and seals a strong net of the tournament in its place, at most one per COOLDOWN island rounds. `extend`
then plays the new member against every net already scored, so a new generation starts with its history. See docs/research-log.md 2026-12-16 and 2026-12-21.

  python python/panel_members.py status
  python python/panel_members.py crossplay [name=path ...]       candidates (the default list) against the islands' latest mains: win rates, nothing is changed
  python python/panel_members.py seal name=path [--note text]    seal a net (it leaves every pool from the next round on)
  python python/panel_members.py retire name                     unseal a net (it may join the pools again)
  python python/panel_members.py report                          each sealed member's mean win rate for the islands' latest mains, saturated ones marked
  python python/panel_members.py refresh [--apply]               the retire-and-replace step; without --apply it only says what it would do
  python python/panel_members.py extend [--minutes N]            bring the scored mains into the current generation: play only the members they have not met (new rows)
  python python/panel_members.py correct                         refit the home-advantage correction of the sealed score and apply it to this generation's rows (extend ends with it)
"""
import argparse, glob, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry


def repo_root():
    """The repo (YOMI_ROOT for a pinned code copy), as a path bash accepts, for the queue jobs written here."""
    r = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return '"' + os.path.abspath(r).replace("\\", "/") + '"'
from registry import ISLANDS

SATURATED = 0.70    # 2026-12-21 (Cale; 0.80 over all islands before): a member is swapped when the TOP best islands' newest mains beat it this often on average
TOP = 3
FAMILY_MAX = 3      # sealed members of one family (tournament.FAMILY: E and its forks, L's three, the others alone)
SHORTLIST = 4       # candidates that play the best islands' newest mains before one is sealed
MIN_AGE = 3         # a replacement is a main at least this many rounds behind its island's newest (the newest stay in training)
GAMES = 256         # per seat per pair
COOLDOWN = 40       # automatic swap: at least this many island rounds (about a day) since the last change of the set


def active_islands():
    return registry.active_islands(default=ISLANDS)


def mains(island):
    """[(round, path)] of an island's finished reader mains, oldest first."""
    return [(int(os.path.basename(m)[1:3]), m + "/best.pt") for m in registry.finished_mains(island)]


def latest_mains():
    """{island: path} of the newest finished main of each training island (those with an unfinished first round have none)."""
    out = {}
    for I in active_islands():
        if I in ISLANDS and not ISLANDS[I].get("maxround") and mains(I):
            out[I] = mains(I)[-1][1]
    return out


def default_candidates():
    """Mains to consider sealing: from each island, the main MIN_AGE+ rounds behind its newest, at three depths, plus the isolated forks' newest (already out of every other pool)."""
    c = {}
    for I in active_islands():
        if I not in ISLANDS:
            continue
        ms = mains(I)
        if ISLANDS[I].get("maxround"):   # G, H: isolated forks, finished
            if ms:
                c[f"{I}-r{ms[-1][0]}"] = ms[-1][1]
        elif len(ms) > MIN_AGE:
            for back in (MIN_AGE + 1, MIN_AGE + 7):
                if len(ms) > back:
                    r, p = ms[-1 - back]
                    c[f"{I}-r{r}"] = p
    return c


def crossplay(cands, opps, games=GAMES):
    """{candidate: {opponent island: win rate}} over both seats."""
    import hub_eval
    ev = hub_eval.HubEval()
    out = {}
    try:
        for name, path in cands.items():
            ms = [((p, 0), seat, games, 16_000_000) for p in opps.values() for seat in (0, 1)]
            res = ev.play((path, 0), ms)
            out[name] = {I: float(np.mean([hub_eval.rate(res[2 * i + s], s) for s in (0, 1)])) for i, I in enumerate(opps)}
    finally:
        ev.close()
    return out


def show(m, opps):
    print("candidate".ljust(10) + " ".join(I.rjust(6) for I in opps) + "   mean")
    for n, row in m.items():
        print(n.ljust(10) + " ".join(f"{row[I]:6.2f}" for I in opps) + f"   {np.mean(list(row.values())):.2f}")


def sealed():
    from yomi.db import sealed_members
    return sealed_members()


def member_rates(db=None):
    """{member: {island: win rate of that island's newest scored net against it}} from the panel rows (they store sealed_by): no new games. The newest net is the one of the highest
    round, not of the last row: rescored and extended rows of old rounds come later (2026-12-21)."""
    from yomi.db import connect
    db = db or connect(); best = {}
    for tag, path, raw in db.execute("SELECT tag, path, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY id"):
        path = (path or "").replace("\\", "/")
        if island_of(tag) and path.endswith("-reader-main/best.pt"):
            r = registry.round_of(path)
            if r >= best.get(tag[0], (-1,))[0]:
                best[tag[0]] = (r, json.loads(raw).get("sealed_by") or {})
    last = {I: by for I, (_, by) in best.items()}
    out = {}
    for isl, by in last.items():
        for name, wr in by.items():
            out.setdefault(name, {})[isl] = wr
    return out


def family(island):
    from tournament import FAMILY
    return FAMILY.get(island, island)


def island_of(tag):
    """The island of a panel row's tag (E-r25), or None for an experiment's net."""
    return tag[0] if tag and tag[1:3] == "-r" and tag[0] in ISLANDS else None


def corrected(by, island, offsets):
    """The sealed score without the home advantage (2026-12-21, Cale: an island whose net is sealed keeps training). A net does 4 to 12 points better against a sealed net of its own family
    than its strength predicts, so those results are replaced by what its games against the other families' members predict: logit(win rate) = strength of the net + offset of the
    member. by: {member: win rate}; offsets: {member: offset}, fixed for a generation. The plain mean when nothing is related, or without offsets or an island."""
    L = lambda p: float(np.log(max(min(p, 0.999), 0.001) / (1 - max(min(p, 0.999), 0.001))))
    own = [n for n in by if island and family(n[0]) == family(island)]
    rest = [n for n in by if n not in own]
    if not own or not rest or not offsets or any(n not in offsets for n in by):
        return float(np.mean(list(by.values())))
    a = np.mean([L(by[n]) - offsets[n] for n in rest])
    return float(np.mean([by[n] for n in rest] + [1 / (1 + np.exp(-(a + offsets[n]))) for n in own]))


def fit_offsets(rows, names, steps=300):
    """{member: offset} from [(island, {member: win rate})], fitted on the pairs of different families only. (Pure.)"""
    P = np.clip([[by[n] for n in names] for _, by in rows], 0.001, 0.999); L = np.log(P / (1 - P))
    W = np.array([[family(n[0]) != family(I) for n in names] for I, _ in rows]); b = np.zeros(len(names))
    for _ in range(steps):
        a = np.where(W, L - b, 0).sum(1) / W.sum(1); b = np.where(W, L - a[:, None], 0).sum(0) / np.maximum(W.sum(0), 1); b -= b.mean()
    return dict(zip(names, map(float, b)))


def offsets(gen):
    from yomi.db import get_blob
    return get_blob(f"panel-offsets-g{gen}") or {}


def rescored(rec, island, off):
    """A row with its corrected sealed score; the plain mean stays in sealed_raw, the single results in sealed_by."""
    out = {**rec, "sealed": corrected(rec["sealed_by"], island, off), "sealed_raw": float(np.mean(list(rec["sealed_by"].values())))}
    if "xholdout" in out and "hard" in out:
        out["headline"] = float(np.mean([out["hard"], out["sealed"], out["xholdout"]]))
    return out


def correct():
    """Fit the current generation's offsets from its island mains (the newest row of each) and rewrite its rows' sealed scores. Repeatable: everything comes from sealed_by."""
    from yomi import db as D
    db = D.connect(); gen = D.current_gen(); names = [m["name"] for m in sealed()]; last = {}; rows = []
    for i, tag, path, raw in db.execute("SELECT id, tag, path, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY id").fetchall():
        rec = json.loads(raw)
        if str(rec.get("panel_gen", "1")) == str(gen) and set(rec["sealed_by"]) == set(names):
            rows.append((i, tag, rec))
            if island_of(tag) and (path or "").replace("\\", "/").endswith("-reader-main/best.pt"):
                last[path.replace("\\", "/")] = (island_of(tag), rec["sealed_by"])
    if len(last) < 20:
        print(f"only {len(last)} nets scored in generation {gen}: no correction yet"); return
    off = fit_offsets(list(last.values()), names); D.put_blob(f"panel-offsets-g{gen}", off)
    db.execute("BEGIN IMMEDIATE")
    db.executemany("UPDATE panel SET raw=? WHERE id=?", [(json.dumps(rescored(rec, island_of(tag), off)), i) for i, tag, rec in rows]); db.commit()
    print(f"generation {gen}: offsets from {len(last)} nets {({k: round(v, 2) for k, v in off.items()})}; {len(rows)} rows corrected", flush=True)


EXTEND = """# (generation @GEN@) Bring the scored mains into panel generation @GEN@: each plays the sealed members it has not met; new rows beside the old ones.
cd @ROOT@
export YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 PYTHONPATH=python
.venv/Scripts/python.exe -u python/panel_members.py extend
"""


def extension(rec, members, played, chars=None):
    """A panel row brought into another sealed set: the scores against the members it already met, plus the new ones. members: the current names; played: {new member: win rate};
    chars: by_character of the new games. The per-character counts stay only while no member they contain has left. None when a member is still missing."""
    by = {**(rec.get("sealed_by") or {}), **played}
    if any(n not in by for n in members):
        return None
    out = {k: v for k, v in rec.items() if k not in ("by_char", "by_char_of")}
    out["sealed_by"] = {n: by[n] for n in members}
    out["sealed"] = float(np.mean(list(out["sealed_by"].values())))
    if rec.get("by_char_of") == "sealed" and chars and set(rec["sealed_by"]) <= set(members):
        old = rec["by_char"]
        out["by_char"] = {kind: {k: [old[kind].get(k, [0, 0])[x] + chars[kind].get(k, [0, 0])[x] for x in (0, 1)] for k in {**old[kind], **chars[kind]}} for kind in ("c", "g")}
        out["by_char_of"] = "sealed"
    if "xholdout" in out and "hard" in out:
        out["headline"] = float(np.mean([out["hard"], out["sealed"], out["xholdout"]]))
    versus = {**{k: out[k] for k in ("hard",) if k in out}, **out["sealed_by"]}
    out["worst"] = min(versus, key=versus.get)
    return out


def to_extend(db, gen, names):
    """[(row, members to play)]: the newest row with sealed scores of every island main that has none in this generation and has met at least half of the members; newest rounds first."""
    last = {}
    for tag, path, raw in db.execute("SELECT tag, path, raw FROM panel WHERE raw LIKE '%sealed_by%' ORDER BY id"):
        path = (path or "").replace("\\", "/")
        if path.endswith("-main/best.pt") and (tag or "")[:1] in ISLANDS and (tag or "")[1:3] == "-r":
            last[path] = (tag, json.loads(raw))
    out = []
    for path, (tag, rec) in last.items():
        miss = [n for n in names if n not in rec["sealed_by"]]
        if str(rec.get("panel_gen", "1")) != str(gen) and 2 * len(miss) <= len(names) and os.path.exists(path):
            out.append((registry.round_of(path), tag, {**rec, "path": path}, miss))
    return [(rec, miss) for _, _, rec, miss in sorted(out, key=lambda x: (-x[0], x[1]))]


def extend(minutes=None, games=1024):
    """Each stored row after its net's games, so a stopped run goes on where it was. The same seeds and games per seat as python/panel.py."""
    import hub_eval
    from panel import by_character
    from yomi import db as D
    registry.refresh()
    mem = {m["name"]: m["path"] for m in sealed()}; gen = D.current_gen(); todo = to_extend(D.connect(), gen, list(mem)); t0 = time.time(); n = 0
    print(f"generation {gen}: {len(todo)} nets to bring in", flush=True)
    ev = hub_eval.HubEval() if any(miss for _, miss in todo) else None
    try:
        for rec, miss in todo:
            if minutes and time.time() - t0 > 60 * minutes:
                break
            res = ev.play((rec["path"], 0), [((mem[m], 0), s, games, 14_000_000) for m in miss for s in (0, 1)]) if miss else []
            new = extension(rec, list(mem), {m: float(np.mean([hub_eval.rate(res[2 * j + s], s) for s in (0, 1)])) for j, m in enumerate(miss)}, by_character(res) if res else None)
            D.add_panel_row({**new, "t": time.time(), "panel_gen": str(gen), "extended": str(rec.get("panel_gen", "1"))}); n += 1
            print(f"{rec['name']:8s} sealed {rec['sealed']:.3f} -> {new['sealed']:.3f}  {' '.join(f'{m} {new['sealed_by'][m]:.2f}' for m in miss)}  [{time.time() - t0:.0f}s]", flush=True)
    finally:
        if ev:
            ev.close()
    print(f"extended {n} of {len(todo)}", flush=True)
    correct()


def queue_extend(gen):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    job = os.path.join(root, "data", "full", "queue", f"0000-panel-extend-g{gen}.sh")   # first in the queue: the elite sets take only nets of the current generation
    open(job, "w", encoding="utf-8", newline="\n").write(EXTEND.replace("@GEN@", str(gen)).replace("@ROOT@", repo_root()))


def annotate(gen, old, new, rates, new_rate, auto):
    """The research-log entry for a swap (CLAUDE.md: a change to what the pools hold is logged) and the queue job that rescores recent rounds under the new generation."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    day = time.strftime("%Y-%m-%d")
    with open(os.path.join(root, "docs", "research-log.md"), "a", encoding="utf-8") as f:
        f.write(f"\n## {day}: panel generation {gen}: sealed member {old} replaced by {new} ({'automatic' if auto else 'by hand'})\n\n"
                f"Sealed panel member {old} was saturated: the {TOP} best islands' newest nets beat it {np.mean(list(rates.values())):.2f} on average ({', '.join(f'{k} {v:.2f}' for k, v in sorted(rates.items()))}). "
                f"It is retired (it may join the pools again) and {new} is sealed in its place (the best islands' newest mains beat it {new_rate:.2f}); it leaves every pool from the next round. "
                f"The panel rows from now on are generation {gen}. Queue job 0000-panel-extend-g{gen} plays the new member against the nets scored so far; expected: the order of the islands' newest nets does not change by more than 0.02. "
                f"Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when the {TOP} best islands beat a member {SATURATED:.2f} on average, at most one swap per {COOLDOWN} island rounds.\n")
    queue_extend(gen)


def top_rate(by, islands):
    """The mean of the TOP best islands' win rates against a member (None with fewer islands). by: {island: rate}."""
    v = sorted((r for I, r in by.items() if I in islands), reverse=True)[:TOP]
    return float(np.mean(v)) if len(v) == TOP else None


def rounds_since_change(db):
    """Island rounds scored for the first time since the sealed set last changed (rescored and extended rows do not count)."""
    line = (db.execute("SELECT line FROM panel_gen ORDER BY gen DESC LIMIT 1").fetchone() or [0])[0]
    tags = lambda q: {t for t, in db.execute(f"SELECT DISTINCT tag FROM panel WHERE line {q} ?", (line,)) if (t or "")[:1] in ISLANDS and (t or "")[1:3] == "-r"}
    return len(tags(">") - tags("<="))


def swap_due():
    """The member to swap now, or None: the one the best islands beat most, when that is SATURATED or more and COOLDOWN rounds have passed."""
    from yomi.db import connect
    if rounds_since_change(connect()) < COOLDOWN:
        return None
    rates = member_rates(); isl = active_islands()
    top = {m["name"]: top_rate(rates.get(m["name"], {}), isl) for m in sealed()}
    full = [n for n, v in top.items() if v is not None and v >= SATURATED]
    return max(full, key=top.get) if full else None


def eligible(scores, retiring, members):
    """The shortlist for a swap, strongest first. scores: [(path, island, tournament win rate, rounds behind its island's newest, island trains)]; members: {name: island} of the
    sealed set. A net that is too new or of a family that already has FAMILY_MAX members is left out; one that an island started from is fine (the score is corrected for it)."""
    held = [family(I) for n, I in members.items() if n != retiring]
    ok = [x for x in scores if (x[3] >= MIN_AGE or not x[4]) and held.count(family(x[1])) < FAMILY_MAX]
    return [x[:2] for x in sorted(ok, key=lambda x: -x[2])][:SHORTLIST]


def tournament_scores(db):
    """The input of eligible(): every main with tournament results (at least 5 pairs outside its family), with its mean win rate over the other families, each counting the same."""
    from tournament import FAMILY, results
    of = {m.replace("\\", "/") + "/best.pt": I for I in ISLANDS for m in registry.finished_mains(I)}
    gone = registry.sealed_paths(); act = active_islands(); newest = {I: mains(I)[-1][0] for I in set(of.values())}; by = {}
    for (a, b), r in results(db).items():
        if a in of and b in of and FAMILY.get(of[a], of[a]) != FAMILY.get(of[b], of[b]):
            by.setdefault(a, {}).setdefault(FAMILY.get(of[b], of[b]), []).append(r)
    return [(p, of[p], float(np.mean([np.mean(v) for v in f.values()])), newest[of[p]] - registry.round_of(p), of[p] in act)
            for p, f in by.items() if sum(map(len, f.values())) >= 5 and registry._key(p) not in gone and os.path.exists(p)]


def run(refresh=False, apply=False, auto=False):
    """report: how often the islands' newest nets beat each sealed member; refresh: retire the most saturated one and seal the strongest eligible net of the tournament."""
    from yomi import db as D
    rates = member_rates(); isl = active_islands(); top = {}
    for m in sealed():
        r = rates.get(m["name"], {}); top[m["name"]] = v = top_rate(r, isl)
        print(f"{m['name']:10s} the {TOP} best islands beat it {'-' if v is None else f'{v:.3f}'} ({' '.join(f'{k} {x:.2f}' for k, x in sorted(r.items()) if k in isl)})" + ("  SATURATED" if v is not None and v >= SATURATED else ""))
    n = rounds_since_change(D.connect()); print(f"{n} island rounds since the set last changed (a swap needs {COOLDOWN})")
    if not refresh:
        return
    full = [k for k, v in top.items() if v is not None and v >= SATURATED]
    if not full:
        print("nothing is saturated: no change"); return
    if auto and n < COOLDOWN:
        print("automatic swap held: too soon"); return
    out = max(full, key=top.get)
    of = lambda name: name.split("-r")[0]
    short = eligible(tournament_scores(D.connect()), out, {m["name"]: of(m["name"]) for m in sealed()})
    if not short:
        print(f"{out} is saturated, but the tournament has no eligible net to seal: no change"); return
    best = sorted((I for I in isl if I in rates.get(out, {})), key=lambda I: -rates[out][I])[:TOP]
    cands = {f"{I}-r{registry.round_of(p)}": p for p, I in short}; opps = {I: mains(I)[-1][1] for I in best}
    scores = crossplay(cands, opps); show(scores, opps)
    beaten = {k: 1 - float(np.mean(list(v.values()))) for k, v in scores.items()}; new = min(beaten, key=beaten.get)
    if beaten[new] >= SATURATED - 0.05:
        print(f"{out} is saturated, but the best candidate {new} nearly is too ({beaten[new]:.2f}): no change"); return
    print(f"{'retire' if apply else 'would retire'} {out}; {'seal' if apply else 'would seal'} {new} (the best islands' newest mains beat it {beaten[new]:.2f})")
    if apply:
        D.retire_member(out); D.seal_member(new, cands[new], f"replaces {out} (saturated {time.strftime('%Y-%m-%d')})")
        g = D.new_gen(f"{out} retired (the best islands beat it {top[out]:.2f}), {new} sealed")
        annotate(g, out, new, {I: rates[out][I] for I in best}, beaten[new], auto)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "crossplay", "seal", "retire", "report", "refresh", "extend", "correct"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--note", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--auto", action="store_true", help="refresh as the supervisor runs it: applies the swap when the rule's conditions hold, quietly does nothing otherwise")
    ap.add_argument("--minutes", type=float, default=None, help="extend: stop after this long")
    a = ap.parse_args()
    from yomi import db as D
    if a.cmd == "extend":
        extend(a.minutes)
    elif a.cmd == "correct":
        correct()
    elif a.cmd == "status":
        for m in sealed():
            print(f"{m['name']:10s} {m['path']}  since {time.strftime('%Y-%m-%d', time.localtime(m['since']))}  {m['note']}")
        print(f"{len(sealed())} sealed")
    elif a.cmd == "crossplay":
        cands = dict(x.split("=", 1) for x in a.args) or default_candidates()
        opps = latest_mains()
        show(crossplay(cands, opps), opps)
        print("(win rates of the candidate against each island's newest main; the islands' mains beat it 1 minus that)")
    elif a.cmd == "seal":
        for x in a.args:
            n, p = x.split("=", 1)
            D.seal_member(n, p.replace("\\", "/"), a.note)
            print("sealed", n)
    elif a.cmd == "retire":
        for n in a.args:
            D.retire_member(n)
            print("retired", n)
    elif a.cmd in ("report", "refresh"):
        run(a.cmd == "refresh", a.apply or a.auto, a.auto)


if __name__ == "__main__":
    main()
