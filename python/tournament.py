"""The standing tournament (Cale, 2026-12-21): a round robin between the islands' mains, topped up after every island round next to the panel.

The panel asks how a net does against fixed, mostly weak opponents; two nets level on it can be 70:30 head to head. Here strong nets play each other. The roster is every island's
newest main and its best main by panel mean (two nets an island, one while they are the same). Each pair plays once (GAMES per seat, the same seeds for every pair) and its result is
kept in the database (table tourney, by net path), so a round only adds the new main's games.

  python python/tournament.py update [--budget 40]   play the roster's missing pairs (newest mains first, at most --budget nets a call) and store the table
  python python/tournament.py show                   print the stored table

Two numbers a net: score = its mean win rate against the other lineages' roster nets, every lineage counting the same (E's many forks would otherwise be most of the field; games
inside a lineage are left out because a net trains against its own ancestors), and Elo = a Bradley-Terry fit of all pairs (zero = the roster's mean). Styles beat styles, so read the
pair table too. The dashboard shows it among the ladders (Experiments tab) as ladder-tournament."""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry
from yomi.db import sealed_rows

GAMES = 256        # per seat per pair
SEED = 16_000_000  # the panel uses 12 to 15 million
BLOB = "data/full/exp/ladder-tournament.json"
ISL = "DEFGHIJKMNPQRSTUVWX"   # the islands since D (A to C are the old engine's leagues, L became J, K and M)
FAMILY = {**{i: "E" for i in "EGHNPQRS"}, **{i: "L" for i in "JKM"}, "T": "D", "U": "D", "V": "D", "W": "E", "X": "F"}   # islands that share an ancestor count as one lineage; the others are their own
DDL = "CREATE TABLE IF NOT EXISTS tourney(a TEXT, b TEXT, games INTEGER, wins_a INTEGER, wins_b INTEGER, t REAL, PRIMARY KEY(a, b)) WITHOUT ROWID"


def norm(p):
    return p.replace("\\", "/")


def roster(db, islands=ISL):
    """[(name, island, path)]: per island the newest finished main and the best one by its newest sealed score."""
    out = []
    for I in islands:
        if I not in registry.ISLANDS:
            continue
        paths = [norm(m) + "/best.pt" for m in registry.finished_mains(I)]
        if not paths:
            continue
        rows = [(p, v, int(g)) for _, _, _, p, v, g in sealed_rows(db) if p in paths]
        top = max((g for _, _, g in rows), default=0)   # scores compare within a panel generation: the newest this island has
        score = {p: v for p, v, g in rows if g == top}
        have = [p for p in paths if p in score]
        for p in dict.fromkeys([paths[-1]] + ([max(have, key=score.get)] if have else [])):
            out.append((f"{I}-r{registry.round_of(p)}", I, p))
    return out


def latest(nets):
    """The names of each island's newest main (roster() lists it first)."""
    seen = {}
    for name, I, _ in nets:
        seen.setdefault(I, name)
    return list(seen.values())


def results(db):
    """{(a, b): win rate of a, both ways}; draws (the move cap) are left out."""
    out = {}
    for a, b, wa, wb in db.execute("SELECT a, b, wins_a, wins_b FROM tourney"):
        if wa + wb:
            out[a, b] = wa / (wa + wb); out[b, a] = wb / (wa + wb)
    return out


def table(nets, res):
    """Rows (name, island, path, score, elo, pairs played), strongest score first. nets: the roster; res: results()."""
    n = len(nets); r = np.zeros(n); K = np.log(10) / 400
    pairs = [(i, j, res[nets[i][2], nets[j][2]]) for i in range(n) for j in range(i + 1, n) if (nets[i][2], nets[j][2]) in res]
    for _ in range(4000 if pairs else 0):
        g = np.zeros(n)
        for i, j, p in pairs:
            d = p - 1 / (1 + np.exp(-K * (r[i] - r[j]))); g[i] += d; g[j] -= d
        r += 20 * g; r -= r.mean()
        if np.abs(g).max() < 1e-4:
            break
    fam = lambda I: FAMILY.get(I, I)
    out = []
    for i, (name, I, path) in enumerate(nets):
        by = {}
        for _, J, q in nets:
            if fam(J) != fam(I) and (path, q) in res:
                by.setdefault(fam(J), []).append(res[path, q])
        out.append((name, I, path, float(np.mean([np.mean(v) for v in by.values()])) if by else None, float(r[i]), sum((path, q) in res for _, _, q in nets)))
    return sorted(out, key=lambda x: -(x[3] if x[3] is not None else -1))


def play_missing(db, nets, budget):
    """Plays the pairs without a result; commits after each net, so a stopped run goes on where it was."""
    import hub_eval
    res = results(db); todo = [(x, [y for y in nets[k + 1:] if (x[2], y[2]) not in res]) for k, x in enumerate(nets)]
    todo = [(x, ys) for x, ys in todo if ys]
    todo = todo[:budget]
    if not todo:
        return 0
    t0 = time.time(); done = 0
    ev = hub_eval.HubEval()
    try:
        for x, ys in todo:
            got = ev.play((x[2], 0), [((y[2], 0), s, GAMES, SEED) for y in ys for s in (0, 1)])
            for j, y in enumerate(ys):
                wa = sum(r["winner"] == s for s in (0, 1) for r in got[2 * j + s]); wb = sum(r["winner"] == 1 - s for s in (0, 1) for r in got[2 * j + s])
                db.execute("INSERT OR REPLACE INTO tourney VALUES(?,?,?,?,?,?)", (x[2], y[2], 2 * GAMES, wa, wb, time.time())); done += 1
            db.commit()
            print(f"  {x[0]}: {len(ys)} pairs  [{time.time() - t0:.0f}s]", flush=True)
    finally:
        ev.close()
    return done


def show(rows, res):
    print("net      score   Elo   pairs   | win rate against: " + "  ".join(f"{r[0]:>5s}" for r in rows))
    for name, _, path, sc, elo, k in rows:
        print(f"{name:7s} {'  -  ' if sc is None else f'{sc:.3f}'}  {elo:+5.0f}  {k:4d}    | " + " " * 18 + "  ".join(f"{res[path, q[2]]:5.2f}" if (path, q[2]) in res else "    -" for q in rows), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["update", "show"]); ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--wait", action="store_true", help="load everything, then start at a line on stdin (the supervisor's, when the panel is done); end without one")
    a = ap.parse_args()
    if a.wait:
        import hub_eval   # noqa: F401  2.5 to 5 s, mostly torch
        if not sys.stdin.readline():
            return
    from yomi import db as yomidb
    registry.refresh()
    db = yomidb.connect(); db.execute(DDL)
    nets = roster(db)
    if a.cmd == "update":
        print(f"tournament: {len(nets)} nets, {play_missing(db, nets, a.budget)} new pairs", flush=True)
    res = results(db); rows = table(nets, res)
    if a.cmd == "update":
        hard = {norm(p): h for p, h in db.execute("SELECT path, hard FROM panel WHERE hard IS NOT NULL ORDER BY t")}
        yomidb.put_blob(BLOB, {"engine": "hub", "games": 2 * GAMES, "hard": {r[0]: hard.get(r[2]) for r in rows}, "score": {r[0]: r[3] for r in rows}, "latest": latest(nets),
                               "h2h": {f"{x[0]} vs {y[0]}": res[x[2], y[2]] for i, x in enumerate(rows) for y in rows[i + 1:] if (x[2], y[2]) in res}})
    db.close()
    show(rows, res)


if __name__ == "__main__":
    main()
