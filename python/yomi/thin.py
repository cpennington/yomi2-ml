"""Pool thinning (2026-12-15, Cale): near-duplicate nets leave an island's training draw; their files stay.

A main's behavior is its panel row (win rate against the 10 panel opponents). Newest first, an island's own main is kept when its row differs from every
kept main's by at least THR in mean absolute win rate; otherwise it is `thinned` (table thinned: path, its kept twin, the distance). Never thinned: the
newest KEEP_LAST rounds of the island, exploiter snapshots, guests, the base nets, nets without a panel row. refresh() recomputes the table (the supervisor
calls it after every panel). The marks do nothing until an island's switch is on (table pool_thin; default off): registry.pool_for then leaves that island's
thinned nets out of its pool.

  python -m yomi thin status            switches, and thinned counts per island
  python -m yomi thin refresh           recompute the marks now
  python -m yomi thin on|off <island|all>
  python -m yomi thin confirm <island>  queue a cross-play job (a ladder: sampled thinned nets, their twins and reference mains) that checks the marks
  python -m yomi thin check <ladder blob name>   read that ladder: a thinned net whose twin plays differently against the references is un-thinned
"""
import os, re, sys, time
import numpy as np

from yomi.db import ROOT

THR = 0.03          # mean absolute difference of two panel rows below which two mains count as the same (the panel's noise is about 0.03 per cell)
KEEP_LAST = 3       # the island's newest rounds are never thinned
CONFIRM_EVERY = 10  # rounds between cross-play confirmations of an island's marks


def _db():
    from yomi import db
    return db.connect()


def _norm(p):
    return os.path.normpath(p).replace("\\", "/")


def _rnd(p):
    m = re.search(r"/r(\d+)-", p.replace("\\", "/")); return int(m.group(1)) if m else 0


def panel_rows(db):
    """{net path: {opponent: win rate}} from the held-out panel (the latest row of a net wins)."""
    rows = {}
    for pid, path in db.execute("SELECT id, path FROM panel WHERE path IS NOT NULL ORDER BY id"):
        v = {o: w for o, w in db.execute("SELECT opp, win FROM panel_opp WHERE panel_id=?", (pid,))}
        if len(v) >= 8:
            rows[_norm(path)] = v
    return rows


def compute(db, thr=THR, keep_last=KEEP_LAST):
    """{island: [(thinned path, kept twin, distance)]} from the panel rows."""
    import registry
    rows = panel_rows(db)
    opps = sorted({o for v in rows.values() for o in v})

    def vec(p):
        v = rows.get(_norm(p))
        return None if v is None or any(o not in v for o in opps) else np.array([v[o] for o in opps])
    out = {}
    for I, me in registry.ISLANDS.items():
        last = 1 + max([_rnd(p) for p in registry.finished_rounds(me["dir"], 999)] or [0])
        pool = registry.pool_for(I, last, thin=False)
        guests = set(registry.guests(I, last)); base = set(registry.BASE)
        own = [p for p in pool if p not in guests and p not in base and _rnd(p) and me["dir"] in p.replace("\\", "/")]
        top = max((_rnd(p) for p in own), default=0)
        kept, thinned = [], []
        for p in sorted(own, key=_rnd, reverse=True):
            v = vec(p)
            if _rnd(p) > top - keep_last or "exploiter" in p or v is None:
                kept.append((p, v)); continue
            best = min(((float(np.abs(v - w).mean()), q) for q, w in kept if w is not None), default=(9.0, None))
            if best[0] < thr:
                thinned.append((p, best[1], best[0]))
            else:
                kept.append((p, v))
        out[I] = thinned
    return out


def refresh(db=None, thr=THR):
    """Recompute the marks and store them (table thinned). A net a confirmation un-thinned (table thin_keep) stays kept."""
    db = db or _db()
    marks = compute(db, thr)
    keep = {r[0] for r in db.execute("SELECT path FROM thin_keep")}
    t = time.time()
    with db:
        db.execute("DELETE FROM thinned")
        for I, lst in marks.items():
            for p, twin, d in lst:
                if _norm(p) not in keep:
                    db.execute("INSERT OR REPLACE INTO thinned(path, island, round, twin, dist, t) VALUES(?,?,?,?,?,?)", (_norm(p), I, _rnd(p), _norm(twin), d, t))
    return db.execute("SELECT COUNT(*) FROM thinned").fetchone()[0]


def switched_on(island, db=None):
    db = db or _db()
    r = db.execute("SELECT on_ FROM pool_thin WHERE island=?", (island,)).fetchone()
    return bool(r and r[0])


def thinned_set(db=None):
    db = db or _db()
    return {r[0] for r in db.execute("SELECT path FROM thinned")}


def set_switch(island, on, db=None):
    import registry
    db = db or _db()
    with db:
        for I in (list(registry.ISLANDS) if island == "all" else [island]):
            db.execute("INSERT OR REPLACE INTO pool_thin(island, on_) VALUES(?,?)", (I, 1 if on else 0))


def confirm_job(island, db=None, n=8, refs=8):
    """Write a queue job (data/full/queue/<id>.sh): a ladder of up to n thinned nets of the island with their twins and `refs` reference mains spread over
    the island's pool. Its result is read by `thin check`. Returns the job file, or None when nothing is thinned or the job is already queued."""
    import registry
    from yomi.db import put_blob
    db = db or _db()
    rows = db.execute("SELECT path, twin FROM thinned WHERE island=? ORDER BY round", (island,)).fetchall()
    if not rows:
        return None
    pick = rows[::max(1, len(rows) // n)][:n]
    used = {x for pr in pick for x in pr}
    hist = [p for p in registry.pool_for(island, 999, thin=False) if _rnd(p) and _norm(p) not in used and "exploiter" not in p]
    reflist = hist[::max(1, len(hist) // refs)][:refs]
    names = {}
    for p in list(used) + [_norm(r) for r in reflist]:
        names.setdefault(p, f"n{len(names):02d}")
    stamp = time.strftime("%Y%m%d")
    job = f"{time.strftime('%m%d')}-thin-confirm-{island.lower()}"
    out = f"exp/thin/{island}-{stamp}.ladder.json"
    put_blob(out + ".meta", {"island": island, "pairs": [[names[p], names[t]] for p, t in pick], "paths": {v: k for k, v in names.items()},
                            "refs": [names[_norm(r)] for r in reflist]})
    path = os.path.join(ROOT, "data", "full", "queue", job + ".sh")
    if os.path.exists(path) or os.path.exists(os.path.join(os.path.dirname(path), "done", job + ".sh")):
        return None
    args = " ".join(f"{v}={k}" for k, v in names.items())
    body = (f"# Cross-play check of island {island}'s thinned nets against their kept twins (python -m yomi thin confirm; 2026-12-15)\n"
            f"cd \"{ROOT.replace(chr(92), '/')}\"\nexport YOMI_SPEED_INPUTS=1\n"
            f"YOMI_ORACLE= .venv/Scripts/python.exe -u python/ladder.py --hard-games 512 --h2h-games 256 --out {out} {args}\n"
            f"PYTHONPATH=python .venv/Scripts/python.exe -m yomi thin check {out}\n\n# expect: 0.7\n")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", newline="\n").write(body)
    return path


def check(blob, thr=THR):
    """Read a confirmation ladder: per (thinned, twin) pair, the mean absolute difference of their win rates against the reference nets and their head to
    head. A pair that differs by more than 2*thr against the references, or whose head to head is outside 0.5 +- 0.08, un-thins that net (table thin_keep)."""
    from yomi.db import get_blob
    db = _db()
    lad, meta = get_blob(blob), get_blob(blob + ".meta")
    if not lad or not meta:
        print("no ladder / meta blob", blob); return 1
    h = lad["h2h"]

    def wr(a, b):
        return h[f"{a} vs {b}"] if f"{a} vs {b}" in h else (1 - h[f"{b} vs {a}"] if f"{b} vs {a}" in h else None)
    unthin = 0
    for a, b in meta["pairs"]:
        d = [abs(wr(a, r) - wr(b, r)) for r in meta["refs"] if wr(a, r) is not None and wr(b, r) is not None]
        hh = wr(a, b); row = float(np.mean(d)) if d else None
        bad = (row is not None and row > 2 * thr) or (hh is not None and abs(hh - 0.5) > 0.08)
        print(f"  {a} vs twin {b}: row difference against the references {'-' if row is None else round(row, 3)}, head to head {'-' if hh is None else round(hh, 3)}: "
              + ("DIFFERENT, kept in the pool" if bad else "duplicate confirmed"))
        if bad:
            unthin += 1
            with db:
                db.execute("INSERT OR REPLACE INTO thin_keep(path, t) VALUES(?,?)", (meta["paths"][a], time.time()))
    print(f"{unthin} of {len(meta['pairs'])} pairs differ")
    return 0


def status():
    import registry
    db = _db()
    for I in registry.ISLANDS:
        n = db.execute("SELECT COUNT(*) FROM thinned WHERE island=?", (I,)).fetchone()[0]
        print(f"{I}: switch {'on' if switched_on(I, db) else 'off'}, {n} thinned")


def main(rest):
    cmd = rest[0] if rest else "status"
    if cmd == "status":
        status()
    elif cmd == "refresh":
        print(f"{refresh()} nets marked thinned")
    elif cmd in ("on", "off"):
        set_switch(rest[1], cmd == "on"); status()
    elif cmd == "confirm":
        print(confirm_job(rest[1]) or "nothing thinned on that island, or the job is already queued")
    elif cmd == "check":
        return check(rest[1])
    else:
        print(__doc__); return 2
    return 0
