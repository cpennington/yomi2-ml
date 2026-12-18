"""Append-only metrics log for training/search runs, read live by python/dashboard.py.

    from runlog import RunLog
    log = RunLog("data/mini/v1/my-run", config=vars(args), game="v1")
    log.log(step=100, exploitability=0.031, avg_exploitability=0.027)

Since 2026-12-13 a run inside data/full stores its rows in the run database (data/full/yomi.db, python/yomi/db.py StageWriter): a first row
{"config": ..., "game": ..., "start": t} and then one per call, {"step": N, "t": unix_seconds, <metric>: number, ...}. A run outside data/full (the
mini-game solvers) still writes <out_dir>/metrics.jsonl, which the dashboard reads; YOMI_JSONL=1 keeps a file copy of the database rows too.
Only "step" is required, and every numeric key is chartable.
"""
import json, os, time


class RunLog:
    def __init__(self, out_dir, config=None, game=None, name="metrics.jsonl"):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, name)
        self.start = time.time()
        try:
            from yomi.db import StageWriter
            self.db = StageWriter(out_dir)
        except Exception:
            self.db = None
        if self.db is not None and self.db.on:   # stored in the database; the file only receives rows the database could not take
            fresh = True   # the config row: a stage takes it, an island folder ignores it
            self.f = None
        else:
            fresh = not os.path.exists(self.path)
            self.f = open(self.path, "a", encoding="utf-8")
        if fresh:
            self._write({"config": _jsonable(config or {}), "game": game, "start": self.start})

    def log(self, step, **metrics):
        row = {"step": step, "t": time.time(), "seconds": time.time() - self.start}
        row.update({k: _jsonable(v) for k, v in metrics.items()})
        self._write(row)

    def _write(self, obj):
        if self.db is not None and self.db.on:
            self.db.append(obj)
            return
        self.f.write(json.dumps(obj) + "\n")
        self.f.flush()

    def finish(self):
        """The run completed: mark its stage done in the database."""
        if self.db is not None and self.db.on:
            self.db.finish()

    def close(self):
        if self.f is not None:
            self.f.close()


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        if hasattr(v, "item"):
            return v.item()
        if isinstance(v, dict):
            return {k: _jsonable(x) for k, x in v.items()}
        return str(v)


def tally_gems(out, c0, c1, g0, g1, winner):
    """Gem effects: out["chargems"]["char|gem"] = [seats, wins, decisive games] and
    out["gempairs"]["P0gem|P1gem"] = [games, p0 wins, p1 wins, draws] and, for counter-picks,
    out["chargemopp"]["char|own gem|opponent gem"] = [seats, wins, decisive games]. Same shapes in a trainer's logged games."""
    gp = out.setdefault("gempairs", {}).setdefault(f"{g0}|{g1}", [0, 0, 0, 0])
    gp[0] += 1
    if winner in (0, 1): gp[1 + winner] += 1
    elif winner == 2: gp[3] += 1
    cg, co = out.setdefault("chargems", {}), out.setdefault("chargemopp", {})
    for seat, (c, g, og) in enumerate(((c0, g0, g1), (c1, g1, g0))):
        for x in (cg.setdefault(f"{c}|{g}", [0, 0, 0]), co.setdefault(f"{c}|{g}|{og}", [0, 0, 0])):
            x[0] += 1
            if winner in (0, 1):
                x[2] += 1; x[1] += winner == seat
