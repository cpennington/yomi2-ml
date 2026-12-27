"""The dashboard's best-gem chart: which gem wins most for each character, from the self-play record or from a gem grid that python/gem_grid.py stored."""
import json, os, time

from yomi import db as yomidb

SELFPLAY = "__selfplay"
RESOLVE_SECONDS = 600   # the live record grows every minute; it is solved again (with the uncertainty draws) at most this often
_charts = {}   # (SELFPLAY, island) or a stored grid's name -> (its version, the chart, when it was solved)


def selfplay_blob(db, isl, upto=None):
    """The gem-grid blob built live from the training record: every self-play game (net vs net) of the stages in stage_pairs (one island's, or all; upto: only its rounds up to
    that one, for python/dd_rows.py), summed over both characters and both gems. Same shape as the grid python/gem_grid.py stores. (version key, blob), or (None, None) when
    no stage has logged the pairing yet."""
    where, args = ("WHERE s.island=?", (isl,)) if isl else ("", ())
    if upto is not None:
        where += " AND s.round<=?"; args += (upto,)
    source = f"FROM stage_pairs p JOIN stages s ON s.id=p.stage_id {where}"
    key = db.execute(f"SELECT COUNT(*), COALESCE(SUM(p.n), 0) {source}", args).fetchone()
    if not key[0]:
        return None, None
    cells, chars, used = {}, set(), set()
    for c0, g0, c1, g1, *counts in db.execute(f"SELECT p.c0, p.g0, p.c1, p.g1, SUM(p.n), SUM(p.wins0), SUM(p.wins1), SUM(p.draws) {source} GROUP BY p.c0, p.g0, p.c1, p.g1", args):
        cells[f"{c0}|{g0}|{c1}|{g1}"] = counts
        chars |= {c0, c1}; used |= {g0, g1}
    with open(os.path.join(yomidb.F, "vocab.json")) as f:
        gems = [g for g in json.load(f)["gems"] + ["Orange", "Diamond"] if g in used]
    return key, dict(net="self-play record" + (f" (island {isl})" if isl else " (all islands)"), games=int(key[1]), chars=sorted(chars), gems=gems, cells=cells, done=sorted(chars))


def gemgrid_json(net, isl=""):
    """The chart of the self-play record (net "__selfplay" or none, optionally of one island) or of the stored grid gemgrid/<net>, and the names to pick from."""
    import gem_chart
    db = yomidb.connect()
    try:
        stored = [(name.split("gemgrid/", 1)[1], name, t) for name, t in db.execute("SELECT name, t FROM blobs WHERE name LIKE '%gemgrid/%' ORDER BY t DESC")]
        nets = [SELFPLAY] + [s[0] for s in stored]   # the record is always offered: with no data for the island the card says why instead of hiding the option
        if net in nets[1:]:
            name, version = next((name, t) for short, name, t in stored if name.endswith("gemgrid/" + net))
            chart = _charts.get(name)
            if chart is None or chart[0] != version:
                blob = json.loads(db.execute("SELECT body FROM blobs WHERE name=?", (name,)).fetchone()[0])
                chart = _charts[name] = (version, gem_chart.chart(blob))
            return json.dumps({"nets": nets, "net": net, "chart": chart[1]}).encode()
        key, blob = selfplay_blob(db, isl)
        if blob is None:
            note = (f"Island {isl} has no per-pairing self-play record: its stages ran before the pairing logging (2026-12-17), or have not finished a stage on it yet. "
                    "Pick another island or all islands, or the stored grid.") if isl else "No self-play record yet."
            return json.dumps({"nets": nets, "net": SELFPLAY, "isl": isl, "chart": None, "note": note}).encode()
        chart = _charts.get((SELFPLAY, isl))
        if chart is None or (chart[0] != key and time.time() - chart[2] > RESOLVE_SECONDS):
            chart = _charts[(SELFPLAY, isl)] = (key, gem_chart.chart(blob), time.time())
        return json.dumps({"nets": nets, "net": SELFPLAY, "isl": isl, "chart": chart[1]}).encode()
    finally:
        db.close()
