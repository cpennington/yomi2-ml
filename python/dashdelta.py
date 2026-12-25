"""What changed on the dashboard since the version a page already has.

A page that took the whole 11 MB (70 MB on the Game data tab) every 5 s left the browser with that much to throw away each time (2026-12-25). So /api/delta?since=<tag> sends
only the entries that differ from the version called <tag>, or everything when that version is no longer known. The sections in KEYED are compared entry by entry (runs and
batches by id), the others as a whole."""
import collections, hashlib, json

KEYED = {"runs": "id", "batches": "id", "islmx": None, "islands": None, "experiments": None}   # section -> the id field of its rows; None: a dict, by key
KEEP = 24   # versions remembered (digests only)
_versions = collections.OrderedDict()   # tag -> (section -> (order of keys or None, {key: digest}))


def finite(o):
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    return [finite(v) for v in o] if isinstance(o, (list, tuple)) else o


def _dump(o):
    try:
        return json.dumps(o, allow_nan=False)
    except ValueError:   # a trainer logged a NaN or Infinity: send null instead
        return json.dumps(finite(o))


def cut(d):
    """The data as (tag, {section: (order, {key: json})}); a section sent as a whole has order None and the one key ''."""
    out = {}
    for name, v in d.items():
        if name in KEYED and v is not None:
            rows = {str(x[KEYED[name]]): _dump(x) for x in v} if KEYED[name] else {str(k): _dump(x) for k, x in v.items()}
            out[name] = (list(rows), rows)
        else:
            out[name] = (None, {"": _dump(v)})
    marks = {name: (order, {k: hashlib.sha1(s.encode()).digest()[:10] for k, s in rows.items()}) for name, (order, rows) in out.items()}
    h = hashlib.sha1()
    for name in sorted(marks):
        h.update(name.encode() + b"\0" + b"".join(k.encode() + b"\0" + m for k, m in marks[name][1].items()))
    tag = h.hexdigest()[:16]
    _versions[tag] = marks; _versions.move_to_end(tag)
    while len(_versions) > KEEP:
        _versions.popitem(last=False)
    return tag, out


def since(tag, parts, have):
    """The JSON body for a page that has version `have`: {tag, base, sections: {name: {order?, rows}}}; base is null when it holds everything."""
    if have == tag:
        return json.dumps({"tag": tag, "base": tag, "sections": {}}).encode()
    old = _versions.get(have); out = []
    if old is not None and set(old) != set(parts):
        old = None
    new = _versions[tag]
    for name, (order, rows) in parts.items():
        was_order, was = old[name] if old else (None, {})
        rows_out = [f"{json.dumps(k)}: {s}" for k, s in rows.items() if was.get(k) != new[name][1][k]]
        moved = order is not None and (old is None or was_order != order)
        if rows_out or moved:
            head = f'"order": {json.dumps(order)}, ' if moved else ""
            out.append(f'{json.dumps(name)}: {{{head}"list": {json.dumps(bool(KEYED.get(name)))}, "rows": {{{", ".join(rows_out)}}}}}')
    return (f'{{"tag": "{tag}", "base": {json.dumps(have if old else None)}, "sections": {{{", ".join(out)}}}}}').encode()
