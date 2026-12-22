"""What finished in the experiment test queue since the last check. Standard library only.

  py -3 python/queue_events.py          print new events, remember them (first run just records the current state)
  py -3 python/queue_events.py --peek   print new events without remembering them

Events: a job moved to data/full/queue/done, an arm scored on the held-out panel (data/full/panel.jsonl, tag exp-<arm>,
with its panel mean and the mean of the reference arm for comparison), a job whose log says "failed". The state is kept
in data/full/queue-events.json. Nothing is printed when nothing changed.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(os.path.dirname(HERE), "data", "full")
STATE = os.path.join(FULL, "queue-events.json")


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def current():
    q = os.path.join(FULL, "queue")
    done = sorted(f[:-3] for f in os.listdir(os.path.join(q, "done")) if f.endswith(".sh")) if os.path.isdir(os.path.join(q, "done")) else []
    queued = [f[:-3] for f in os.listdir(q) if f.endswith(".sh")] if os.path.isdir(q) else []
    failed = [j for j in queued if re.search(r"\bfailed\b", read(os.path.join(q, j + ".log")))]
    scored = {}
    try:   # panel rows from the SQLite mirror (python/yomidb.py); the file if that fails
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from yomi import db as yomidb
        yomidb.connect(); rows = yomidb.panel_rows()
    except Exception:
        rows = []
        for line in read(os.path.join(FULL, "panel.jsonl")).splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    for o in rows:
        m = re.fullmatch(r"exp-(.+)", o.get("tag", ""))
        if m and not re.search(r"-(best|hub|\d+)$", m.group(1)):
            scored[m.group(1)] = o
    return {"done": done, "failed": sorted(failed), "scored": sorted(scored)}, scored


def main():
    peek = "--peek" in sys.argv
    now, scored = current()
    old = json.loads(read(STATE) or "null")
    if old is None:
        json.dump(now, open(STATE, "w"))
        return
    out = []
    for j in set(now["done"]) - set(old["done"]):
        out.append(f"job {j} finished")
    for j in set(now["failed"]) - set(old["failed"]):
        out.append(f"job {j} failed (see data/full/queue/{j}.log)")
    base = next((scored[a] for a in scored if re.search(r"(^|-)base(-s\d+)?$", a)), None)
    for a in sorted(set(now["scored"]) - set(old["scored"])):
        r = scored[a]
        q, q0 = r.get("sealed"), (base or {}).get("sealed")
        d = f", {100 * (q - q0):+.1f} points vs {base['name']}" if q is not None and q0 is not None and base is not r else ""
        out.append(f"arm {a} scored: " + (f"sealed score {100 * q:.1f}%, " if q is not None else "") + f"vs Hard {100 * r.get('hard', 0):.1f}%{d}")
    if out and not peek:
        json.dump(now, open(STATE, "w"))
    elif not out and not peek:
        json.dump(now, open(STATE, "w"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
