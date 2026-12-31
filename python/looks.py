"""What does each exploiter of a single character do differently, and which of those choices win? Analyses that run on the Mac (Cale, 2026-12-27).

  python python/looks.py add FOLDER ROUND CHARACTER GENERAL EXPLOITER MAIN    FOLDER: the island's; the loops add theirs when such an exploiter hands over (loop_league.py)
  python python/looks.py show [NAME]                                          the finished ones, or one in full

The work is python/same_spot.py's: the exploiter against the general exploiter it started from, both against the main, which always plays the character. Their
odds at the same positions, then what the general one wins when the other makes its combat cards, all of them or those of one situation. Six gems, as the
yardsticks. The jobs go to the front of the Mac's queue (python/mac_queue.py), whose collect stores them as the blobs data/full/exp/<name>.json.
"""
import json, os, re, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MOST = 12   # analyses waiting at once; more than that means the Mac is off, and the loops add no more
CUT = "data/full/cut6/looks"   # the six-gem copies of a job's nets, until its result is here


def job_name(island, rnd, char):
    return f"look-{island.lower()}{int(rnd):02d}-" + re.sub(r"[^a-z0-9]", "", char.lower())


def blob(name):
    return f"data/full/exp/{name}.json"


def queue(folder, rnd, char, general, exploiter, main):
    """Queues one analysis. folder: the island's (data/full/exabU)."""
    import mac_queue as Q
    from registry import ISLANDS
    from yardstick import six_gem_copy
    from yomi import db
    folder = os.path.relpath(folder).replace("\\", "/")
    island = next(k for k, v in ISLANDS.items() if v["dir"] == folder); name = job_name(island, rnd, char)
    if not os.path.isdir(Q.SHARE):
        raise SystemExit(f"no shared folder at {Q.SHARE}")
    jobs = Q.queued(Q.SHARE)
    if name in [j["name"] for j in jobs + Q.queued(Q.HELD)] or db.get_blob(blob(name)):
        raise SystemExit(f"{name} is queued or done already")
    if sum(j.get("kind") == "look" for j in jobs) >= MOST:
        raise SystemExit(f"{MOST} analyses are waiting for the Mac")
    src = dict(old=general, new=exploiter, target=main); nets = {k: f"{CUT}/{name}/{k}.pt" for k in src}
    for k, p in src.items():
        six_gem_copy(p, nets[k])
    held = os.path.exists(Q.HOLD); share = Q.HELD if held else Q.SHARE   # the Mac's build does not fit new nets for now: `mac_queue.py release` sends them later
    Q.put(make(name, char, nets, {k: os.path.relpath(p).replace("\\", "/") for k, p in src.items()}, min([j["order"] for j in jobs], default=1) - 1), ".", share)
    print(f"{'kept back until the Mac has the new build' if held else 'queued for the Mac'}: {name}", flush=True)


def make(name, char, nets, sources, order, root="."):
    """The job file's contents."""
    from mac_queue import sha
    return {"name": name, "kind": "look", "order": order, "out": "data/full/exp/" + name, "iters": 0, "args": ["--out", name, "--char", char, *(f"{k}={p}" for k, p in nets.items())],
            "nets": {p: sha(os.path.join(root, p)) for p in nets.values()}, "sources": sources,
            "env": {"YOMI_SPEED_INPUTS": "1", "YOMI_ORACLE": "", "YOMI_NO_BACKOUT": "1", "YOMI_TURN_BUDGET": "50"}}


def keep(job, res, log):
    """A result the Mac sent: into the run database, and the copies of its nets go."""
    from yomi import db
    db.put_blob(blob(job["name"]), dict(res, nets=job["sources"], log=log))
    shutil.rmtree(os.path.join(CUT, job["name"]), ignore_errors=True)   # made by queue()
    print("\n".join(lines(job["name"], res)))


def lines(name, r, top=6):
    """The result in words. Pure."""
    w = {a["arm"]: a for a in r["worth"]}; x = r["exploiters"]; base, all_, card = w["none"], w["all"], w["card"]
    out = [f"{name}: against the main as {r['char']} the general exploiter wins {base['win_rate']:.3f}, this one {all_['win_rate']:.3f}; its combat cards alone bring {card['gain']:+.3f} (se {card['se']:.3f})"]
    d = sorted(zip(x["change"], x["change_se"], x["kinds"], x["mix"]["old"], x["mix"]["new"]), key=lambda z: -abs(z[0]))
    out += [f"  {k}: {n:.2f} of its cards, general {o:.2f} ({c:+.3f}, se {se:.3f})" for c, se, k, o, n in d[:top] if abs(c) > 2 * se]
    s = sorted((a for a in r["worth"] if a["arm"].startswith("card, ") and a["share"] > 0), key=lambda a: -a["gain"] / a["share"])
    out += [f"  its cards only at {a['arm'][6:]}: {a['gain']:+.3f} (se {a['se']:.3f}) from {a['share'] / card['share']:.0%} of the cards" for a in s[:top] if a["gain"] > 2 * a["se"]]
    return out


def main(a):
    from yomi import db
    if len(a) == 7 and a[0] == "add":
        queue(*a[1:])
    elif a[:1] == ["show"] and len(a) <= 2:
        for n in sorted(db.blob_names("%look-%")):
            n = os.path.basename(n).removesuffix(".json")
            if n.startswith("look-") and (len(a) == 1 or a[1] == n):
                r = db.get_blob(blob(n)); print(r["log"] if len(a) == 2 else "\n".join(lines(n, r)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    os.chdir(os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main(sys.argv[1:])
