"""How exploitable is each loop, measured the same way every few rounds? (Cale, 2026-12-26: "My concern is that we just don't know if we're making progress")

  python python/yardstick.py tick [--dry]    queues a run on the Mac for every active loop whose newest main is EVERY rounds past its last measurement
  python python/yardstick.py show            the measurements of every loop, how much of the cast it has attacked and, once that is all of it, whether the last two moved

A measurement: a copy of the loop's main trains ITERS iterations against that main (held fixed, six gems, seed 1). It starts at one half, so what it wins above
that is a lower bound on what can be won against the net. The number is its mean win rate over the last WINDOW iterations. Two measurements in a row that are
not at least NOISE lower than the one before: the rounds between did not help, and the method is changed instead of running more of them. That is judged only
once the loop has attacked every character: until then the copy still finds the characters that had no exploiter of their own (Cale, 2026-12-29).
The runs go through python/mac_queue.py; `mac_queue.py collect` brings them back.
"""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R

EVERY, ITERS, WINDOW, NOISE, CAST = 15, 3000, 500, 0.01, 22
INPUTS = 2515   # the encoder's inputs with six gems; the columns after them are Orange and Diamond's


def name(island, rnd):
    return f"eh-{island.lower()}{rnd:02d}-from-{island.lower()}{rnd:02d}-s1"


def parse(run):
    """(island, round) of a measurement's run name, else None. An "e" at the end: the same run started again on the compact engine (X r31, 2026-12-30)."""
    m = re.fullmatch(r"eh-([a-z])(\d+)-from-\1\2-s1e?", run)
    return (m[1].upper(), int(m[2])) if m else None


def due(measured, newest):
    """The round to measure now: the newest main's (0: the loop's start net) when nothing is measured yet or it is EVERY rounds on, else None."""
    return newest if not measured or newest - max(measured) >= EVERY else None


def covered(attacked):
    """How many characters had an exploiter of their own; attacked: the loop's runs in order, -1 the whole main."""
    return len({int(c) for c in attacked if c >= 0})


def verdict(values, characters=CAST):
    """values: win rates in round order. characters: how many of the cast the loop has attacked."""
    if characters < CAST:
        return f"{characters} of {CAST} characters attacked, not judged before all are"
    if len(values) < 3:
        return "too few measurements to judge"
    a, b, c = values[-3:]
    return "NO PROGRESS in the last two measurements: change the method" if a - b < NOISE and b - c < NOISE else "still getting harder to exploit"


def six_gem_copy(src, dst):
    import torch
    sd = torch.load(src, map_location="cpu"); sd["body.0.weight"] = sd["body.0.weight"][:, :INPUTS].clone()
    os.makedirs(os.path.dirname(dst), exist_ok=True); torch.save(sd, dst)


def loops():
    return [i for i in R.active_islands() if R.ISLANDS[i].get("loop")]


def tick(dry=False):
    import mac_queue
    done = [d for d in os.listdir("data/full/exp")] + [j["name"] for j in mac_queue.queued(mac_queue.SHARE)]
    for i in loops():
        measured = [p[1] for p in map(parse, done) if p and p[0] == i]
        mains = R.finished_mains(i); src = mains[-1] + "/best.pt" if mains else R.ISLANDS[i]["seed"]
        rnd = due(measured, R.round_of(mains[-1] + "/") if mains else 0)
        print(f"{i}: measured at {sorted(measured) or 'no'} rounds, newest main {src}: " + ("nothing due" if rnd is None else f"{'would queue' if dry else 'queue'} {name(i, rnd)}"))
        if rnd is not None and not dry:
            net = f"data/full/cut6/{i}-r{rnd:02d}.pt"
            six_gem_copy(src, net); mac_queue.add(name(i, rnd), net, net, str(ITERS), "1")


def attacks(island):
    from yomi import db
    return db.load_exploit(db.exploit_key(f"data/full/exab{island}", "loop-chars")).get("hist") or []


def show():
    from exploit_curve import curve
    from yomi import db
    c = db.connect(); by = {}
    for run in os.listdir("data/full/exp"):
        p = parse(run)
        v = [x for s, x in curve(c, run) if s > ITERS - WINDOW] if p else []
        if v:
            by.setdefault(p[0], []).append((p[1], sum(v) / len(v)))
    for i, pts in sorted(by.items()):
        pts.sort(); print(f"{i}: " + ", ".join(f"r{r} {v:.3f}" for r, v in pts) + "; " + verdict([v for _, v in pts], covered(attacks(i))))
    if not by:
        print("no measurements in the database yet")


if __name__ == "__main__":
    os.chdir(os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if sys.argv[1:2] == ["tick"]:
        tick("--dry" in sys.argv)
    elif sys.argv[1:] == ["show"]:
        show()
    else:
        raise SystemExit(__doc__)
