"""The engine's deal of characters and gems from a game seed, in Python (2026-12-15), so the trainer can know which characters a game will have before it
picks the opponent. Port of src/Yomi.Headless/Program.cs SetupDealt's balanced schedule, which the hub uses for every game (the random schedule, a hashed seed into System.Random,
is not used by training or the panel).

  python python/deal.py --check [--games 256]    plays a few games on the hub and compares the recorded (c0, c1, g0, g1) with this port

The lists are the engine's `validCharactersForRandomSelect` / `validGemsForRandomSelect`; their order is learned from the recorded games (check) and cached in
data/full/deal-lists.json, because the rows only carry the enum values.
"""
import json, os, sys

MBIG = 2147483647


def w32(x):   # C# int arithmetic wraps
    return ((x + 2**31) % 2**32) - 2**31
LISTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "full", "deal-lists.json")


class NetRandom:
    """System.Random(seed) of .NET (the seeded, compatibility implementation)."""
    def __init__(self, seed):
        seed = ((seed + 2**31) % 2**32) - 2**31
        sub = MBIG if seed == -2**31 else abs(seed)
        mj = 161803398 - sub
        a = [0] * 56; a[55] = mj; mk = 1
        for i in range(1, 55):
            ii = (21 * i) % 55
            a[ii] = mk; mk = w32(mj - mk)
            if mk < 0: mk += MBIG
            mj = a[ii]
        for _ in range(1, 5):
            for i in range(1, 56):
                a[i] = w32(a[i] - a[1 + (i + 30) % 55])
                if a[i] < 0: a[i] += MBIG
        self.a, self.i, self.j = a, 0, 21

    def _internal(self):
        self.i = self.i + 1 if self.i + 1 < 56 else 1
        self.j = self.j + 1 if self.j + 1 < 56 else 1
        r = w32(self.a[self.i] - self.a[self.j])
        if r == MBIG: r -= 1
        if r < 0: r += MBIG
        self.a[self.i] = r
        return r

    def next(self, n):
        return int(self._internal() * (1.0 / MBIG) * n)


def gcd(a, b):
    return a if b == 0 else gcd(b, a % b)


def indices(seed, nchars, ngems, base=1):
    """(c0, g0, c1, g1) as indices into the valid lists for a game seed: the engine's balanced schedule (the hub plays every game with --schedule balanced
    --schedule-base 1; src/Yomi.Headless/Program.cs Balanced): game i = seed - base walks every (c0, c1, g0, g1) once per C^2 * G^2 games."""
    C, G = nchars, ngems; CC, GG = C * C, G * G
    k = (((seed - base) % (CC * GG)) + CC * GG) % (CC * GG)
    p, r = k % CC, k // CC
    m = CC + 1
    while gcd(m, GG) != 1:
        m += 1
    gi = (r * m + p) % GG
    return p % C, gi % G, p // C, gi // G


def lists():
    return json.load(open(LISTS)) if os.path.exists(LISTS) else None


def deal(seed):
    """(c0, g0, c1, g1) as the engine's enum values for a game seed (needs the lists: run --check once)."""
    L = lists()
    c0, g0, c1, g1 = indices(seed, len(L["chars"]), len(L["gems"]))
    return L["chars"][c0], L["gems"][g0], L["chars"][c1], L["gems"][g1]


def check(games=256):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hub_eval
    ev = hub_eval.HubEval()
    try:
        net = ("data/full/twopop2/r01-steady-main/best.pt", 0)
        rows = [r for rs in ev.play(net, [("builtin", s, games, 14_000_000) for s in (0, 1)]) for r in rs]
    finally:
        ev.close()
    chars = sorted({r[k] for r in rows for k in ("c0", "c1")}); gems = sorted({r[k] for r in rows for k in ("g0", "g1")})
    print(f"{len(rows)} games, {len(chars)} characters, {len(gems)} gems seen")
    # learn the list order: for every seed the port's index tuple must map consistently to the recorded values
    cmap, gmap, bad = {}, {}, 0
    for r in rows:
        c0, g0, c1, g1 = indices(r["seed"], 22, 6)
        for idx, val, m in ((c0, r["c0"], cmap), (c1, r["c1"], cmap), (g0, r["g0"], gmap), (g1, r["g1"], gmap)):
            if m.setdefault(idx, val) != val:
                bad += 1
    print(f"inconsistent assignments: {bad}; {len(cmap)} character indices, {len(gmap)} gem indices mapped")
    if bad == 0 and len(cmap) == 22 and len(gmap) == 6:
        json.dump({"chars": [cmap[i] for i in range(22)], "gems": [gmap[i] for i in range(6)]}, open(LISTS, "w"))
        print("lists saved to", LISTS)
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(1 if check(int(sys.argv[sys.argv.index("--games") + 1]) if "--games" in sys.argv else 256) else 0)
    print(__doc__)
