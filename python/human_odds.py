"""Do people play what our nets would play? Reads the files of `Yomi.ReplayReview --odds` and compares each player's choices with the net's odds at the same choices.

  .venv/Scripts/python.exe python/human_odds.py T14=data/replays/study-T-r14.jsonl E23=data/replays/study-E-r23.jsonl [--strong P1]

The files come from other people's games: they stay in data/, and players are codes. Differences are actual minus expected (the net's odds added up over the same
choices); standard errors are over games."""
import argparse, collections, json
import numpy as np

KINDS = ["slow attack", "fast attack", "reversal attack", "slow throw", "fast throw", "dodge", "low block", "high block", "full block"]
LOW = 0.05


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    for r in rows:
        p = np.array([o[2] for o in r["options"]]); p = p / max(p.sum(), 1e-9)
        r["p"], r["chosen"], r["kind"] = p, float(p[r["at"]]), r["options"][r["at"]][1]
        r["low"], r["low_net"] = float(p[r["at"]] < LOW), float(p[p < LOW].sum())
        r["own"] = float((p * p).sum())   # the chance the net would give its own choice, on average
        r["exp"] = collections.Counter()
        for o, q in zip(r["options"], p):
            r["exp"][o[1]] += float(q)
    return rows


def per_game(rows, f):
    """Mean of f over the choices, with its standard error over games."""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        g[r["game"]][0] += f(r); g[r["game"]][1] += 1
    s, n = np.array([v[0] for v in g.values()]), np.array([v[1] for v in g.values()], float)
    m = s.sum() / n.sum(); k = len(n)
    return m, float(np.sqrt(k / max(k - 1, 1) * ((s - m * n) ** 2).sum()) / n.sum())


SITUATIONS = [("own turn", lambda r: r["active"]), ("other's turn", lambda r: not r["active"]), ("turns 1 to 5", lambda r: r["turn"] <= 5), ("turns 6 to 10", lambda r: 6 <= r["turn"] <= 10),
              ("from turn 11", lambda r: r["turn"] > 10), ("own life at most 35", lambda r: r["life"] <= 35), ("its life at most 35", lambda r: r["oppLife"] <= 35),
              ("own hand at most 5", lambda r: r["hand"] <= 5), ("own hand 10 or more", lambda r: r["hand"] >= 10), ("its hand at most 5", lambda r: r["oppHand"] <= 5)]


def main():
    a = argparse.ArgumentParser(); a.add_argument("files", nargs="+"); a.add_argument("--strong", default="P1"); a = a.parse_args()
    nets = {x.split("=", 1)[0]: load(x.split("=", 1)[1]) for x in a.files}
    who = {"strong": lambda r: r["name"] == a.strong, "others": lambda r: r["name"] not in (a.strong, "Yomibot")}
    flagged = {}
    for net, rows in nets.items():
        rows = [r for r in rows if not r["unknownGem"]]
        print(f"== {net}: {len({r['game'] for r in rows})} games without the gems the nets do not know")
        for w, sel in who.items():
            for part, on in (("combat", True), ("other choices", False)):
                rs = [r for r in rows if sel(r) and r["combat"] == on]
                f = lambda k: "%.3f (se %.3f)" % per_game(rs, k)
                print(f"  {w:7} {part:14} {len(rs):6} choices   chance of the one made {f(lambda r: r['chosen'])}, net's own {f(lambda r: r['own'])}   under 5%: {f(lambda r: r['low'])}, net's own {f(lambda r: r['low_net'])}"
                      f"   favorite {f(lambda r: float(r['at'] == 0))}   log loss {f(lambda r: -np.log(max(r['chosen'], 1e-4)))}")
        for w, sel in who.items():
            rs = [r for r in rows if sel(r) and r["combat"]]
            print(f"  -- {w}: share of each kind in combat, actual / the net's / difference (se)")
            for k in KINDS:
                act, exp, (d, se) = np.mean([r["kind"] == k for r in rs]), np.mean([r["exp"][k] for r in rs]), per_game(rs, lambda r: (r["kind"] == k) - r["exp"][k])
                print(f"     {k:16} {act:.3f} / {exp:.3f} / {d:+.3f} ({se:.3f})")
        rs = [r for r in rows if who["strong"](r) and r["combat"]]
        for s, on in SITUATIONS:
            q = [r for r in rs if on(r)]
            if len(q) < 80:
                continue
            for k in KINDS:
                d, se = per_game(q, lambda r: (r["kind"] == k) - r["exp"][k]); lo = np.mean([r["kind"] == k and r["low"] for r in q])
                if abs(d) >= 0.05 and abs(d) > 3 * se:
                    flagged.setdefault((s, k), {})[net] = (len(q), d, se, lo)
    print("== the strong player's largest differences by situation, where every net agrees (3 se, 5 points)")
    for (s, k), v in sorted(flagged.items(), key=lambda x: -abs(np.mean([y[1] for y in x[1].values()]))):
        if len(v) == len(nets):
            print(f"  {s:22} {k:16} " + "   ".join(f"{n}: {d:+.3f} (se {se:.3f}, {c} cards, under 5% {lo:.3f})" for n, (c, d, se, lo) in v.items()))
    if len(nets) > 1:   # how much the nets agree with each other: the yardstick for how much a person should agree with one
        (na, A), (nb, B) = list(nets.items())[:2]; at = lambda r: (r["game"], r["player"], r["step"], r["phase"]); other = {at(r): r for r in B}
        pairs = []
        for r in A:
            q = other.get(at(r))
            if q is None or r["unknownGem"] or not r["combat"] or not who["strong"](r):
                continue
            pb = {o[0]: x for o, x in zip(q["options"], q["p"])}; b = np.array([pb.get(o[0], 0.0) for o in r["options"]]); mix = 0.5 * r["p"] + 0.5 * b
            pairs.append(dict(game=r["game"], meet=float((r["p"] * b).sum()), low=float(b[r["p"] < LOW].sum()), low2=float(r["p"][b < LOW].sum()), top=float(r["p"].argmax() == b.argmax()),
                              ll=-float((b * np.log(np.maximum(r["p"], 1e-4))).sum()), moved=float(np.abs(r["p"] - b).sum() / 2), pa=r["chosen"], pm=float(mix[r["at"]]), sure=float(r["p"].max()), hit=float(r["at"] == r["p"].argmax())))
        f = lambda k: "%.3f (se %.3f)" % per_game(pairs, lambda r: r[k])
        print(f"== at the strong player's {len(pairs)} combat cards, {nb}'s choice as {na} sees it: chance {f('meet')}, under 5% {f('low')} (the other way {f('low2')}), same favorite {f('top')}, log loss {f('ll')}, odds moved {f('moved')}")
        for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)):
            q = [r for r in pairs if lo <= r["sure"] < hi]
            if q:
                print(f"   {na}'s favorite at {lo:.2f} to {min(hi, 1):.2f}: {len(q):4} cards, the player made it {np.mean([r['hit'] for r in q]):.3f}, {nb} has the same favorite {np.mean([r['top'] for r in q]):.3f}")
    if len(nets) > 1:   # choices no net gives 5%
        key = lambda r: (r["game"], r["player"], r["step"], r["phase"])
        by = [{key(r): r for r in rows if who["strong"](r) and not r["unknownGem"] and r["combat"]} for rows in nets.values()]
        both = [k for k in by[0] if all(k in b and b[k]["low"] for b in by)]; n = sum(all(k in b for b in by) for k in by[0])
        c = collections.Counter(by[0][k]["kind"] for k in both); fav = collections.Counter(by[0][k]["options"][0][1] for k in both)
        print(f"== {len(both)} of the strong player's {n} combat cards are under 5% for every net: {dict(c.most_common())}; the first net's favorite there: {dict(fav.most_common())}")


if __name__ == "__main__":
    main()
