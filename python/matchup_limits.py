"""Limits on the true value of every character matchup, from exploiters (2026-12-24, Cale: "use per-character or per-matchup exploiter win rates (compared to net win rates) to put
wider confidence intervals on uncertain matches").

Character A's chance against B under optimal play on both sides lies between what our net still wins with A when the exploiter plays B (a lower limit: a perfect opponent would leave our net
no more than A is worth) and what an exploiter wins with A when our net plays B (an upper limit). Both hold for a perfect exploiter; a real one leaves the range too narrow, never too wide
(apart from chance). Of several exploiters of one net the one that wins more counts, cell by cell; of several nets the tightest limit counts.

  python python/matchup_limits.py --out matchup-limits T8=swap-map-t8-e,swap-map-t8-f D56=swap-map-d56-e,swap-map-d56-f     # names of swap_test.py --map results
"""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def net_limits(maps):
    """maps: [{"A vs B": [deals, the net's own win rate with A against itself, gain, se]}], one an exploiter of the same net.
    {(A, B): (point, low, high)} for every ordered pair; point: the net against itself, both ways."""
    win = lambda a, b: max(m[f"{a} vs {b}"][1] + m[f"{a} vs {b}"][2] for m in maps)   # an exploiter with a, the net with b
    own = lambda a, b: maps[0][f"{a} vs {b}"][1]
    pairs = [tuple(k.split(" vs ")) for k in maps[0]]
    return {(a, b): ((own(a, b) + 1 - own(b, a)) / 2, 1 - win(b, a), win(a, b)) for a, b in pairs if f"{b} vs {a}" in maps[0]}


def combine(nets):
    """nets: {name: net_limits(...)}. {(A, B): (mean point, highest low, lowest high)}."""
    L = list(nets.values())
    return {k: (sum(n[k][0] for n in L) / len(L), max(n[k][1] for n in L), min(n[k][2] for n in L)) for k in L[0]}


def report(name, lim, se):
    v = [(a, b, *x) for (a, b), x in lim.items() if a < b]; w = sorted(x[4] - x[3] for x in v)
    lop = [x for x in v if abs(x[2] - 0.5) > 0.1]; sure = [x for x in v if x[3] > 0.5 + 2 * se or x[4] < 0.5 - 2 * se]
    print(f"{name}: {len(v)} matchups, range {sum(w) / len(w):.3f} wide on average ({w[len(w) // 10]:.3f} to {w[-len(w) // 10]:.3f}); {len(lop)} look lopsided (over 60:40), "
          f"in {len(sure)} the favorite is certain by the limits (2 se = {2 * se:.3f})")
    return v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args()
    from yomi.db import connect, put_blob
    db = connect(); nets, se = {}, 0.0
    for spec in a.nets:
        n, names = spec.split("=", 1); maps = []
        for m in names.split(","):
            maps.append(json.loads(db.execute("SELECT body FROM blobs WHERE name=?", (f"full/exp/{m}.json",)).fetchone()[0])["map"]["matchup"])
        d = [x[0] for x in maps[0].values()]; se = max(se, 0.5 / math.sqrt(sum(d) / len(d)))
        nets[n] = net_limits(maps); report(n, nets[n], se)
    both = combine(nets); v = sorted(report("together", both, se), key=lambda x: x[4] - x[3])
    for x in v[:12] + v[-12:]:
        print(f"  {x[0] + ' vs ' + x[1]:28} net {x[2]:.2f}  between {x[3]:.2f} and {x[4]:.2f}")
    put_blob(f"data/full/exp/{a.out}.json", dict(se=se, nets={n: {f"{k[0]} vs {k[1]}": x for k, x in l.items()} for n, l in nets.items()}, together={f"{k[0]} vs {k[1]}": x for k, x in both.items()}))


if __name__ == "__main__":
    main()
