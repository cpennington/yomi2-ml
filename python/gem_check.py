"""How well a net plays with each of the eight gems, against one fixed net and against Hard AI (Cale, 2026-12-25: Orange and Diamond in the general training).

  YOMI_GEM_INPUTS=1 YOMI_GEMS8=1 python python/gem_check.py --against data/full/exabU/r10-reader-main/best.pt --net U-r10=... --net U-r16=... [--games 1024]

For each gem: the net's seat plays that gem, everything else is dealt from all eight. The deals are the same for every net, and the fixed net's own row shows how strong the gem itself is, so what a net
gained with a gem is its row minus that one."""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GEMS = ("Red", "Green", "Blue", "Black", "White", "Purple", "Orange", "Diamond")


def jobs(against, games):
    """(opponent, seat, games, first seed, the gem's engine option) for every gem, opponent and seat."""
    return [(o, s, games, 98_000_000 + 100_000 * g, f"--g{s} {g}") for o in (against, "builtin") for g in range(len(GEMS)) for s in (0, 1)]


def table(rows):
    """{(net, opponent, gem): win rate} -> lines, one per net and opponent."""
    nets = list(dict.fromkeys(k[0] for k in rows)); L = ["net        against  " + " ".join(f"{g:>8}" for g in GEMS)]
    return "\n".join(L + [f"{n:<10} {o:<8} " + " ".join(f"{rows[(n, o, g)]:8.3f}" for g in GEMS) for o in ("the net", "Hard AI") for n in nets])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--against", required=True); ap.add_argument("--net", action="append", required=True, help="tag=checkpoint"); ap.add_argument("--games", type=int, default=1024, help="a seat")
    ap.add_argument("--name", default="gem-check"); a = ap.parse_args()
    assert os.environ.get("YOMI_GEM_INPUTS") == "1" and os.environ.get("YOMI_GEMS8") == "1", "needs YOMI_GEM_INPUTS=1 YOMI_GEMS8=1"
    from hub_eval import HubEval
    from yomi.db import put_blob
    ev = HubEval(); rows = {}; js = jobs((a.against, 0), a.games)
    try:
        for spec in a.net:
            tag, path = spec.split("=", 1); got = {}
            for (o, s, _, _, g), res in zip(js, ev.play((path, 0), js)):
                assert all(r[f"g{s}"] == int(g.split()[1]) for r in res), "the engine did not deal the gem that was asked for"
                got.setdefault((tag, "Hard AI" if o == "builtin" else "the net", GEMS[int(g.split()[1])]), []).extend(1.0 if r["winner"] == s else 0.5 if r["winner"] < 0 else 0.0 for r in res)
            rows.update({k: float(np.mean(v)) for k, v in got.items()})
    finally:
        ev.close()
    print(table(rows) + f"\nse of a cell about {0.5 / np.sqrt(2 * a.games):.3f}"); put_blob(f"gemcheck/{a.name}", dict(against=a.against, nets=a.net, games=a.games, rows={"|".join(k): v for k, v in rows.items()}))


if __name__ == "__main__":
    main()
