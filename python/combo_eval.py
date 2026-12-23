"""Does the exact combo planner improve a net? (rules-review idea 3, 2026-12-22; src/Yomi.Headless/ComboPlanner.cs)

  python python/combo_eval.py --out NAME net=path [net=path ...] --opp builtin [name=path ...] [--games 8192]

Each net plays the same games three ways: its own combos, the planner with life only ("damage"), the planner with the resource ledger's prices ("ledger"). The planner replaces only the
net's own combo choices (YOMI_COMBO_PLANNER, YOMI_COMBO_SEAT, read by the game workers, so every arm and seat gets a hub of its own). Stores the blob data/full/exp/NAME.json.
Env: YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50, YOMI_EXE = an engine with the planner."""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ARMS, SEED = {"own": "", "damage": "damage", "ledger": "ledger"}, 19_000_000
CHUNK = 128   # games per seat and opponent between two looks at the pause file
VAR = {"combo": "YOMI_COMBO_PLANNER", "main": "YOMI_MAIN_PLANNER"}


def gain(a, b):
    """Win rate a minus b and its standard error for two lists of 0/1 results of the same seeds (paired). Pure."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), float(d.std() / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("nets", nargs="+"); ap.add_argument("--opp", nargs="+", default=["builtin"]); ap.add_argument("--games", type=int, default=8192)
    ap.add_argument("--out", required=True); ap.add_argument("--planner", choices=list(VAR), default="combo", help="main: the look-ahead planner for the choices between combats (MainPlanner.cs)")
    ap.add_argument("--arms", nargs="*", default=None, metavar="NAME=SETTING", help="instead of damage and ledger, e.g. two=2,16,2 for --planner main; the net's own choices are always played")
    ap.add_argument("--models", nargs="*", default=[], metavar="PATH", help="nets that stand in for the opponent in the copies of an arm net:...,3,<their count>")
    a = ap.parse_args()
    arms = ARMS if a.arms is None else {"own": "", **dict(x.split("=", 1) for x in a.arms)}
    import hub_eval
    from yomi.db import put_blob
    nets = [x.split("=", 1) for x in a.nets]; opps = [(o, o) if "=" not in o else tuple(o.split("=", 1)) for o in a.opp]
    won = {}
    for arm, prices in arms.items():
        for seat in (0, 1):
            os.environ[VAR[a.planner]], os.environ["YOMI_COMBO_SEAT"] = prices, str(seat)
            ev = hub_eval.HubEval(); mix = prices.startswith("net:") and prices.split(",")[3:4] == ["3"]
            if mix:
                assert int(prices.split(",")[4]) == len(a.models), "the arm's fifth number is the number of --models"
                ev.models = [(m, 0) for m in a.models]
            try:
                for n, p in nets:
                    parts = []
                    for off in range(0, a.games, CHUNK):   # small parts, so a pause (Cale plays a game on this computer; HubEval.play looks for it) waits a minute or two, not an arm
                        parts.append(ev.play((p, 0), [(o if o == q else (q, 0), seat, min(CHUNK, a.games - off), SEED + 100_000 * seat + off) for o, q in opps]))
                        assert bool(ev.model_rows) == mix, "the stand-in nets played no decision, or played in another arm"
                    for (o, _), rows in zip(opps, [[r for x in parts for r in x[i]] for i in range(len(opps))]):
                        won.setdefault((n, o, arm), []).extend(r["winner"] == seat for r in sorted(rows, key=lambda r: r["seed"]))
            finally:
                ev.close()
    out = {}; planned = [x for x in arms if x != "own"]
    if len(planned) > 1:   # the arms against the first planner arm, per opponent and over all of them
        for n, _ in nets:
            for arm in planned[1:]:
                pairs = [(won[n, o, arm], won[n, o, planned[0]]) for o, _ in opps]
                for o, (x, y) in [*zip([o for o, _ in opps], pairs), ("all opponents", ([v for p in pairs for v in p[0]], [v for p in pairs for v in p[1]]))]:
                    g, se = gain(x, y); out[f"{n} vs {o}, {arm} against {planned[0]}"] = dict(rate=float(np.mean(x)), gain=g, se=se)
                    print(f"{n:6s} vs {o:13s} {arm} against {planned[0]}: {g:+.4f} (se {se:.4f})", flush=True)
    for n, _ in nets:
        for o, _ in opps:
            own = won[n, o, "own"]
            for arm in arms:
                g, se = gain(won[n, o, arm], own)
                out[f"{n} vs {o}, {arm}"] = dict(rate=float(np.mean(won[n, o, arm])), gain=g, se=se)
                print(f"{n:6s} vs {o:8s} {arm:7s} {np.mean(won[n, o, arm]):.4f}  gain {g:+.4f} (se {se:.4f})", flush=True)
    put_blob(f"data/full/exp/{a.out}.json", dict(nets=dict(nets), opponents=dict(opps), games=2 * a.games, results=out, **({"models": a.models} if a.models else {})))


if __name__ == "__main__":
    main()
