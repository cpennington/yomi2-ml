"""The panel: how a net does against opponents no league trains against (generalization, not head-to-head).

Opponents: Hard AI, the sealed mains (python/panel_members.py: strong nets in no pool; their mean, the sealed score, is the measure of a net), the newest held-out exploiter
snapshots, and the other islands' newest mains ("field": in training pools, so strength rather than generalization). One row per net in the database (table panel).
Until 2026-12-21 it also played five scripted bots and four weak or early nets (panel_mean, held_out_mean); Cale: no longer useful, so new rows leave those empty.

  python python/panel.py name=path[:feature_limit] ... [--tag island-A-r27]

Every net plays the same seeds, both seats, on the GPU hub (python/hub_eval.py). Games per seat: 4,096 vs Hard AI, 1,024 vs each sealed main (512 before 2026-12-21; the same
seeds and 512 more), 256 vs each exploiter and field net. Repeated runs of one net vary by about sqrt(p(1-p)/n): 0.004 on the sealed score.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_eval
from nets import load_net
import registry
from registry import all_holdout_snapshots, ISLANDS

D = "data/full"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", help="name=path[:feature_limit]")
    ap.add_argument("--hard-games", type=int, default=4096, help="games per seat vs Hard AI")
    ap.add_argument("--games", type=int, default=512, help="games per seat vs each exploiter and field net, times two")
    ap.add_argument("--sealed-games", type=int, default=1024, help="games per seat vs each sealed main")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=f"{D}/panel.jsonl")
    a = ap.parse_args()
    main_hub(a)


def write(a, name, path, row, t0, engine, extra=None):
    versus = {**row, **((extra or {}).get("sealed_by") or {})}
    rec = {"t": time.time(), "tag": a.tag, "name": name, "path": path, "worst": min(versus, key=versus.get), **row,
           "engine": engine, **(extra or {})}
    try:   # the held-out panel table of the run database (2026-12-13); a panel file only if that fails
        from yomi.db import add_panel_row
        add_panel_row(rec)
    except Exception as e:
        print(f"panel row not stored in the database ({e!r}); appended to {a.out}", flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"{name:14s} hard {row['hard']:.3f}" +
          (f"  held-out exploiters {rec['xholdout']:.3f} ({rec['xholdout_n']})" if "xholdout" in rec else "") + (f"  sealed {rec['sealed']:.3f}" if "sealed" in rec else "") + (f"  field {rec['field']:.3f}" if "field" in rec else "") + (f"  HEADLINE {rec['headline']:.3f}" if "headline" in rec else "") + f"  [{time.time() - t0:.0f}s]", flush=True)


def by_character(res):
    """{"c": {character: [wins, games]}, "g": {gem: [wins, games]}} of the net's own side over the panel's games: res holds the match rows in pairs (seat 0, seat 1)."""
    out = {"c": {}, "g": {}}
    for i, rows in enumerate(res):
        seat = i % 2
        for r in rows:
            c, g = (r["c0"], r["g0"]) if seat == 0 else (r["c1"], r["g1"])
            for kind, k in (("c", c), ("g", g)):
                e = out[kind].setdefault(str(k), [0, 0]); e[0] += int(r["winner"] == seat); e[1] += 1
    return out


def main_hub(a):
    """The same panel on the GPU hub: per net, every opponent and seat in one call."""
    ev = hub_eval.HubEval()
    try:
        opps = [("hard", "builtin", a.hard_games)]
        # 2026-12-14: the rolling held-out exploiter snapshots (registry.holdout_snapshots: every 3rd snapshot an island takes is in no pool). Their mean win rate
        # is a column of its own (xholdout, n in xholdout_n).
        xh = [p for p in all_holdout_snapshots(8) if os.path.exists(p)]
        # 2026-12-16 (Cale): the sealed panel mains (python/panel_members.py; in no pool, so a fixed yardstick), the newest 8 held-out exploiter snapshots (above), and a
        # "field" column: the net against the other islands' newest mains (they ARE in training pools: strength, not generalization).
        from yomi.db import sealed_members
        sealed = [(m["name"], m["path"]) for m in sealed_members() if os.path.exists(m["path"])]
        from yomi.db import current_gen
        gen = str(current_gen())   # the panel generation (a string, so it is not read as an opponent column): rows of one generation share the sealed set
        for spec in a.nets:
            name, path, limit = hub_eval.parse(spec)
            t0 = time.time()
            registry.refresh()   # the nets table sees the round that just finished
            me = a.tag[:1] if a.tag[:1] in ISLANDS else ""
            field = []
            for I in ISLANDS:
                ms = [m + "/best.pt" for m in registry.finished_mains(I)]
                if I != me and ms and not ISLANDS[I].get("maxround") and os.path.abspath(ms[-1]) != os.path.abspath(path):
                    field.append((I, ms[-1]))
            matches = [(o, seat, n, 12_000_000) for _, o, n in opps for seat in (0, 1)]
            matches += [((p, 0), seat, a.games // 2, 13_000_000) for p in xh for seat in (0, 1)]
            matches += [((p, 0), seat, a.sealed_games, 14_000_000) for _, p in sealed for seat in (0, 1)]
            matches += [((p, 0), seat, a.games // 2, 15_000_000) for _, p in field for seat in (0, 1)]
            res = ev.play((path, limit), matches)
            row = {}
            for i, (key, _, _) in enumerate(opps):
                row[key] = float(np.mean([hub_eval.rate(res[2 * i + s], s) for s in (0, 1)]))
            extra = {}
            if xh:
                b = 2 * len(opps)
                extra.update({"xholdout": float(np.mean([hub_eval.rate(res[b + 2 * j + s], s) for j in range(len(xh)) for s in (0, 1)])), "xholdout_n": len(xh)})
            b = 2 * len(opps) + 2 * len(xh)
            if sealed:
                by = {n: float(np.mean([hub_eval.rate(res[b + 2 * j + s], s) for s in (0, 1)])) for j, (n, _) in enumerate(sealed)}
                from panel_members import corrected, island_of, offsets
                extra.update({"sealed": corrected(by, island_of(a.tag), offsets(gen)), "sealed_raw": float(np.mean(list(by.values()))), "sealed_by": by, "panel_gen": gen})   # sealed: without the home advantage against the net's own family
                extra.update({"by_char": by_character(res[b:b + 2 * len(sealed)]), "by_char_of": "sealed"})   # win rate with each character and gem against the sealed mains (2026-12-21; before, over the old panel's weak opponents)
            b += 2 * len(sealed)
            if field:
                by = {I: float(np.mean([hub_eval.rate(res[b + 2 * j + s], s) for s in (0, 1)])) for j, (I, _) in enumerate(field)}
                extra.update({"field": float(np.mean(list(by.values()))), "field_by": by})
            parts = [row["hard"]] + [extra[k] for k in ("sealed", "xholdout") if k in extra]
            if "sealed" in extra and "xholdout" in extra:
                extra["headline"] = float(np.mean(parts))   # Hard AI, the sealed mains and the held-out exploiters, a third each
            write(a, name, path, row, t0, "hub", extra)
    finally:
        ev.close()


if __name__ == "__main__":
    main()
