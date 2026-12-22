"""python/panel.py (2026-12-21): the panel plays Hard AI, the sealed mains, the held-out exploiters and the field, no weak nets; the per-character table is counted against the sealed mains only."""
import os, sys, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import panel
from yomi import db as D


def test_row():
    asked, got = [], []

    class Hub:
        def play(self, me, matches):
            asked.extend(matches)   # the net wins every game against Hard and none against the others
            return [[{"winner": s if o == "builtin" else 1 - s, "c0": 1, "c1": 1, "g0": 2, "g1": 2}] * 4 for o, s, *_ in matches]
        def close(self): pass
    old = panel.hub_eval.HubEval, D.sealed_members, D.current_gen, D.add_panel_row, panel.all_holdout_snapshots, panel.registry.finished_mains
    panel.hub_eval.HubEval, D.sealed_members, D.current_gen, D.add_panel_row = Hub, lambda: [{"name": "S1", "path": __file__}, {"name": "S2", "path": __file__}], lambda: 3, got.append
    panel.all_holdout_snapshots, panel.registry.finished_mains = (lambda n: []), (lambda *a: [])
    try:
        panel.main_hub(types.SimpleNamespace(nets=["E-r1r=x.pt"], tag="E-r01", hard_games=4, games=4, sealed_games=4, out="unused"))
    finally:
        panel.hub_eval.HubEval, D.sealed_members, D.current_gen, D.add_panel_row, panel.all_holdout_snapshots, panel.registry.finished_mains = old
    r, = got
    assert [m[0] for m in asked if isinstance(m[0], str)] == ["builtin"] * 2 and len(asked) == 6
    assert r["hard"] == 1 and r["sealed"] == 0 and r["panel_gen"] == "3" and r["worst"] in ("S1", "S2") and "panel_mean" not in r
    assert r["by_char"] == {"c": {"1": [0, 16]}, "g": {"2": [0, 16]}} and r["by_char_of"] == "sealed"
