"""Folder names end up in round order: r100 after r99 (2027-01-01: as text it came before it, and the other loops kept meeting U r99)."""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))


def test_round_100_comes_after_round_99():
    import registry as R, panel_members as P
    d = R.ISLANDS["U"]["dir"]; ms = [f"{d}/r{r:02d}-reader-main" for r in (9, 10, 98, 99, 100, 101)]
    keep = R.active_islands; R.use_fixture([m + n for m in ms for n in ("/last.pt", "/best.pt")], stages=ms); R.active_islands = lambda *a, **k: ["U", "W"]
    try:
        assert R.finished_mains("U") == ms and R.finished_mains("U", last=1) == ms[-1:]
        assert [r for r, _ in P.mains("U")] == [9, 10, 98, 99, 100, 101]
        assert ms[-1] + "/best.pt" in R.peer_mains("W"), "the other loops meet the newest main"
    finally:
        R.active_islands = keep; R.use_fixture(); R._cache["t"] = 0.0
