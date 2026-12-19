"""The elite set selection (python/elite.py, Cale 2026-12-19): strongest first, distinct from every member, a stronger near-copy replaces its twin, size cap."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import elite as E

# nets on a line: the distance of two nets is the gap of their positions
POS = {"a": 0.0, "b": 0.01, "c": 0.10, "d": 0.11, "e": 0.30, "weak": 0.50}
D = lambda x, y: abs(POS[x] - POS[y])


def test_close_copies_are_skipped_or_replaced():
    r = E.select([("a", 0.88), ("b", 0.87), ("c", 0.875), ("d", 0.879)], D, size=12, cutoff=0.05, band=0.02)
    assert r == ["a", "d"], r   # b is a copy of a (weaker); d is stronger than its twin c and replaces it


def test_a_stronger_copy_replaces_the_member():
    r = E.select([("a", 0.86), ("b", 0.88)], D, cutoff=0.05)
    assert r == ["b"]


def test_quality_band_and_size_cap():
    r = E.select([("a", 0.88), ("e", 0.86), ("weak", 0.80)], D, cutoff=0.05, band=0.02)
    assert r == ["a", "e"], "weak is more than the band under the best"
    r = E.select([("a", 0.88), ("c", 0.879), ("e", 0.878)], D, size=2, cutoff=0.05, band=0.02)
    assert r == ["a", "c"], "a full set keeps the strongest"
    assert E.select([], D) == []
