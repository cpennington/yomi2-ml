import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import runlog


def test_pairs_derive_the_gem_tallies():
    out = {}
    runlog.tally_pair(out, "A", "B", "r", "g", 0); runlog.tally_pair(out, "A", "B", "r", "g", 1); runlog.tally_pair(out, "B", "A", "g", "g", 0)
    g = runlog.derive_gems(out)
    assert g["pairs"]["A|r|B|g"] == [2, 1, 1, 0]
    assert g["gempairs"]["r|g"] == [2, 1, 1, 0] and g["gempairs"]["g|g"] == [1, 1, 0, 0]
    assert g["chargems"]["A|r"] == [2, 1, 2] and g["chargems"]["B|g"] == [3, 2, 3]
    assert g["chargemopp"]["A|r|g"] == [2, 1, 2]
