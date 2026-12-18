"""scripts/split_league.py: the new spelling of L's main paths and opponent keys; J, K, M pools take the history of their siblings."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python")); sys.path.insert(0, os.path.join(ROOT, "scripts"))


def test_spelling():
    import split_league as S
    assert S.mv("data/full/league/r05-m2-main/best.pt") == "data/full/lm2/r05-reader-main/best.pt"
    assert S.mv("league/r23-m3-exploiter/last") == "lm3/r23-reader-exploiter/last"
    assert S.mv("data/full/league/r07-league-exploiter1/snapshot.pt") == "data/full/league/r07-league-exploiter1/snapshot.pt"
    assert S.mv("zero/r04-reader-main/best") == "zero/r04-reader-main/best"
    assert S.mv("data\\full\\league\\r01-m1-main\\last.pt") == "data\\full\\lm1\\r01-reader-main\\last.pt"


def test_inherit_forms():
    import registry
    for l in "JKM":
        inh = registry.ISLANDS[l]["inherit"]
        assert isinstance(inh, list) and len(inh) == 3 and all(n == 23 for _, n in inh)
    assert isinstance(registry.ISLANDS["G"]["inherit"][0], str)   # a fork keeps the single (dir, round) form
