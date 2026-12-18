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


def test_pairs_go_to_their_table(tmp_path):
    from yomi import db as D
    d = D.connect(str(tmp_path / "t.db")); games, agg = {}, {}
    D.ingest_row(d, 1, {"step": 1, "t": 1.0, "games": {"games": 3, "pairs": {"A|r|B|g": [2, 1, 1, 0]}}}, games, agg)
    D.ingest_row(d, 1, {"step": 2, "t": 2.0, "games": {"games": 3, "pairs": {"A|r|B|g": [1, 1, 0, 0]}}}, games, agg)
    D.flush_agg(d, 1, agg)
    assert "pairs" not in games and games["games"] == 6
    assert d.execute("SELECT n, wins0, wins1, draws FROM stage_pairs").fetchall() == [(3, 2, 1, 0)]


def test_stage_curves_derive_gem_tallies(tmp_path):
    from yomi import db as D
    d = D.connect(str(tmp_path / "t.db")); d.execute("INSERT INTO stages(id, dir, status) VALUES(1, 'x/y', 'done')")
    D.ingest_row(d, 1, {"step": 1, "t": 1.0, "games": {"games": 3, "pairs": {"A|r|B|g": [3, 2, 1, 0]}}}, {}, agg := {}); D.flush_agg(d, 1, agg); d.commit()
    g = D.stage_curves(d, only=["x/y"])["x/y"]["games"]
    assert g["gempairs"]["r|g"] == [3, 2, 1, 0] and g["chargems"]["A|r"] == [3, 2, 3]
