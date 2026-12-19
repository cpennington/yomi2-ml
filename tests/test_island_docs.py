"""Every island in the registry has a story line, and the derived facts build (python/island_docs.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))


def test_every_island_has_a_story():
    import registry, island_docs
    missing = [I for I in registry.ISLANDS if not island_docs.STORY.get(I)]
    assert not missing, f"add a line to island_docs.STORY for {missing}"


def test_reader_flags_parse(tmp_path):
    import island_docs
    p = tmp_path / "x.reader-args"; p.write_text("--no-critic --dormant-every 50 --char-adapters --adapter-rank 16,8")
    r = island_docs.reader_flags(str(p))
    assert r["critic"].startswith("no separate") and "rank 16,8" in r["adapters"] and "every 50" in r["dormant"] and r["redo"] == "off"
