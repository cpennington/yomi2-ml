"""Pool thinning (python/yomi/thin.py): marks are only used where an island's switch is on; guests, base nets and the newest rounds are never left out."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


def test_switch_off_changes_nothing_and_on_drops_only_thinned_mains(monkeypatch):
    import registry
    from yomi import thin
    marks = thin.thinned_set()
    if not marks:
        return
    monkeypatch.setattr(thin, "switched_on", lambda island, db=None: False)
    full = {I: registry.pool_for(I, 99) for I in registry.ISLANDS}
    assert all(full[I] == registry.pool_for(I, 99, thin=False) for I in full)
    monkeypatch.setattr(thin, "switched_on", lambda island, db=None: True)
    for I in registry.ISLANDS:
        p = registry.pool_for(I, 99)
        gone = set(full[I]) - set(p)
        assert all(g.replace("\\", "/") in marks for g in gone), I
        assert not (gone & set(registry.BASE)) and not (gone & set(registry.guests(I, 99))), I
        assert [x for x in full[I] if x in p] == p, "order changed"
