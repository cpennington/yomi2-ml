"""Sealed panel members (python/panel_members.py): no pool or exploiter opponent list contains them; the panel and the member tool load."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_sealed_nets_leave_every_list():
    import registry
    keep, gone = "data/full/seedE/r01-reader-main/best.pt", "data/full/lm1/r20-reader-main/best.pt"
    real = registry.sealed_paths
    registry.sealed_paths = lambda: {registry._key(gone)}
    try:
        assert registry.without_sealed([keep, gone, "builtin"]) == [keep, "builtin"]
        assert registry.without_sealed([keep]) == [keep]
    finally:
        registry.sealed_paths = real


def test_tools_load():
    for f in ("panel.py", "panel_members.py"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "python", f), "--help"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-300:]


def test_panel_generations_endpoint():
    import json
    import dashboard
    d = json.loads(dashboard.panel_generations())
    assert isinstance(d["gens"], list) and isinstance(d["data"], dict)
    assert all(set(g) >= {"gen", "members"} for g in d["gens"])
