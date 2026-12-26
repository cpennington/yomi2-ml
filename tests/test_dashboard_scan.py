"""The dashboard's scan (what its refresh thread runs) completes on the real database: a name left undefined in it only shows as a traceback in data/full/dashboard.err."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def test_scan_runs_on_the_real_data():
    import dashboard
    r = dashboard.scan(os.path.join(os.environ.get("YOMI_ROOT") or ROOT, "data"))
    assert isinstance(r, dict) and r


if __name__ == "__main__":
    test_scan_runs_on_the_real_data(); print("ok")
