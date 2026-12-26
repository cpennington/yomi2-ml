"""The league script waits for the PAUSE file of the tree with the data, also when it runs from a pinned copy of the code (data/code/<hash>/python)."""
import os, subprocess, sys

PYTHON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python")


def test_pause_file_is_in_the_data_tree(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import league_two_pop as L; print(L.PAUSE)"], cwd=PYTHON, env=dict(os.environ, YOMI_ROOT=str(tmp_path)),
                         capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert out.stdout.strip() == os.path.join(str(tmp_path), "data", "full", "PAUSE"), out.stderr[-500:]
