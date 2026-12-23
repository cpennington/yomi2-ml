"""Background services must not open terminal windows (2026-12-22: one flashed every 20 seconds while Cale played): every helper they run gets CREATE_NO_WINDOW, and nothing is
started with DETACHED_PROCESS, which leaves a program without a console, so each of its children opens a window of its own."""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_service_code_starts_programs_without_a_window():
    for f in ("python/trainctl.py", "python/yomi/supervisor.py", "python/yomi/retire.py", "python/full_stream.py", "scripts/ensure_service.py"):
        s = open(os.path.join(ROOT, f), encoding="utf-8").read()
        assert not re.search(r"capture_output=True(?!, creationflags=0x08000000)", s), f
        assert "0x00000008" not in s, f
