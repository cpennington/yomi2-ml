"""Supervisor.ready and run(proc=): a command that loads early goes on only when run says so, and ends by itself if the supervisor does (2026-12-31)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from yomi.supervisor import Supervisor

CHILD = "import sys; print('loaded', flush=True); line = sys.stdin.readline(); print('goes on' if line else 'left alone', flush=True); sys.exit(3 if line else 0)"


def bare():
    s = Supervisor.__new__(Supervisor); s.dry, s.env = False, dict(os.environ); s.disk_watch = lambda: None
    return s


def test_it_waits_and_then_goes_on(tmp_path):
    s, log = bare(), str(tmp_path / "log"); cmd = [sys.executable, "-c", CHILD]
    p = s.ready(cmd, log, s.env)
    assert s.run([sys.executable, "-c", "print('the panel')"], log=log) == 0 and p.poll() is None
    assert s.run(cmd, log=log, proc=p) == 3
    assert open(log).read().split("\n")[-2] == "goes on"


def test_it_ends_without_the_supervisor(tmp_path):
    s, log = bare(), str(tmp_path / "log"); p = s.ready([sys.executable, "-c", CHILD], log, s.env)
    p.stdin.close(); assert p.wait(timeout=30) == 0 and "left alone" in open(log).read()


def test_one_that_ended_early_tells_its_exit_code(tmp_path):
    s, log = bare(), str(tmp_path / "log"); p = s.ready([sys.executable, "-c", "import sys; sys.exit(5)"], log, s.env); p.wait(timeout=30)
    assert s.run(["not", "started"], log=log, proc=p) == 5


def test_a_dry_run_starts_nothing():
    s = bare(); s.dry = True
    assert s.ready(["nothing"], "nowhere", {}) is None
