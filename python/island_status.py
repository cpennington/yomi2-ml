"""Shim: the planner moved to python/yomi/planner.py (`python -m yomi plan`, 2026-12-13). The old command line still works."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.planner import *   # noqa: F401,F403
from yomi.planner import main

if __name__ == "__main__":
    main()
