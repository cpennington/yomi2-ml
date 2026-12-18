"""Shim: moved to python/yomi/pools.py (`python -m yomi pools parity`, 2026-12-13)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.pools import *   # noqa: F401,F403
from yomi.pools import parity

if __name__ == "__main__" and sys.argv[1:] == ["parity"]:
    from yomi import db
    db.do_import(quiet=True)
    sys.exit(1 if parity() else 0)
