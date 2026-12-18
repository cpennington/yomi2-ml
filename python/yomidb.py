"""Shim: the database code moved to python/yomi/db.py (package `yomi`, 2026-12-13). `python python/yomidb.py import` still works."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.db import *   # noqa: F401,F403  (public names: connect, do_import, panel_rows, stage_cells, main_stages, ...)
from yomi.db import main

if __name__ == "__main__":
    main(sys.argv)
