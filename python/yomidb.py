"""Shim: the database code moved to python/yomi/db.py and db_import.py (package `yomi`, 2026-12-13). `python python/yomidb.py import` still works."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.db import *   # noqa: F401,F403  (public names: connect, panel_rows, stage_cells, main_stages, ...)
from yomi.db_import import main, parse_research_log   # noqa: F401

if __name__ == "__main__":
    main(sys.argv)
