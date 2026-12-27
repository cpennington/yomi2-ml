"""The yomi application: one place for the league's data and control code (consolidation started 2026-12-13).

    python -m yomi db import|status|parity|next-round|forget|mark-archived|...   the run database (data/full/yomi.db, authoritative)
    python -m yomi plan [--islands ...] [--source db|files]                   island settledness and which island to train next
    python -m yomi retire [--delete]                                         delete files the database fully holds (checks first)
    python -m yomi inv [due|show|add|note|done|drop]                          open investigations, their next steps and what is due
    python -m yomi supervise [--dry-run]                                      the league supervisor 

Modules: yomi.db (the database; its tables are in yomi.db_schema, reading files in and the db commands in yomi.db_import), yomi.planner (settledness), yomi.cli (the commands).
The old script names (python/yomidb.py, island_status.py) are shims that call into here.
"""
