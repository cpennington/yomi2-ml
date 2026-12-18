"""The yomi application: one place for the league's data and control code (consolidation started 2026-12-13).

    python -m yomi db import|status|parity|next-round|forget|mark-archived   the run database (data/full/yomi.db, authoritative)
    python -m yomi plan [--islands ...] [--source db|files]                   island settledness and which island to train next
    python -m yomi retire [--delete]                                         delete files the database fully holds (checks first)
    python -m yomi supervise [--dry-run]                                      the league supervisor (port of scripts/league.sh)
    python -m yomi pools parity                                               registry pools from the database against the files

Modules: yomi.db (the database), yomi.planner (settledness), yomi.pools (registry pools from the database), yomi.cli (the commands).
The old script names (python/yomidb.py, island_status.py, poolsdb.py) are shims that call into here.
"""
