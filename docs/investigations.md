# Investigations

The list of research questions we mean to come back to (2026-12-22, Cale). The queue holds jobs and the research log holds what was done; neither knows about an idea nobody has queued yet, or a finished job whose follow-up was never started. This list does.

Each entry has a title, a next step, a priority (1 to 3) and one of these states:

| State | Becomes due when |
|---|---|
| open | nobody has added a note for 1, 3 or 7 days (priority 1, 2, 3) |
| waiting | the queue job, island round or other investigation it names is finished; the job is not in the queue; or Cale has not answered for 3 days |
| parked | its date has come (a date is required) |
| done, dropped | never; both need a result or a reason |

What is due comes back by itself:
- The supervisor sends the due list to the session that looks after the experiments (scripts/notify_owner.sh), after an island round and at most every 12 hours.
- A finished job's message names the investigations that waited for it and their next steps (scripts/job_done.sh).
- The dashboard's Experiments tab shows the list, due entries first.

Commands: `yomi inv help` (python/yomi/investigations.py). The entries are in yomi.db (tables investigations and investigation_notes). docs/future-tests holds the longer designs; an entry's next step can point at one.
