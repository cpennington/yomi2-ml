#!/bin/bash
# Called by run_queue (the supervisor (python/yomi/supervisor.py)) when a queue job ends: bash scripts/job_done.sh <job name> <exit code>
# Stores the job's result (exit code and a short summary) in the database (jobs.result) and, if the job file carries
#   # owner-session: <id>      the session that queued it
#   # expect: <hours>          how long it should take (shown in the result)
# and the `claude` CLI is on PATH, sends the summary to that session: claude -p "<msg>" --cloud <id> --output-format json.
# Failures here are logged to queue/callback.log and never matter to the queue.
cd "$(dirname "$0")/.." || exit 0
export PATH="$PATH:$HOME/.local/bin"   # the supervisor may predate the CLI install and lack it on PATH
F=data/full; Q=$F/queue; b=$1; rc=${2:-?}
J=$Q/done/$b.sh; [ -f $J ] || J=$Q/$b.sh
owner=$(sed -n 's/^# owner-session: *\([A-Za-z0-9_-]*\).*/\1/p' $J 2>/dev/null | head -1)
expect=$(sed -n 's/^# expect: *\(.*\)/\1/p' $J 2>/dev/null | head -1)
PY="env PYTHONPATH=python .venv/Scripts/python.exe"
SUMMARY=$({
  echo "queue job $b ended with exit code $rc at $(date '+%F %T')${expect:+ (expected about $expect h)}"
  for n in $(grep -o 'arm\.sh [A-Za-z0-9_.-]*' $J 2>/dev/null | awk '{print $2}' | sort -u); do
    echo "-- arm $n"
    grep "^$n " $F/panel.log 2>/dev/null | tail -3 | cut -c1-400
    grep "^$n-" $F/exp/exploit.log 2>/dev/null
    grep " $n early-stopped" $F/exp/early.log 2>/dev/null
  done
  for o in $(grep -o '\-\-out [A-Za-z0-9_./-]*' $J 2>/dev/null | awk '{print $2}' | sort -u); do
    [ -f $o/summary.md ] && { echo "-- $o/summary.md (tail)"; tail -40 $o/summary.md; }
  done
  echo "-- log tail (database job_log)"; $PY -m yomi job-log $b 5 2>/dev/null | cut -c1-300
} 2>&1)
printf '%s\n' "$SUMMARY" | $PY -m yomi job-result $b
if [ -n "$owner" ] && command -v claude > /dev/null 2>&1; then
  ( echo "$(date "+%F %T") sending $b to $owner (${#SUMMARY} bytes)" >> $Q/callback.log; timeout 180 claude -p "Queue job $b finished on $(hostname). Summary follows (also in the database: jobs.result)." --cloud "$owner" --output-format json <<< "$SUMMARY" \
      >> $Q/callback.log 2>&1 || echo "$(date '+%F %T') callback for $b failed" >> $Q/callback.log ) &
fi
exit 0
