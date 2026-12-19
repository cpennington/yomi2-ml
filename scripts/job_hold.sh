#!/bin/bash
# bash scripts/job_hold.sh <job name>: after a queue job (and its callback), wait up to "# hold-after: <minutes>" (a line in
# the job file) before the next job starts, so the owning thread can look at the result and edit or hold later jobs.
# Continues early when data/full/queue/go-<job> appears (that file is deleted). No such line: returns at once.
cd "$(dirname "$0")/.." || exit 0
F=data/full; Q=$F/queue; b=$1
m=$(sed -n 's/^# hold-after: *\([0-9][0-9]*\).*/\1/p' $Q/done/$b.sh 2>/dev/null | head -1)
[ -n "$m" ] || exit 0
echo "$(date '+%F %T') queue: holding up to $m min after $b (create $Q/go-$b to continue)" | tee -a $F/league.log
t=0
while [ $t -lt $((m * 60)) ] && [ ! -f $Q/go-$b ] && [ ! -f $F/STOP ]; do sleep 10; t=$((t + 10)); done
if [ -f $Q/go-$b ]; then rm -f $Q/go-$b; how="go received"; else how="timed out"; fi
echo "$(date '+%F %T') queue: hold after $b over ($how, ${t}s)" | tee -a $F/league.log
exit 0
