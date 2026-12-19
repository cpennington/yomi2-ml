#!/bin/bash
# bash scripts/job_islands.sh <job name>: after a queue job, apply "# islands-after: <list | none | +I | -I>" from its job file
# (e.g. "# islands-after: D" on the last job of a batch switches D back on; "-D" switches it off). No such line: nothing changes.
cd "$(dirname "$0")/.." || exit 0
F=${F:-data/full}; Q=$F/queue; b=$1
v=$(sed -n 's/^# islands-after: *\([A-Za-z+ -]*\).*/\1/p' $Q/done/$b.sh 2>/dev/null | head -1 | tr -d '\r' | xargs)
[ -n "$v" ] || exit 0
cur=$(cat $F/ISLANDS 2>/dev/null | tr -d '\r' | xargs)
case "$v" in
  none) new="" ;;
  +*)   new="$cur ${v#+}" ;;
  -*)   new=$(for i in $cur; do [ "$i" = "${v#-}" ] || echo $i; done) ;;
  *)    new="$v" ;;
esac
new=$(echo $new)
echo "$new" > $F/ISLANDS
echo "$(date '+%F %T') queue: $b set the islands that train to: ${new:-none} (was: ${cur:-none})" | tee -a $F/league.log
exit 0
