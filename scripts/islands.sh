#!/bin/bash
# bash scripts/islands.sh [status | on D | off D | only D | none | all]   (Cale 2026-12-10)
# Which islands train between the experiment queue's jobs: data/full/ISLANDS, re-read by the supervisor at every pass (no restart).
# With none, the queue still runs (one job a minute) and nothing trains; "on D" brings an island back from its latest round.
# A queue job can also switch islands itself: a line "# islands-after: D" (or "none", "+D", "-D") in the job file sets the list
# when that job has finished (scripts/job_islands.sh). A job file holding only `bash scripts/islands.sh none` is a pause marker.
F=${F:-$(cd "$(dirname "$0")/.." && pwd)/data/full}
cur=$(cat $F/ISLANDS 2>/dev/null | tr -d '\r' | xargs)
set_list() { echo "$*" | xargs > $F/ISLANDS; echo "islands that train: ${*:-none} (was: ${cur:-none})"; }
case "${1:-status}" in
  status) echo "islands that train: ${cur:-none}"
          echo "queued: $(ls $F/queue/*.sh 2>/dev/null | wc -l) job(s); next: $(ls $F/queue/*.sh 2>/dev/null | head -1 | xargs -r basename)"
          echo "supervisor: $(tail -n 1 $F/league.log | cut -c1-100)" ;;
  on)   [ -n "$2" ] || { echo "usage: islands.sh on <island>"; exit 1; }
        case " $cur " in *" $2 "*) echo "$2 already trains" ;; *) set_list $cur $2 ;; esac ;;
  off)  [ -n "$2" ] || { echo "usage: islands.sh off <island>"; exit 1; }
        set_list $(for i in $cur; do [ "$i" = "$2" ] || echo $i; done) ;;
  only) [ -n "$2" ] || { echo "usage: islands.sh only <island>"; exit 1; }; set_list $2 ;;
  none) set_list ;;
  all)  set_list A B C D ;;
  *)    echo "usage: islands.sh [status | on D | off D | only D | none | all]"; exit 1 ;;
esac
