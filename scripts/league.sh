#!/bin/bash
# The league supervisor: island leagues, one round at a time in turn, forever, until data/full/STOP exists.
# Start, stop and pause it with python/trainctl.py (or the dashboard's controls), not by hand.
#
#   bash scripts/league.sh            # normally started by: python python/trainctl.py start
#
# Islands (each a two-population league: steady + reader, with exploiters):
#   A  data/full/twopop2   the main line (rounds 27+), reader anchored to steady
#   B  data/full/islandB   seeded from sp6 (early self-play lineage), reader not anchored
#   C  data/full/islandC   seeded from the vs-Hard specialist (exp/vshard), reader anchored
# Migration: every island's training pool also holds the other islands' mains, so each has to beat styles it did not
# make. B and C start once the round-30 hook (the Gwen test) has run; until then only A trains.
# Pools (python/registry.py pool_for) hold the island's own earlier mains and exploiters too. Until 2026-12-09 a `seq -w`
# padding bug left them out of B's and C's rounds 2-5; fixed from each island's round 6 (A, at 27+, was never affected).
# After each round both mains play the held-out panel (python/panel.py -> data/full/panel.jsonl): opponents no island
# trains against, the measure of general strength. A ladder runs after A's rounds 30, 34, ...
# Test queue: experiments come first (from 2026-12-07): before every island round the supervisor runs ALL queued jobs, oldest first; islands train only while the queue is empty. (It used to be one job per turn of the islands.) The oldest job in data/full/queue/*.sh runs (one per turn), then
# moves to queue/done/. Jobs are usually fixed-budget A/B arms (scripts/arm.sh); output goes to queue/<job>.log. A job
# cut off by a stop runs again at the next start (finished arms are reused).
# The supervisor restarts itself at the next round boundary when this file changes, so edits take effect without a stop.
# Each round resumes where the island's last finished one left off (the first round without r<N>-reader-main/last.pt);
# a stage that was cut off restarts from scratch, finished stages are reused.
# Stopping: a stage runs at least 300 iterations, then stops after 20 evals (200 iterations) without a new best
# (was 6 evals and no minimum until 2026-12-07; mains cap at 1000, exploiters at 400).
# Recipe: Hard AI in 10% of main-stage games (from round 28; was 34%), breakpoint inputs (reader only; steady is limited to the original 1,413 inputs), oracle critic and joint
# hand guesser in every stage. Hooks: once A's round N is finished, data/full/hooks/after-r<N>.sh runs before the next
# round (then it is renamed .done; if stopped during it, it runs again at the next start). Disk guard: below 20 GB free
# it deletes per-eval checkpoints and hub caches; below 10 GB it stops.
cd "$(dirname "$0")/.."
F=data/full; P=$F/twopop
LOG=$F/league.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
ME=$(cat /proc/$$/winpid)
# one supervisor only (2026-12-09: two ran after a restart and one deleted the other's checkpoints mid-stage): refuse to start while the
# pid in league.pid is another live process; a restart by exec gets a few seconds for its predecessor to exit
for i in 1 2 3 4 5 6 7 8; do
  [ -n "$YOMI_RESTART" ] && break   # a restart by exec: the predecessor is this process's parent, which stays alive meanwhile
  OLD=$(cat $F/league.pid 2>/dev/null | tr -d '\r')
  if [ -z "$OLD" ] || [ "$OLD" = "$ME" ] || ! tasklist //FI "PID eq $OLD" 2>/dev/null | grep -q " $OLD "; then break; fi
  sleep 2
  [ $i = 8 ] && { echo "$(date '+%F %T') league supervisor already running (pid $OLD), not starting another" >> $F/league.log; exit 0; }
done
echo $ME > $F/league.pid; unset YOMI_RESTART
trap 'rm -f $F/league.pid' EXIT
export YOMI_HUB_TF32=1   # hub GEMMs in TF32 (2026-12-10: panel within 0.2 point of fp32 on 2 seeds, iterations ~12% faster)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W)   # YOMI_ROOT: the pinned code copy finds data/ here
REG() { .venv/Scripts/python.exe python/registry.py "$@"; }   # named nets, pools and islands (python/registry.py)
BASE=$(REG base)

dir_of() { REG island $1 dir; }
seed_of() { REG island $1 seed; }
first_of() { REG island $1 first; }
anchor_of() { REG island $1 anchor; }

free_gb() { df -BG --output=avail /d | tail -1 | tr -dc 0-9; }
disk_guard() {
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tidy.ps1 >/dev/null 2>&1   # finished rounds: drop ema-0*/net-* copies, compress metrics.jsonl
  local g=$(free_gb)
  if [ "$g" -lt 20 ]; then
    say "disk: ${g} GB free, deleting per-eval checkpoints and hub caches"
    rm -f $F/league/r*/net-*.pt $F/league/r*/net-*.belief.bin $F/twopop2/r*/net-*.pt $F/twopop2/r*/net-*.belief.bin $F/island?/r*/net-*.pt $F/island?/r*/net-*.belief.bin $F/fresh/r*/net-*.pt $F/fresh/r*/net-*.belief.bin $F/zero/r*/net-*.pt $F/zero/r*/net-*.belief.bin $F/seedE/r*/net-*.pt $F/seedE/r*/net-*.belief.bin $F/fork?/r*/net-*.pt $F/fork?/r*/net-*.belief.bin $F/exp/*/net-*.pt $F/exp/*/ema-*.pt
    rm -rf $F/league/r*/_hub $F/twopop2/r*/_hub $F/island?/r*/_hub $F/fresh/r*/_hub $F/zero/r*/_hub $F/seedE/r*/_hub $F/fork?/r*/_hub $F/exp/*/_hub
    g=$(free_gb); say "disk: ${g} GB free after cleanup"
  fi
  if [ "$g" -lt 10 ]; then
    say "disk: only ${g} GB free, stopping (free space on D:, then: python python/trainctl.py start)"
    echo "disk full: ${g} GB free" > $F/STOP; exit 1
  fi
}
# Pinned training code: stages run from data/code/<hash>/python, a copy of the python/ files league stages import
# (python/pinned.py lists them; until 2026-12-09 all of python/*.py) that passed a smoke test (a
# one-round league at toy sizes from A's newest mains: exploiters, both mains with adapters, oracle critic, hand
# guesser, magnet refreshes, head to head). When one of those files changes, the next turn tests the new copy first; if it fails,
# the league keeps the old copy, logs it, and writes data/full/CODE-WARNING (shown by trainctl status).
CODE=data/code
pyd() { cat $CODE/current.txt 2>/dev/null || echo python; }
code_check() {
  local files; files=$(.venv/Scripts/python.exe python/pinned.py) && [ -n "$files" ] || { say "code: python/pinned.py failed, keeping $(pyd)"; return 0; }
  local tmp=$CODE/incoming; rm -rf $tmp; mkdir -p $tmp/python; (cd python && cp $files ../$tmp/python/)
  local h=$(cat $tmp/python/*.py | md5sum | cut -c1-10)
  if [ "$(pyd)" = "$CODE/$h/python" ] || [ -f $CODE/$h.bad ]; then rm -rf $tmp; return 0; fi
  rm -rf $CODE/$h; mv $tmp $CODE/$h
  local last=$(ls -d $F/twopop2/r*-reader-main | while read d; do [ -f $d/last.pt ] && echo $d; done | sort | tail -1)
  local S=$F/smoke/$h; rm -rf $S; mkdir -p $F/smoke; cp $F/twopop2.reader-args $S.reader-args 2>/dev/null
  say "code: python/ changed ($h), smoke test (log: data/code/$h.smoke.log)"
  LEAGUE_TRAINER=full_stream.py YOMI_EXE=auto .venv/Scripts/python.exe $CODE/$h/python/league_two_pop.py \
    --init ${last/reader/steady}/best.pt --init-reader $last/best.pt --anchor --hub --workers 24 --games 128 \
    --first-round 1 --rounds 1 --exploit-iters 2 --main-iters 3 --eval-every 1 --eval-games 16 --h2h-games 16 \
    --hard-frac 0.1 --oracle-from 2515 --belief-aux 0.5 --precision bf16 --pool $BASE --out $S > $CODE/$h.smoke.log 2>&1
  local rc=$?
  [ -f $F/STOP ] && { rm -rf $CODE/$h; return 0; }   # cut off by a stop: test again at the next start
  if [ $rc -eq 0 ] && [ -f $S/r01-reader-main/last.pt ]; then
    echo $CODE/$h/python > $CODE/current.txt; rm -f $F/CODE-WARNING; rm -rf $S $S.reader-args
    say "code: $h passed, stages now run it"
  else
    touch $CODE/$h.bad
    echo "training code $h (python/ as of $(date '+%F %T')) failed its smoke test, so the league still runs $(pyd); see data/code/$h.smoke.log and data/full/smoke/$h/*/train.log" > $F/CODE-WARNING
    say "code: $h FAILED its smoke test (exit $rc); still running $(pyd)"
  fi
}
lastpop() { [ "$1" = L ] && echo m3 || echo reader; }   # the last population trained in an island's round (L, the AlphaStar-style league, has m1 m2 m3)
# Round counter and plan read the SQLite mirror (python/yomidb.py, 2026-12-13): a stage once seen finished stays done whatever happens to its files.
# If the database fails, the old way (counting last.pt files, scoring from the files) is the fallback.
next_round() {
  local T=$(dir_of $1) n=$(first_of $1) P=$(lastpop $1) db
  if db=$(.venv/Scripts/python.exe python/yomidb.py next-round $T $n $P 2>/dev/null) && [ "$db" -ge 1 ] 2>/dev/null; then echo $db; return; fi
  say "yomidb next-round failed for $1; counting last.pt files" >&2
  while [ -f $T/r$(printf %02d $n)-$P-main/last.pt ]; do n=$((n + 1)); done; echo $n
}
PLAN() { .venv/Scripts/python.exe python/island_status.py plan --source db "$@" 2>/dev/null || .venv/Scripts/python.exe python/island_status.py plan --source files "$@" 2>/dev/null; }
run_hooks() {   # pending hooks of A's finished rounds (also after a restart); returns 1 if stopped during one
  for H in $F/hooks/after-r*.sh; do
    [ -f "$H" ] || continue
    local k=$(basename $H .sh); k=${k#after-r}
    [ -f $F/twopop2/r$k-reader-main/last.pt ] || continue
    say "running hook $H"; bash $H >> $LOG 2>&1; say "hook exit $?"
    [ -f $F/STOP ] && return 1
    mv $H $H.done
  done
}
ladder_A() {
  local n=$1 T=$F/twopop2 LADDER=""
  for spec in "sp6=$F/sp6/best.pt:1413" "league2-r4=$F/league2/r04-main/best.pt:1413" "polh-old=$F/polh-old/best.pt:1413" "twopop-r4s=$P/r04-steady-main/best.pt:1413"; do LADDER="$LADDER $spec"; done
  for r in 01 04 08 13 17 21 25 26 $(seq 30 4 $n); do
    local k=${r#0}; r=$(printf %02d $k)
    [ -f $T/r$r-steady-main/best.pt ] && LADDER="$LADDER tp2-r${k}s=$T/r$r-steady-main/best.pt:1413"
    [ $k != 1 ] && [ -f $T/r$r-reader-main/best.pt ] && LADDER="$LADDER tp2-r${k}r=$T/r$r-reader-main/best.pt"
  done
  say "ladder after round $n"
  YOMI_ORACLE= .venv/Scripts/python.exe -u $(pyd)/ladder.py --hard-games 2048 --h2h-games 512 $LADDER > $F/ladder-r$(printf %02d $n).log 2>&1
}
round() {   # island: train its next round, then the panel. Returns 1 on failure.
  local I=$1 T=$(dir_of $1) n=$(next_round $1)
  local N=$(printf %02d $n) L=$(printf %02d $((n - 1)))
  local INIT POOL=$(REG pool $I $n)   # BASE, the island's earlier rounds, the other islands' finished mains (migration)
  local LP=$(lastpop $I)
  if [ $I = L ]; then   # three mains from three random starts, one league (python/league_two_pop.py --mains), plus league exploiters
    local B=$F/randln; [ $n -eq 1 ] && INIT="--init $B/net.pt --mains m1=$B/net.pt m2=${B}2/net.pt m3=${B}3/net.pt" || INIT="--init $B/net.pt --mains m1=$T/r$L-m1-main/best.pt m2=$T/r$L-m2-main/best.pt m3=$T/r$L-m3-main/best.pt"
    INIT="$INIT --league-exploiters 2"
  elif [ $n -eq 1 ]; then INIT="--init $(seed_of $I)"
  else INIT="--init $T/r$L-steady-main/best.pt --init-reader $T/r$L-reader-main/best.pt"; fi
  say "island $I round $n starting"
  local PAT="--patience 20 --min-iters 300"; EXI=400; MAI=1000; LRA=""; case $I in E|F|G|H) PAT=""; EXI=400; MAI=500; LRA="--lr-sched 3e-4,3e-5,6000 --lr-file data/full/lr-schedule-$(echo $I | tr EFGH efgh).json";; esac   # E, F (new starts): fixed stages like D, own LR schedule from 3e-4
  [ $I = L ] && { PAT=""; EXI=400; MAI=500; LRA="--lr-sched 3e-4,3e-5,18000 --lr-file data/full/lr-schedule-l.json"; }   # three mains a round: the schedule runs over three times the iterations
  [ $I = D ] && { PAT=""; EXI=400; MAI=500; LRA="--lr-sched 3e-5,3e-5,1000 --lr-file data/full/lr-schedule-d3.json"; }   # D from round 18: warm LR restart, 1.5e-4 to 3e-5 over 3,000 main iterations (own counter file), Cale 2026-12-10   # island D: fixed lengths (1,000 main / 400 exploiter iterations), Cale 2026-12-09
  LEAGUE_TRAINER=full_stream.py YOMI_EXE=auto .venv/Scripts/python.exe $(pyd)/league_two_pop.py \
    $INIT $(anchor_of $I) --hub --workers 24 --games 2048 \
    --first-round $n --rounds 1 --exploit-iters $EXI --main-iters $MAI $PAT --hard-frac 0.1 --oracle-from 2515 --belief-aux 0.5 --precision bf16 \
    --pool $POOL $LRA --out $T >> $T.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || [ ! -f $T/r$N-$LP-main/last.pt ]; then
    [ -f $F/STOP ] && return 1
    say "island $I round $n failed (exit $rc); see $T.log. Retrying in 10 minutes."
    sleep 600; return 1
  fi
  say "island $I round $n done"
  local PN="$I-r${n}r=$T/r$N-reader-main/best.pt"
  [ $I = L ] && PN="$I-r${n}m1=$T/r$N-m1-main/best.pt $I-r${n}m2=$T/r$N-m2-main/best.pt $I-r${n}m3=$T/r$N-m3-main/best.pt"  # a round of one population (<island dir>.pops = reader) has no steady main
  [ -f $T/r$N-steady-main/best.pt ] && PN="$I-r${n}s=$T/r$N-steady-main/best.pt:1413 $PN"
  YOMI_ORACLE= .venv/Scripts/python.exe -u $(pyd)/panel.py --tag $I-r$N $PN >> $F/panel.log 2>&1
  [ $I = A ] && [ $(( (n - 30) % 4 )) -eq 0 ] && [ $n -ge 30 ] && ladder_A $n
  return 0
}

SELF_MTIME=$(stat -c %Y scripts/league.sh)
run_queue() {   # the oldest queued job; returns 1 if stopped during it
  mkdir -p $F/queue/done
  local J=$(ls $F/queue/*.sh 2>/dev/null | head -1)
  [ -n "$J" ] || return 0
  local b=$(basename $J .sh)
  say "queue: running $b"; bash $J >> $F/queue/$b.log 2>&1; local rc=$?; say "queue: $b exit $rc"
  [ -f $F/STOP ] && return 1
  mv $J $F/queue/done/
  bash scripts/job_done.sh $b $rc || true   # result file and the owner callback; never blocks the queue
  bash scripts/job_islands.sh $b || true    # optional "# islands-after: D|none|+D|-D" in the job file (switches islands on or off)
  bash scripts/job_hold.sh $b || true       # optional "# hold-after: <minutes>" in the job file
}
drain_queue() {   # rounds and experiments alternate (Cale, 2026-12-09): one queued job (the oldest) per gap between rounds; returns 1 if stopped
  [ -n "$(ls $F/queue/*.sh 2>/dev/null)" ] && {
    [ -f $F/STOP ] && return 1
    for f in scripts/*.sh.next; do [ -f "$f" ] && mv -f "$f" "${f%.next}" && say "updated ${f%.next}"; done   # between jobs, so no job runs the file
    disk_guard; code_check
    run_queue || return 1
  }
  return 0
}
say "league supervisor started"
if ! grep -q '"tag": "baseline"' $F/panel.jsonl 2>/dev/null; then
  say "panel baseline (rounds 21, 25, 26 of A)"
  YOMI_ORACLE= .venv/Scripts/python.exe -u python/panel.py --tag baseline \
    A-r21s=$F/twopop2/r21-steady-main/best.pt:1413 A-r21r=$F/twopop2/r21-reader-main/best.pt \
    A-r25s=$F/twopop2/r25-steady-main/best.pt:1413 A-r25r=$F/twopop2/r25-reader-main/best.pt \
    A-r26s=$F/twopop2/r26-steady-main/best.pt:1413 A-r26r=$F/twopop2/r26-reader-main/best.pt >> $F/panel.log 2>&1
fi
while [ ! -f $F/STOP ]; do
  ISL="A"; [ -f $F/hooks/after-r30.sh ] || ISL="A B C"
  [ -f $F/ISLANDS ] && ISL=$(cat $F/ISLANDS)   # data/full/ISLANDS: the islands that train, e.g. "D" (empty: none, the queue still runs)
  # Each slot trains the least settled island at that moment (python/island_status.py plan, re-scored after every round); a pass has as many slots as
  # there are unsettled islands, then one queue job runs (Cale 2026-12-12). Islands that finished their rounds (forks) are not candidates. NOPLAN file: plain rotation.
  CAND=""; for I in $ISL; do mr=$(REG island $I maxround); [ -n "$mr" ] && [ $(next_round $I) -gt $mr ] || CAND="$CAND $I"; done
  SLOTS="$ISL"; PICKED=""
  if [ -n "$CAND" ] && [ ! -f $F/NOPLAN ]; then
    if plan=$(PLAN --islands $CAND); then
      say "unsettled islands (least settled first): ${plan:-none}"; SLOTS=$(for w in $plan; do echo -n "x "; done)
    fi
  fi
  [ -z "$CAND" ] && SLOTS=""
  if [ "$(stat -c %Y scripts/league.sh)" != "$SELF_MTIME" ]; then
    say "supervisor code changed, restarting it"; YOMI_RESTART=1 exec bash scripts/league.sh
  fi
  for f in scripts/*.sh.next; do   # staged script updates (e.g. arm.sh.next), applied while no queue job runs them
    [ -f "$f" ] && mv -f "$f" "${f%.next}" && say "updated ${f%.next}"
  done
  for _slot in $SLOTS; do
    [ -f $F/STOP ] && break
    if [ ! -f $F/NOPLAN ] && [ -n "$CAND" ]; then   # re-score and take the least settled
      I=$(PLAN --islands $CAND | cut -d' ' -f1); [ -n "$I" ] || break
    else I=$_slot; fi
    PICKED="$PICKED $I"
    if [ "$(stat -c %Y scripts/league.sh)" != "$SELF_MTIME" ]; then
      say "supervisor code changed, restarting it"; YOMI_RESTART=1 exec bash scripts/league.sh
    fi
    disk_guard
    code_check
    [ -f $F/STOP ] && break
    # (the queue runs once per pass, after every island has had its round: Cale 2026-12-11, one round of each island, then one experiment)
    mr=$(REG island $I maxround); [ -n "$mr" ] && [ $(next_round $I) -gt $mr ] && { say "island $I has finished its $mr rounds, skipping"; continue; }   # forks G, H: eight rounds
    [ -f $F/ISLANDS ] && ! grep -qw "$I" $F/ISLANDS && { say "island $I switched off (data/full/ISLANDS), skipping its round"; continue; }   # a job or scripts/islands.sh changed the list
    run_hooks || break
    rm -f $F/league/r*/net-*.pt $F/league/r*/net-*.belief.bin $F/twopop2/r*/net-*.pt $F/twopop2/r*/net-*.belief.bin $F/island?/r*/net-*.pt $F/island?/r*/net-*.belief.bin $F/fresh/r*/net-*.pt $F/fresh/r*/net-*.belief.bin $F/zero/r*/net-*.pt $F/zero/r*/net-*.belief.bin $F/seedE/r*/net-*.pt $F/seedE/r*/net-*.belief.bin $F/fork?/r*/net-*.pt $F/fork?/r*/net-*.belief.bin
    round $I
  done
  if [ -z "$SLOTS" ]; then [ -f $F/STOP ] || { drain_queue || break; sleep 60; }   # no island trains: wait for queued jobs
  else [ -f $F/STOP ] || run_queue || break; fi
done
say "league supervisor stopped ($(cat $F/STOP 2>/dev/null || echo STOP))"
