#!/bin/bash
# One fixed-budget A/B arm for the test queue (data/full/queue/*.sh): train a copy of a league net with the standard
# recipe plus your changes, then score it on the held-out panel. Skips training if the arm already finished.
#
#   bash scripts/arm.sh <name> <iters> [extra full_stream options...]
# Environment (all optional):
#   INIT    net to start from      (default: island A's newest finished reader main)
#   MAGNET  KL magnet              (default: island A's newest finished steady main)
#   SEED    seed                   (default 1; use two or more seeds per option to see the noise)
#   GAMES   games per iteration    (default 4096)
#   HARD    Hard AI fraction       (default 0.1, as the league)
#   MAGNETARGS  replaces '--magnet $MAGNET' (e.g. '--magnet-every 100': the magnet follows the net, refreshed every 100 iterations)
#   PANEL_CKPTS  also score these iteration checkpoints on the panel, e.g. '500 1000 1500' (tags exp-<name>-<iter>)
#   KEEP_CKPTS=1  keep the per-eval checkpoints (net-*.pt, deleted after scoring by default)
#   EXPLOIT=1  also train a 150-iteration exploiter against last.pt and ema.pt; best win rates go to data/full/exp/exploit.log
#   EARLYSTOP=<base arm>  (not for arms that change step size or schedules: clip, LR, magnet timing) stop this arm if its field_mean at iteration EARLYAT (default 1000) and at the eval before it is EARLYMARGIN (default 0.03) or more below the
#     base arm's at the same iteration (python/early_check.py); logged to data/full/exp/early.log, the arm is not scored
#   NOORACLE=1  train without the oracle critic and hand guesser (the hidden-information inputs are not encoded at all)
# Output: data/full/exp/<name>/ (last.pt), data/full/exp/<name>.log, a panel line tagged exp-<name>.
# Example queue job, data/full/queue/010-hard34.sh:
#   bash scripts/arm.sh hard10-s1 300; SEED=2 bash scripts/arm.sh hard10-s2 300
#   HARD=0.34 bash scripts/arm.sh hard34-s1 300; HARD=0.34 SEED=2 bash scripts/arm.sh hard34-s2 300
# The whole body is one { } block, so bash reads it all before running anything: editing this file while an arm runs is safe.
{
cd "$(dirname "$0")/.."
F=data/full; T=$F/twopop2; P=$F/twopop; X=$F/exp
n=${1:?name}; iters=${2:?iterations}; shift 2
export YOMI_HUB_TF32=1   # hub GEMMs in TF32 (2026-12-10: panel within 0.2 point of fp32 on 2 seeds, iterations ~12% faster)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W)
PYD=${PYD:-$(cat data/code/current.txt 2>/dev/null || echo python)}   # the league's pinned training code (the supervisor (python/yomi/supervisor.py)) (PYD=python: the working tree)
PANELHAS() { PYTHONPATH=python .venv/Scripts/python.exe -m yomi db panel-has "$1"; }   # the held-out panel table of the run database (2026-12-13; it used to grep panel.jsonl)
REG() { .venv/Scripts/python.exe python/registry.py "$@"; }   # named nets, pools and the standard recipe (python/registry.py)
RECIPE=league   # the standard recipe has the oracle critic and hand guesser; NOORACLE turns both off
[ -n "$NOORACLE" ] && { export YOMI_ORACLE=; RECIPE=league-nooracle; }
last=$(ls -d $T/r*-reader-main 2>/dev/null | while read d; do [ -f $d/last.pt ] && echo $d; done | sort | tail -1)
lastS=${last/reader/steady}
INIT=${INIT:-$last/best.pt}; MAGNET=${MAGNET:-$lastS/best.pt}
POOL=${POOL:-$(REG arm-pool)}   # POOL overrides (2026-12-15: the character-opponent A/B uses an island's pool); BASE, A's finished mains and exploiters, B's and C's mains
if [ -f $X/$n.early-stopped ]; then echo "arm $n was early-stopped: $(cat $X/$n.early-stopped)"; exit 0
elif [ ! -f $X/$n/last.pt ]; then
  [ -f $F/STOP ] && exit 0
  echo "$(date '+%F %T') arm $n: $iters iterations from $INIT $*"
  YOMI_EXE=auto .venv/Scripts/python.exe $PYD/full_stream.py $(REG recipe $RECIPE) --init $INIT ${MAGNETARGS:---magnet $MAGNET} \
    --hard-frac ${HARD:-0.1} --pool $INIT $MAGNET $POOL --iters $iters --games ${GAMES:-4096} \
    --seed ${SEED:-1} "$@" --out $X/$n > $X/$n.log 2>&1 &
  tp=$!; verdict=
  while kill -0 $tp 2>/dev/null; do   # EARLYSTOP: compare field_mean at iteration EARLYAT with the base arm's; stop if 3+ points lower
    sleep 20
    [ -n "$EARLYSTOP" ] && [ -z "$verdict" ] && verdict=$(.venv/Scripts/python.exe python/early_check.py $X/$n $X/$EARLYSTOP ${EARLYAT:-1000} ${EARLYMARGIN:-0.03})
    case $verdict in stop*) taskkill //F //T //PID $(cat /proc/$tp/winpid) > /dev/null 2>&1; break;; esac
  done
  wait $tp; rc=$?
  case $verdict in stop*) echo "$(date '+%F %T') $n early-stopped: $verdict (vs $EARLYSTOP)" | tee -a $X/early.log > $X/$n.early-stopped
      rm -rf $X/$n/_hub $X/$n/net-*.pt $X/$n/net-*.belief.bin $X/$n/ema-*.pt; echo "arm $n early-stopped: $verdict"; exit 0;; esac
  [ $rc = 0 ] || { echo "arm $n failed"; exit 1; }
  rm -rf $X/$n/_hub
fi
PANELHAS "exp-$n" || \
  YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/panel.py --tag exp-$n $n=$X/$n/last.pt >> $F/panel.log 2>&1
PANELHAS "exp-$n-best" || [ ! -f $X/$n/best.pt ] || \
  YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/panel.py --tag exp-$n-best $n-best=$X/$n/best.pt >> $F/panel.log 2>&1
PANELHAS "exp-$n-ema" || [ ! -f $X/$n/ema.pt ] || \
  YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/panel.py --tag exp-$n-ema $n-ema=$X/$n/ema.pt >> $F/panel.log 2>&1
for k in $PANEL_CKPTS; do ck=$X/$n/net-$(printf %05d $k).pt; ek=$X/$n/ema-$(printf %05d $k).pt
  PANELHAS "exp-$n-$k" || [ ! -f $ck ] || \
    YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/panel.py --tag exp-$n-$k $n-$k=$ck >> $F/panel.log 2>&1
  PANELHAS "exp-$n-ema-$k" || [ ! -f $ek ] || \
    YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/panel.py --tag exp-$n-ema-$k $n-ema-$k=$ek >> $F/panel.log 2>&1
done
# EXPLOIT=1: exploitability proxy. A fresh exploiter (150 iterations, seed 7) trains against last.pt and against ema.pt;
# its best win rate is logged to $X/exploit.log ("<net> <best win rate>").
if [ -n "$EXPLOIT" ]; then
  for t in last ema; do tgt=$X/$n/$t.pt; eo=$X/$n-x$t
    [ -f $tgt ] || continue; grep -q "^$n-$t " $X/exploit.log 2>/dev/null && continue
    YOMI_EXE=auto .venv/Scripts/python.exe $PYD/full_stream.py --hub --workers 24 --init $tgt --hidden 1024 --layers 3 --oracle-from 2515 \
      --pool $tgt $(REG recipe exploiter) \
      --field target=$tgt --iters 150 --games 2048 --eval-every 25 --eval-games 256 --field-games 512 --seed 7 \
      --out $eo > $eo.log 2>&1 && \
      echo "$n-$t $(PYTHONPATH=python .venv/Scripts/python.exe -c "import sys; from yomi.db import stage_points; print(max(r['vs_target'] for r in stage_points(sys.argv[1]) if 'vs_target' in r))" $eo)" >> $X/exploit.log
    rm -rf $eo/_hub $eo/net-*.pt $eo/net-*.belief.bin
  done
fi
[ -n "$KEEP_CKPTS" ] || rm -f $X/$n/net-*.pt $X/$n/net-*.belief.bin $X/$n/ema-*.pt $X/$n/ema-*.belief.bin   # the per-eval checkpoints are 1+ GB an arm; scored above, so not kept
echo "$(date '+%F %T') arm $n done:$(grep "^$n " $F/panel.log | tail -1)"
exit 0
}
