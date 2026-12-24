#!/bin/bash
# Bigger training steps for a strong net (2026-12-24, investigation bigger-steps): D r56 continued one round (500 iterations) with D's own round-57 settings and pool, plus D's
# strong exploiter of round 51, at another learning rate or pull. Scored on the panel (sealed) here and against exploiters by python/step_read.py.
#   bash scripts/step_size.sh <name> <learning rate> <pull (alpha)> <seed> [iterations]
# Environment (smoke test): EVERY, EVALS (eval interval and games), NOPANEL=1. Output: data/full/exp/<name>
{
cd "$(dirname "$0")/.."
N=${1:?name}; LR=${2:?learning rate}; AL=${3:?alpha}; SEED=${4:?seed}; ITERS=${5:-500}
F=data/full; X=$F/exp; PY=.venv/Scripts/python.exe
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
INIT=$F/fresh/r56-reader-main/best.pt
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W) YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 YOMI_EXE=auto YOMI_HUB_TF32=1
if [ ! -f $X/$N/last.pt ]; then
  [ -f $F/STOP ] && exit 0
  POOL=$($PY python/registry.py pool D 57 | tail -n 1)
  $PY $PYD/full_stream.py --hub --workers 16 --hidden 1024 --layers 3 --init $INIT --pool $INIT $POOL $F/fresh/r51-reader-exploiter/last.pt \
    --iters $ITERS --games 2048 --lr $LR --alpha $AL --magnet $INIT --magnet-every 20 --gae-lambda 0.95 --ema 0.99 --hard-frac 0 --league-frac 0.65 --league-uniform 0 \
    --group-mix hard=0.11,elite=0.44,snap=0.15,recent=0.15,self=0.15 --group-picks elite=4,snap=2,recent=3 --elite-list $F/elite/D.json --group-exploiters --group-own $F/fresh \
    --eval-scale --eval-every ${EVERY:-10} --eval-games ${EVALS:-512} --field-games 128 --precision bf16 --cap-loss --oracle-from 2515 --belief-aux 0.5 $(cat $F/fresh.reader-args) \
    --seed $SEED --out $X/$N > $X/$N.log 2>&1 || { tail -n 20 $X/$N.log; echo "run $N failed"; exit 1; }
  rm -rf "data/full/exp/${N:?}/_hub"
  rm -f "data/full/exp/${N:?}"/net-*.pt "data/full/exp/${N:?}"/net-*.belief.bin "data/full/exp/${N:?}"/ema-0*.pt "data/full/exp/${N:?}"/ema-0*.belief.bin
fi
[ -n "$NOPANEL" ] && exit 0
PYTHONPATH=python $PY -m yomi db panel-has "exp-$N" || YOMI_ORACLE= $PY -u $PYD/panel.py --tag exp-$N $N=$X/$N/last.pt
exit $?
}
