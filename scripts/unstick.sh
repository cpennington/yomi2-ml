#!/bin/bash
# One arm of the unstick test (2026-12-24, python/unstick.py): island U's stuck round-1 main continued at another learning rate or pull, then its panel row (sealed score).
#   bash scripts/unstick.sh <name> <learning rate> <pull (alpha)> <seed> [iterations] [more options of unstick.py train]
# NOPANEL=1 skips the panel. Output: data/full/exp/<name>, judged by its ema.pt
{
cd "$(dirname "$0")/.."
N=${1:?name}; LR=${2:?learning rate}; AL=${3:?alpha}; SEED=${4:?seed}; ITERS=${5:-500}; shift 5 2>/dev/null || shift $#
PY=.venv/Scripts/python.exe
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W) YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 YOMI_EXE=auto YOMI_HUB_TF32=1
if [ ! -f "data/full/exp/$N/last.pt" ]; then
  [ -f data/full/STOP ] && exit 0
  $PY python/unstick.py train $N --lr $LR --alpha $AL --seed $SEED --iters $ITERS "$@" || { tail -n 20 data/full/exp/$N/train.log; echo "run $N failed"; exit 1; }
  rm -f "data/full/exp/${N:?}"/net-*.pt "data/full/exp/${N:?}"/net-*.belief.bin "data/full/exp/${N:?}"/ema-0*.pt "data/full/exp/${N:?}"/ema-0*.belief.bin
fi
[ -n "$NOPANEL" ] && exit 0
PYTHONPATH=python $PY -m yomi db panel-has "exp-$N" || YOMI_ORACLE= $PY -u $PYD/panel.py --tag exp-$N $N=data/full/exp/$N/ema.pt
exit $?
}
