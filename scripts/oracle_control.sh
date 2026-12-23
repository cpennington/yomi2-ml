#!/bin/bash
# Oracle-input control (Cale, 2026-12-19): how much of the plateau is missing information? One run continues a net against a FIXED target main,
# with the hidden-hand columns either hidden as in every real run ("hidden": --oracle-from 2515, belief aux 0.5) or visible to the policy ("seen": no --oracle-from,
# the net takes all the encoder's columns). Same start, seed, target and recipe (the exploiter recipe, no magnet). The gap in vs_target between the two curves is an
# upper bound on what better inference of the opponent's hand could add. A "seen" net cannot be deployed.
#   "options" (2026-12-23): as hidden, with the option inputs on (YOMI_OPTION_INPUTS, needs an engine that has them in YOMI_EXE).
#   bash scripts/oracle_control.sh <name> <hidden|seen|options> <iterations> <seed> [target net] [start net]   (default target: D's latest main; default start: E's latest main)
{
cd "$(dirname "$0")/.."
N=${1:?name}; MODE=${2:?hidden|seen|options}; ITERS=${3:?iterations}; SEED=${4:?seed}
F=data/full; X=$F/exp
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
T=${5:-$(ls -d $F/fresh/r*-reader-main | sort | while read d; do [ -f $d/last.pt ] && echo $d/best.pt; done | tail -n 1)}
S=${6:-$(ls -d $F/seedE/r*-reader-main | sort | while read d; do [ -f $d/last.pt ] && echo $d/best.pt; done | tail -n 1)}
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W) YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 YOMI_EXE=${YOMI_EXE:-auto}
if [ "$MODE" = hidden ]; then OR="--oracle-from 2515 --belief-aux 0.5"
elif [ "$MODE" = options ]; then export YOMI_OPTION_INPUTS=1; OR="--oracle-from 2523 --belief-aux 0.5"
else OR=""; fi
if [ ! -f $X/$N/last.pt ]; then
  [ -f $F/STOP ] && exit 0
  echo "$(date '+%F %T') oracle control $N ($MODE): $ITERS iterations, seed $SEED, target $T, start $S"
  .venv/Scripts/python.exe $PYD/full_stream.py --hub --workers 16 --hidden 1024 --layers 3 --init $S --seed $SEED \
    --pool $T $(.venv/Scripts/python.exe python/registry.py recipe exploiter) --field target=$T --iters $ITERS --games 2048 \
    --eval-every 10 --eval-games 256 --field-games 512 --precision bf16 --cap-loss $OR --out $X/$N > $X/$N.log 2>&1 || { echo "run $N failed"; exit 1; }
  rm -rf $X/$N/_hub; rm -f $X/$N/net-*.pt $X/$N/net-*.belief.bin
fi
exit 0
}
