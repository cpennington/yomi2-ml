#!/bin/bash
# Smoke test of python/loop_league.py (the alternating loop, turn by turn): tiny turns against D r56 with D's real pool until two mains are done. Needs the GPU: from a queue job.
# CHARS="BalBasBeta Troq": with single-character exploiters.
# GEMS8=1: all eight gems, from nets without their inputs (as U round 11 and T round 17 start).
{
cd "$(dirname "$0")/.."
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W) YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50 YOMI_EXE=auto YOMI_HUB_TF32=1 LEAGUE_TRAINER=full_stream.py
OF=2515; [ -n "$GEMS8" ] && { export YOMI_GEM_INPUTS=1 YOMI_GEMS8=1; OF=2521; }
O=data/full/smoke/turns; PY=.venv/Scripts/python.exe
rm -rf data/full/smoke/turns
mkdir -p data/full/smoke
cp data/full/fresh.reader-args $O.reader-args
POOL=$($PY python/registry.py pool D 57 | tail -n 1)
INIT=data/full/fresh/r56-reader-main/best.pt; r=1
for t in 1 2 3 4 5 6 7 8 9 10; do
  $PY -u python/loop_league.py --init $INIT --round $r --pool $POOL --elite-list data/full/elite/D.json --group-own data/full/fresh --turn-iters 6 --turn-games 256 --start-games 64 \
    --games 256 --eval-every 2 --eval-games 32 ${CHARS:+--char-exploiters $CHARS} --out $O --trainer --hub --workers 16 --precision bf16 --cap-loss --oracle-from $OF --belief-aux 0.5 || { tail -n 30 $O/r0$r-*/train.log; echo "LOOP SMOKE FAILED"; exit 1; }
  if [ -f $O/r0$r-reader-main/last.pt ]; then INIT=$O/r0$r-reader-main/best.pt; r=$((r + 1)); fi
  [ $r = 3 ] && { echo "loop smoke passed: two mains in $t turns"; exit 0; }
done
echo "LOOP SMOKE FAILED: no second main in 10 turns"; exit 1
}
