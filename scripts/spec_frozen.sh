#!/bin/bash
# Frozen-base variant of the character-specialist test (Cale, 2026-12-07; run after scripts/spec_test.sh <Character>).
#   bash scripts/spec_frozen.sh <Character>
# The adapter specialist in spec_test.sh trained all adapter slots, including the opponent-character and gem slots that
# other characters' games also use, and it lost more elsewhere than plain fine-tuning. Here only the slots keyed by *my own
# character* learn and everything else in the policy is frozen (--adapters-only --adapter-keys mine), so play can change
# only in games where the net is that character: the best case for the idea (no interference by construction; the
# question is how much it gains on the target).
# Needs the spec-<c> and specad-<c> arms from spec_test.sh (to compare). Output: exp/specfz-<c>*, ladder-specfz-<c>*.log, chars-specfz-<c>.json
{
cd "$(dirname "$0")/.."
C=${1:?character}; c=$(echo $C | tr A-Z a-z)
F=data/full; T=$F/twopop2; P=$F/twopop; X=$F/exp
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W)
R=$T/r30-reader-main/best.pt; S=$T/r30-steady-main/best.pt
REG() { .venv/Scripts/python.exe python/registry.py "$@"; }   # named nets, pools and the standard recipe (python/registry.py)
POOL=$(REG spec-pool 30)   # BASE and A's rounds 1-30
n=specfz-$c
if [ ! -f $X/$n/last.pt ]; then
  [ -f $F/STOP ] && exit 0
  echo "$(date '+%F %T') frozen spec test $C: training $n"
  YOMI_FORCE_CHAR=$C YOMI_EXE=auto .venv/Scripts/python.exe $PYD/full_stream.py $(REG recipe league) --init $R --magnet $S \
    --hard-frac 0.34 --pool $R $S $POOL --iters 800 --games 4096 --seed 1 \
    --char-adapters --adapters-only --adapter-keys mine --out $X/$n > $X/$n.log 2>&1 || { echo "arm $n failed"; exit 1; }
  rm -rf $X/$n/_hub; rm -f $X/$n/net-*.pt $X/$n/net-*.belief.bin
fi
NETS="r30r=$R spec=$X/spec-$c/last.pt specad=$X/specad-$c/last.pt specfz=$X/$n/last.pt"
echo "$(date '+%F %T') frozen spec test $C: measuring"
YOMI_FORCE_CHAR=$C YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-specfz-$c.json --hard-games 4096 --h2h-games 256 \
  $NETS > $X/ladder-specfz-$c.log 2>&1
YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-specfz-$c-all.json --hard-games 4096 --h2h-games 512 \
  $NETS > $X/ladder-specfz-$c-all.log 2>&1
YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/char_breakdown.py --net $X/$n/last.pt --games 8192 --out $X/chars-specfz-$c.json > $X/chars-specfz-$c.log 2>&1
echo "$(date '+%F %T') frozen spec test $C done"
exit 0
}
