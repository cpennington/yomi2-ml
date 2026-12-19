#!/bin/bash
# Character-specialist test with and without character adapters (Cale, 2026-12-07).
#   bash scripts/spec_test.sh <Character>
# Fine-tunes two copies of A's round-30 reader (no adapters yet) on games where the net always plays <Character>:
#   spec-<c>     plain: the whole shared net learns
#   specad-<c>   same, plus --char-adapters (low-rank corrections keyed by character and gem, zero at the start)
# Same recipe, budget and seed for both (800 iterations x 4096 games, Hard AI 34% so the gain is visible, like the Gwen test).
# Then it measures, for the starting net and both specialists: (1) the character's win rate vs Hard AI (the gain),
# (2) win rate vs Hard AI over all characters and the per-character table (what the specialization cost the others),
# and head to head. If the adapters work: the same gain on <Character> and less loss elsewhere.
# Output: data/full/exp/spec-<c>*, ladder-spec-<c>.log (forced character), ladder-spec-<c>-all.log, chars-spec-<c>*.json
{
cd "$(dirname "$0")/.."
C=${1:?character}; c=$(echo $C | tr A-Z a-z)
F=data/full; T=$F/twopop2; P=$F/twopop; X=$F/exp
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W)
R=$T/r30-reader-main/best.pt; S=$T/r30-steady-main/best.pt
REG() { .venv/Scripts/python.exe python/registry.py "$@"; }   # named nets, pools and the standard recipe (python/registry.py)
POOL=$(REG spec-pool 30)   # BASE and A's rounds 1-30
arm() {   # name, then extra args
  local n=$1; shift
  [ -f $X/$n/last.pt ] && return 0
  [ -f $F/STOP ] && exit 0
  echo "$(date '+%F %T') spec test $C: training $n"
  YOMI_FORCE_CHAR=$C YOMI_EXE=auto .venv/Scripts/python.exe $PYD/full_stream.py $(REG recipe league) --init $R --magnet $S \
    --hard-frac 0.34 --pool $R $S $POOL --iters 800 --games 4096 --seed 1 \
    "$@" --out $X/$n > $X/$n.log 2>&1 || { echo "arm $n failed"; exit 1; }
  rm -rf $X/$n/_hub
}
arm spec-$c
arm specad-$c --char-adapters
NETS="r30r=$R spec=$X/spec-$c/last.pt specad=$X/specad-$c/last.pt"
echo "$(date '+%F %T') spec test $C: measuring"
YOMI_FORCE_CHAR=$C YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-spec-$c.json --hard-games 4096 --h2h-games 256 \
  $NETS > $X/ladder-spec-$c.log 2>&1
YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-spec-$c-all.json --hard-games 4096 --h2h-games 512 \
  $NETS > $X/ladder-spec-$c-all.log 2>&1
for n in spec specad; do
  YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/char_breakdown.py --net $X/$n-$c/last.pt --games 8192 --out $X/chars-$n-$c.json > $X/chars-$n-$c.log 2>&1
done
[ -f $X/chars-r30r-hub.json ] || YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/char_breakdown.py --net $R --games 8192 --out $X/chars-r30r-hub.json > $X/chars-r30r-hub.log 2>&1
echo "$(date '+%F %T') spec test $C done"
exit 0
}
