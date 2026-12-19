#!/bin/bash
# Per-character adapter on a frozen D (Cale, 2026-12-18): is a hot-swappable per-character strength gain possible?
#   bash scripts/spec_d.sh <Character> [main net]        (default: D's latest finished main, found by registry)
#   SPEC_MODE=full bash scripts/spec_d.sh ...           the whole net learns (a full copy per character; names specdfull-*), default adapter slot only
#   SPEC_OPP=<Character>                                 a matchup specialist: the opponent is always that character (YOMI_FORCE_OPP_CHAR)
# Starting from D's latest main (which already has character and gem adapters, rank 16 / 8), everything is frozen except the adapter slots keyed by
# *my own character* (--adapters-only --adapter-keys mine), and the net always plays <Character> (YOMI_FORCE_CHAR). Because only that character's slot learns,
# play can change only in games where the net is that character, so the slot can be copied into any D checkpoint ("hot swap") and the other 21 characters
# are unchanged by construction. Trained against D's own league pool and Hard AI (34%), KL-anchored to D itself.
# Measured against D with the same character forced (vs Hard AI and head to head), and over all characters (sanity: should be equal to D).
# Output: data/full/exp/specd-<c>*, ladder-specd-<c>.log (forced character), ladder-specd-<c>-all.log. Iterations and games: SPEC_ITERS / SPEC_GAMES (default 600 x 4096).
{
cd "$(dirname "$0")/.."
C=${1:?character}; c=$(echo $C | tr A-Z a-z)
F=data/full; X=$F/exp
PYD=$(cat data/code/current.txt 2>/dev/null || echo python)
export YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 YOMI_ROOT=$(pwd -W)
REG() { .venv/Scripts/python.exe python/registry.py "$@"; }   # named nets, pools and the standard recipe (python/registry.py)
R=${2:-$(ls -d $F/fresh/r*-reader-main | sort | while read d; do [ -f $d/last.pt ] && echo $d/best.pt; done | tail -n 1)}
RND=$(echo $R | sed 's#.*/r\([0-9]*\)-reader-main.*#\1#' | sed 's/^0*//')
POOL=$(REG pool D $((RND + 1)))
O=${SPEC_OPP:-}; o=$(echo $O | tr A-Z a-z)
[ -n "$O" ] && export YOMI_FORCE_OPP_CHAR=$O && c=$c-vs-$o
if [ "${SPEC_MODE:-adapter}" = full ]; then pre=specdfull; ONLY=""; else pre=specd; ONLY="--adapters-only --adapter-keys mine"; fi
n=$pre-$c
ITERS=${SPEC_ITERS:-600}; GAMES=${SPEC_GAMES:-4096}
if [ ! -f $X/$n/last.pt ]; then
  [ -f $F/STOP ] && exit 0
  echo "$(date '+%F %T') frozen-D adapter $C: training $n from $R (round $RND)"
  YOMI_FORCE_CHAR=$C YOMI_EXE=auto .venv/Scripts/python.exe $PYD/full_stream.py $(REG recipe league) --init $R --magnet $R \
    --hard-frac 0.34 --pool $R $POOL --iters $ITERS --games $GAMES --seed 1 --no-critic --oracle-from 2515 \
    --char-adapters --adapter-rank 16,8 $ONLY --out $X/$n > $X/$n.log 2>&1 || { echo "arm $n failed"; exit 1; }
  rm -rf $X/$n/_hub; rm -f $X/$n/net-*.pt $X/$n/net-*.belief.bin
fi
export YOMI_HUB_TF32=1 YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50
NETS="d$RND=$R $pre=$X/$n/last.pt"
echo "$(date '+%F %T') frozen-D adapter $C: measuring"
YOMI_FORCE_CHAR=$C YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-$pre-$c.json --hard-games 4096 --h2h-games 512 \
  $NETS > $X/ladder-$pre-$c.log 2>&1
YOMI_ORACLE= .venv/Scripts/python.exe -u $PYD/ladder.py --out $X/ladder-$pre-$c-all.json --hard-games 4096 --h2h-games 512 \
  $NETS > $X/ladder-$pre-$c-all.log 2>&1
echo "$(date '+%F %T') frozen-D adapter $C done"
exit 0
}
