#!/bin/bash
# The fast equivalence checks in one command: the merge gate for this repo (docs/checks.md).
#
#   bash scripts/check.sh            # ~2-3 min: engine and encoder vs their references, the update, the hub's network
#   bash scripts/check.sh --smoke    # also the league smoke test (league_two_pop at toy sizes, ~10 min, uses the GPU)
#   bash scripts/check.sh --quick    # skip the builds' engine digests with undo and the AI games (about a minute less)
#
# Checks the code of the tree it lives in (a worktree works: its src/ and python/), with data from YOMI_ROOT (default:
# this tree if it has data/, else the main tree of this worktree) and that tree's .venv. Exit 0 only if every check passed.
# 0. patches/ rebuilds src/YomiRules and the FastAI port exactly from decompiled/ (python/ypatch.py check)
# 1. builds Yomi.Headless twice from src/: against the source rules engine (-p:RulesSrc=true) and against the game's
#    own rules DLL (the reference; Directory.Build.props says where the game is)
# 2. enginebench digests: per-game state hashes, source engine vs DLL, on random games, games vs the built-in AI
#    (the engine's AI and our port), and random games with undo
# 3. aicheck in both builds: our ported Hard AI vs the engine's own, decision by decision (0 differences)
# 4. encbench: FullEncoder vs FullEncoderRef, every feature bit for bit
# 5. replaycheck --continue on the reference replay: the same transitions reproduced by both builds, and no fewer
#    than REPLAY_MIN (102 of 108 when it was first made to work; see docs/replay-check.md)
# 6. python/ppo_update_check.py: the PPO update bit for bit against the reference loop (GPU, ~30 s)
# 7. python/nets_check.py: the hub's C# network vs nets.Net on a league net (GPU, ~25 s)
# With --smoke: 8. the league's smoke test on this tree's pinned files (python/pinned.py), as the supervisor (python/yomi/supervisor.py) runs it.
# Hubs started here do not listen for remote workers (YOMI_HUB_LISTEN=off). Nothing is written under data/ except
# the smoke test's output (data/full/smoke-check/<time>, deleted when it passes).
SMOKE=; QUICK=
for x in "$@"; do case $x in --smoke) SMOKE=1;; --quick) QUICK=1;; *) echo "unknown option $x"; exit 2;; esac; done
CODE=$(cd "$(dirname "$0")/.." && pwd)
if [ -n "$YOMI_ROOT" ]; then DATA=$(cd "$YOMI_ROOT" && pwd); elif [ -d $CODE/data ]; then DATA=$CODE; else DATA=$(git -C "$CODE" worktree list --porcelain | sed -n '1s/^worktree //p'); fi   # a worktree: the main tree's data
PY=$DATA/.venv/Scripts/python.exe
T=$(mktemp -d); TM=$(cygpath -m $T 2>/dev/null || echo $T)
export YOMI_ROOT=$(cd $DATA && pwd -W 2>/dev/null || pwd) YOMI_HUB_LISTEN=off
REPLAY_MIN=102
NET=data/full/twopop2/r30-reader-main/best.pt
cd $DATA
REPLAY=$(ls data/replays/2026-12-03\ -\ 02_02\ SingleMatchVsCpu\ *.replay 2>/dev/null | head -1)   # the reference replay (git-ignored data)
fails=0; t0=$SECONDS
step() { echo "== $*"; }
ok() { echo "   ok: $*"; }
bad() { echo "   FAILED: $*"; fails=$((fails + 1)); }

step "patches: patches/ rebuilds the engine and AI-port sources exactly"
if (cd $CODE && $PY python/ypatch.py check > $T/ypatch.log 2>&1); then ok "$(tail -1 $T/ypatch.log)"
else bad "$(tail -1 $T/ypatch.log)"; fi

step "build: source engine and the game's DLL ($CODE/src)"
for b in src dll; do
  flag=; [ $b = src ] && flag=-p:RulesSrc=true
  if dotnet build "$CODE/src/Yomi.Headless" -c Release $flag -o $T/bin-$b > $T/build-$b.log 2>&1; then ok "$b build"
  else bad "$b build (log: $TM/build-$b.log)"; tail -5 $T/build-$b.log; fi
done
[ $fails = 0 ] || { echo "builds failed; stopping"; exit 1; }
cmp -s $T/bin-src/YomiRulesAssembly.dll $T/bin-dll/YomiRulesAssembly.dll && bad "the two builds have the same rules assembly"

# The rest needs only the builds: four parts at the same time, each with its own output, printed in order when all have ended (2026-12-26).
part() { local part=$1; shift; ( fails=0; "$@"; echo $fails > $T/part-$part.fails ) > $T/part-$part.out 2>&1 & }

digests() {
step "enginebench digests: source engine vs DLL"
sets=("rand:--games 1000" "ai:--games 150 --ai --seed 5001" "fastai:--games 150 --ai --fastai --seed 7001")
[ -n "$QUICK" ] || sets+=("undo:--games 300 --undo --seed 9001")
for s in "${sets[@]}"; do
  n=${s%%:*}; args=${s#*:}
  for b in src dll; do $T/bin-$b/Yomi.Headless.exe enginebench $args --digestout $TM/$b-$n.txt > $T/eb-$b-$n.log 2>&1 || bad "enginebench $n ($b) exited $?"; done
  if cmp -s $T/src-$n.txt $T/dll-$n.txt && [ -s $T/src-$n.txt ]; then ok "$n: $(wc -l < $T/src-$n.txt) games, same states"
  else bad "$n: digests differ ($(diff $T/src-$n.txt $T/dll-$n.txt | grep -c '^<') games; files $TM/src-$n.txt $TM/dll-$n.txt)"; fi
done

}

ai_encoder_replay() {
step "aicheck: ported Hard AI vs the engine's own"
games=200; [ -n "$QUICK" ] && games=60
for b in src dll; do
  if $T/bin-$b/Yomi.Headless.exe aicheck --games $games --both > $T/aicheck-$b.log 2>&1; then ok "$b: $(grep -iE 'differ|decisions' $T/aicheck-$b.log | head -1 | sed 's/^ *//')"
  else bad "aicheck $b (log $TM/aicheck-$b.log)"; grep -iE 'differ' $T/aicheck-$b.log | head -3; fi
done

step "encbench: FullEncoder vs FullEncoderRef"
if $T/bin-src/Yomi.Headless.exe encbench --games 100 > $T/encbench.log 2>&1; then ok "$(tail -1 $T/encbench.log)"
else bad "encbench: $(tail -1 $T/encbench.log)"; fi
if YOMI_SPEED_INPUTS=1 $T/bin-src/Yomi.Headless.exe encbench --games 100 > $T/encbench-speed.log 2>&1; then ok "speed block: $(tail -1 $T/encbench-speed.log)"
else bad "encbench speed block: $(tail -1 $T/encbench-speed.log)"; fi
if YOMI_SPEED_INPUTS=1 YOMI_OPTION_INPUTS=1 $T/bin-src/Yomi.Headless.exe encbench --games 100 > $T/encbench-option.log 2>&1; then ok "option inputs: $(tail -1 $T/encbench-option.log)"
else bad "encbench option inputs: $(tail -1 $T/encbench-option.log)"; fi
if YOMI_SPEED_INPUTS=1 YOMI_OPTION_INPUTS=1 YOMI_GEM_INPUTS=1 $T/bin-src/Yomi.Headless.exe leakcheck --games 440 > $T/leakcheck.log 2>&1; then ok "leakcheck: $(tail -1 $T/leakcheck.log)"
else bad "leakcheck, the input tells hidden cards: $(grep -m3 LEAK $T/leakcheck.log | tr '\n' ';') $(tail -1 $T/leakcheck.log)"; fi

step "replaycheck: the reference replay"
if [ -f "$REPLAY" ]; then
  for b in src dll; do $T/bin-$b/Yomi.Headless.exe replaycheck "$REPLAY" --continue > $T/replay-$b.log 2>&1; done
  rs=$(grep -o '[0-9]* of [0-9]* transitions reproduced' $T/replay-src.log); rd=$(grep -o '[0-9]* of [0-9]* transitions reproduced' $T/replay-dll.log)
  if [ -n "$rs" ] && [ "$rs" = "$rd" ] && [ ${rs%% *} -ge $REPLAY_MIN ]; then ok "$rs (both builds)"
  else bad "replaycheck: source '$rs', DLL '$rd' (need the same, at least $REPLAY_MIN)"; fi
else echo "   skipped: no $REPLAY"; fi

}

gpu_checks() {
step "ppo_update_check: the update vs the reference loop"
if $PY $CODE/python/ppo_update_check.py > $T/ppo.log 2>&1 && grep -q "ALL IDENTICAL" $T/ppo.log; then ok "all paths identical"
else bad "ppo_update_check (log $TM/ppo.log)"; tail -5 $T/ppo.log; fi

step "nets_check: hub network vs nets.Net"
if YOMI_SPEED_INPUTS=1 YOMI_EXE=$TM/bin-src/Yomi.Headless.exe $PY $CODE/python/nets_check.py --init $NET > $T/nets.log 2>&1 && grep -q PASS $T/nets.log; then ok "logits and value agree"
else bad "nets_check (log $TM/nets.log)"; tail -5 $T/nets.log; fi

}

python_tests() {
step "tests/: the python tests (tests/run_all.py), among them the dashboard card against the planner"
if $PY $CODE/tests/run_all.py > $T/tests.log 2>&1; then ok "$(grep -c '^ok' $T/tests.log) tests"
else bad "tests (log $TM/tests.log)"; grep -A8 "^FAIL" $T/tests.log | head -20; fi

}

part 1 digests; part 2 ai_encoder_replay; part 3 gpu_checks; part 4 python_tests
wait
for n in 1 2 3 4; do
  cat $T/part-$n.out; f=$(cat $T/part-$n.fails 2>/dev/null)
  if [ -n "$f" ]; then fails=$((fails + f)); else bad "part $n stopped before its end"; fi
done

if [ -n "$SMOKE" ]; then
  step "smoke test: one league round at toy sizes on this tree's pinned files"
  F=data/full; P=$F/twopop; S=$F/smoke-check/$(date +%Y%m%d-%H%M%S)
  mkdir -p $T/pinned/python $F/smoke-check
  (cd $CODE/python && cp --parents $($PY pinned.py) $T/pinned/python/) || bad "copying the pinned files"
  last=$(ls -d $F/twopop2/r*-reader-main | while read d; do [ -f $d/last.pt ] && echo $d; done | sort | tail -1)
  cp $F/twopop2.reader-args $S.reader-args 2>/dev/null
  YOMI_SPEED_INPUTS=1 YOMI_ORACLE=1 LEAGUE_TRAINER=full_stream.py YOMI_EXE=auto $PY $T/pinned/python/league_two_pop.py \
    --init ${last/reader/steady}/best.pt --init-reader $last/best.pt --anchor --hub --workers 24 --games 128 \
    --first-round 1 --rounds 1 --exploit-iters 2 --main-iters 3 --eval-every 1 --eval-games 16 --h2h-games 16 \
    --hard-frac 0.1 --oracle-from 2515 --belief-aux 0.5 --precision bf16 --lr-file $S.lr.json \
    --pool $($PY $CODE/python/registry.py base) --out $S > $S.log 2>&1
  if [ $? = 0 ] && [ -f $S/r01-reader-main/last.pt ]; then ok "smoke test passed"; rm -rf $S $S.reader-args $S.lr.json $S.log
  else bad "smoke test (log $S.log, stages $S/*/train.log)"; tail -5 $S.log; fi
fi

echo "== $((SECONDS - t0)) s; $([ $fails = 0 ] && echo "ALL CHECKS PASSED" || echo "$fails CHECK(S) FAILED"); scratch: $TM"
[ $fails = 0 ] && rm -rf $T
[ $fails = 0 ]
