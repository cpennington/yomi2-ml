# Full game: self-play, warm start and opener search

The full game runs on the real rules DLL through `Yomi.Headless`. Every run here is graded against the
built-in Hard AI (`builtin`), from both seats, over the balanced schedule.

## Pieces

| Piece | Where | Notes |
|---|---|---|
| Balanced schedule | `Program.cs` `--schedule balanced` | Mixed-radix round robin over ordered character pair × gem pair; the gem stride is coprime to G². |
| Encoder | `FullEncoder.cs`, `data/full/vocab.json` | 1,413 features, 257 actions (verb × rank, plus choices). |
| Game workers | `SelfPlayServer.cs` (`selfplay-serve`), started by the hub (`SelfPlayHub.cs`, `python/hub.py`) | K games interleaved per process, binary batched frames (protocol v2). The Python driver for them (`full_bridge.py`, about 35k decisions/s with 16 processes) was removed 2026-12-09: everything plays on the hub. |
| Trainer | `python/full_stream.py`; its docstring lists its modules (network: `python/nets.py`, which games: `python/match_plan.py`, update: `python/ppo_update.py`) | PPO-clipped, KL to a magnet, value head, RunLog for the dashboard; games on the GPU hub. (`full_selfplay.py`, the bridge version, was removed 2026-12-06.) |
| Warm start | `imitate-dump` (`ImitateDump.cs`), `python/attic/full_imitate.py` | Copies Hard AI's moves from Hard vs Hard games. |
| Opener search | `OpenerSearch.cs`, `python/attic/full_eval.py --search N` | One-step search at the combat openers (phases 25/26). |

### Trainer options

| Option | Effect |
|---|---|
| `--init` | Start from a checkpoint. |
| `--magnet-every N` | Refresh the magnet to the current net every N iterations (sp1, sp2). |
| `--magnet ckpt` | Keep the magnet fixed on a checkpoint (sp3). |
| `--magnet-best` | The magnet follows the best checkpoint by field score (sp4). |
| `--pool-frac` | Share of games against a past checkpoint, drawn from `--pool` plus every saved checkpoint. |
| `--hard-frac` | Share of games against Hard AI. |
| `--field ...` | Grade against Hard AI plus scripted bots and named frozen nets (`name=ckpt.pt`). Logs `field_mean`, `field_min`, `field_worst`; `best.pt` is the best by `field_mean`. |

## Opener search

At each opener decision, the search:

1. Draws N samples of what it cannot see: the opponent's unrevealed hand plus deck, and both deck orders.
2. Plays every (my opener, their opener) pair on a copy of the game.
3. Values the next decision with the network's value head, or uses the result if the game is over.
4. Solves `max_x mean_s min_{y_s} x'M_s y_s` by regret matching. I get one mix, since I don't see their hand. The opponent gets a best reply per sample, since they do see their hand.

As the defender, the search starts from a snapshot taken before the attacker's face-down commit, so the attacker's card is redrawn too.

These are the scores against Hard AI with the warm-start net, 256 games per seat on the same seeds:

| Samples | Win rate vs Hard AI | Time |
|---|---|---|
| 0 (policy only) | 0.420 ± 0.022 | 14 s |
| 4 | 0.477 ± 0.022 | 53 s |
| 16 | 0.459 ± 0.022 | 168 s |

More samples did not help. The value head is the limit: its held-out MSE is 0.81.

## Runs (win rate vs Hard AI)

| Run | Start | Setup | Result |
|---|---|---|---|
| sp1 | random init | self-play only; magnet refreshed every 20 iterations | 0.107 → 0.332 over 300 iterations (70 min), still climbing |
| imitation | random init | 12,000 Hard vs Hard games, 1.3M decisions; 12 epochs, value weight 0.05 | 0.365, held-out move accuracy 0.65 |
| sp2 | imitation net | as sp1 | 0.437 at iteration 10; peak 0.576 (iterations 100 and 170); 0.507 at iteration 300; entropy 0.68 → 0.17 |
| sp3 | sp2 iteration 100 | magnet fixed on the imitation net; 30% past checkpoints; 10% Hard AI | Field mean 0.725 → 0.66 and vs Hard 0.53 → 0.46 by iteration 50, pulled back toward the weaker anchor. Stopped. |
| sp4 | sp2 iteration 100 | magnet follows the best checkpoint by field score; pool and Hard AI as sp3 | Stable but flat: field mean 0.71–0.74, vs Hard about 0.55 through iteration 190 |
| sp5 | sp4 best | league (40% of games, opponents weighted by (1 − win rate)²); eval games scaled toward harder opponents | Flat: field mean up to 0.751, vs Hard 0.52–0.56 |
| imitation (60k) | random init | 60,000 Hard vs Hard games, 6.4M decisions (sparse files); 8 epochs | 0.446 (512 wide), move accuracy 0.69; 1024 wide 0.70 |
| exp1g | sp5 best | exploiter: every game vs frozen sp5 best, GAE λ 0.95 | vs sp5 0.53 → 0.68 in 150 iterations; vs Hard 0.53 → 0.60 |
| **sp6** | imitation (60k, 1024 wide) | GAE λ 0.95; league with sp4, sp5 and the exploiter; best-following magnet | 0.451 → **0.775** vs Hard (iteration 260); field mean **0.870**, worst matchup 0.775 |
| league1 | sp6 best | 4 rounds: 100-iteration exploiter vs the current main, then 100 main iterations with the exploiter added to the league | Exploiter win rate vs the main per round: 0.673, 0.646, 0.641, 0.616. Main field mean 0.86 → 0.84, vs Hard 0.71 → 0.68 |
| league2 | league1 round 4 main | 4 more rounds, same settings | Exploiter win rate 0.610, 0.599, 0.589, 0.576. Main field mean 0.838–0.848, vs Hard 0.674, 0.694, 0.667, 0.723 |
| league3 | league2 round 4 main | as league2 plus `--league-uniform 0.3` (floor against forgetting Hard AI and older opponents) | Stopped after round 1 (exploiter 0.570, main field 0.842, vs Hard 0.719) to free the GPU for the value network |
| polh-old / -hist / -summ | league2 round 4 main | 150 iterations, league plus 34% Hard AI; inputs 1,413 / 2,413 (+ card counts, last 6 combats, card-property histograms) / 2,503 (+ per-game summary) | Mean of iterations 100-150 vs Hard: 0.704 / 0.730 / 0.708; field 0.806 / 0.832 / 0.819 |
| twopop | league2 round 4 main | `league_two_pop.py`: steady (learner sees 1,413 inputs) vs reader (2,503), each with its own exploiter per round, 34% Hard AI | Reader vs steady head to head 0.508, 0.496, 0.470, 0.459. Round 4: steady vs Hard 0.775, field 0.859, exploiter 0.562; reader 0.752, 0.846, 0.586 |
| twopop2 | twopop round 4 mains | as twopop, reader's magnet is the newest steady main (`--anchor`), fast engine (`-p:RulesSrc=true`) | running |

Value network (`attic/value_record.py`, `attic/value_train.py`; 500k games, 10 positions each): held-out MSE 0.687 (256x2; bigger is no better), life + matchup logistic 0.721, the policy's value head 0.791. The newer inputs add nothing (0.691 / 0.695 / 0.696). Opener search with 4 samples on league2 round 4 main vs Hard: none 0.675, value head 0.635, value net 0.657, life only 0.683.

Blending steady and reader at play time (`attic/mix_eval.py`, twopop round 4, 1,024 games each, +-0.016): vs Hard / vs steady: steady 0.733 / 0.485, reader 0.758 / 0.476, half and half 0.733 / 0.474, reader weight ramping from 0 at 3 combats to 1 at 8: 0.755 / 0.487.

A value weight of 0.5 in imitation overfits the value head: held-out MSE rises to 1.1, worse than predicting 0. A weight of 0.05 keeps it at 0.81 and also improves move accuracy.

Lessons:
- The warm start is worth it. It took a couple of minutes to build and puts the network ahead of 300 iterations of self-play from scratch.
- A magnet that refreshes to the current net lets self-play narrow and drift: sp2 went from its peak of 0.576 back down to about 0.50.
- A magnet fixed on a weaker policy pulls the network back down (sp3).
- The jump came with per-move credit (GAE). Outcome-only credit over about 120 decisions per game was the bottleneck. The value head explained no more than life plus matchup (`python/attic/value_signals.py`). Wider networks barely help: 512 → 1024 wide gives +1 point of move accuracy, and 2048 wide or 6 layers are no better.
- Alternating exploiters and main training (`python/league_loop.py`, since replaced by `league_two_pop.py`) lowers exploitability each round, at a small cost against the fixed field.

## Reproduce

```
dotnet build src/Yomi.Headless -c Release
for i in 0..11: Yomi.Headless imitate-dump --games 1000 --seed 10000001+i*1000 --schedule balanced --schedule-base 1 --out data/full/imit/shardNN
python python/attic/full_imitate.py --data data/full/imit --epochs 12 --value-weight 0.05 --out data/full/imitw/net.pt
python python/full_stream.py --hub --init data/full/imitw/net.pt --iters 300 --games 2048 --out data/full/sp2
python python/attic/full_eval.py --net <ckpt> --games 256 --search 0 4
```

## Speed (2026-12-03)

Profiled sp4 (2,048 games per iteration, 30% past nets, 10% Hard AI, field eval every 10 iterations): about 50 s per
iteration, with the machine mostly idle.

| Cause | Fix | Effect |
|---|---|---|
| 4-8 games per iteration loop `c_healing_touch` → forced `c_cancel` (Healing Touch with nothing to fetch) until the 5,000-move cap; thousands of rounds with batches of 1-5 | The server drops, for net seats and for the rest of the turn, any move whose sub-phase offers only cancel/undo | Rounds per 1,024 games 5,142 → 456; no stuck games |
| Dense float32 features (5.6 KB per decision) through the pipes | Protocol v3: sparse rows (about 56 nonzeros of 1,413); bridge accepts v2 and v3 | Features identical on 37k positions |
| Lockstep rounds: every worker waits for the slowest, and for the policy | `run_mixed` is asynchronous: a reader thread per worker, each batch takes the ready frames | 2,048 net games 10.5 s → 7.5 s |
| Worker processes started one at a time (1.6 s per run) | Start all, then read headers | |
| Eval: 20 sequential runs (Hard AI and each field opponent, each seat) | One mixed run, same seeds | Eval ~70 s → ~15 s |
| Python policy per batch: CPU copies, `Categorical` validation and several host syncs; training buffer built in NumPy | One GPU transfer per batch, Gumbel-max sampling, learner rows kept on the GPU (fp16) for the update | Play 10 s → 7 s per iteration |

Result with sp4's settings: play about 7 s and about 9-10 s per iteration including amortized eval, against about 50 s.
`BRIDGE_PROF=1` prints the bridge's main-loop time split (wait, concat, policy, on_round, send) per run.

Not worth building now: a rules-engine rewrite. Legal-move listing plus HandleMove is about 2 s of each worker's
time per iteration, and the workers already wait on Python half the time, so even a free engine saves at most a few
seconds per iteration. Revisit if search with many rollouts becomes the workload.

Later (commits c86ec90 and the persistent-worker commit): game processes JIT fully at start (`TieredCompilation`
false; tiered warm-up was most of a short-lived worker's CPU), skip the opener snapshot unless searching, and stay up
between batches (`selfplay-serve --persistent`; the hub keeps a pool). Same games as fresh processes. With another run sharing the CPU: play 9 s → 7 s per iteration.
`Yomi.Headless enginebench` times the engine alone: about 30 us per HandleMove once warm.

Debug options on `selfplay-serve`: `--profile` (time split per worker on stderr), `--trace-at N` (40 moves of any
game that reaches N moves).

### GPU hub (2026-12-04)

`full_stream.py` (formerly `full_selfplay.py --hub`) plays through `Yomi.Headless selfplay-hub` (src/Yomi.Headless/SelfPlayHub.cs, Gpu.cs,
python/hub.py): the same `selfplay-serve` workers, seeds and gathering as `run_mixed`, but the networks run on the
GPU inside the C# process (cuBLAS fp32 plus two NVRTC kernels, loaded from the CUDA 13 DLLs in
`.venv/Lib/site-packages/torch/lib`, so nothing to install; `YOMI_CUDA_DIR` overrides). Python sends weights each
call and gets back results plus the learner's rows (sparse features, mask, action, log-prob, value).
Checks: logits bit-identical to torch on 4,000 positions; with greedy play, 384 games (net vs net, vs Hard AI, vs a
past net) give the same results and the same 43k learner rows (features, masks, actions) as the Python path.
`HUB_PROF=1` adds each worker's `--profile` line; `hub.prof` has the hub's split and worker CPU seconds.

Speed so far (measured while another training run shared the machine, so noisy): no clear gain over the Python path.
The workers, not the policy loop, are the limit: about 31 CPU-seconds per 2,048-game iteration with 34% Hard AI games.
Also tried and dropped: splitting each iteration over 2-4 Python player processes (same games; play 5.1 s vs 5.6 s).

### Faster Hard AI (2026-12-04)

src/Yomi.Headless/FastAI: the Hard AI's opener logic (`YPhase_Opener.AIMove_`, phases 25/26) and its combo planner
(`YPhase_ContinueCombo.AIValueOfBestPlan`), ported from the decompiled DLL and then sped up without changing a
single answer. The built-in agent uses it (`YOMI_DLL_AI=1` switches back to the DLL). Checks:
`Yomi.Headless aicheck --games N [--both]` asks both versions at every Hard AI decision (0 differences over 80k
decisions); 400 full games through the bridge (net vs Hard AI both seats, Hard vs Hard) end identically.

Where the time went and what changed (100 Hard-vs-Hard games, whole AI move including its game copy):
- Every AI move copied the whole game, including the display-only game log, and each combat playout copied that
  copy again: the AI's copy now leaves the log out.
- 85% of an opener decision is the combo planner run after each candidate card. Its duplicate-plan check scanned
  every plan found so far and built lists for each: now it looks only at plans of the one length that can match,
  compared as integer codes.
- A per-node card-value table that is only read in a rare case is filled lazily; the legal-card pass's combo checks
  and the node's legality analysis are reused instead of recomputed.
Result: AI moves 2.85 s → 1.57 s (openers 0.89 → 0.47 ms each). In a 2,048-game iteration with 34% Hard AI games,
worker CPU went from about 31.6 to 24.7 CPU-seconds, and play from 6.7 s to 5.1 s (4 runs each, with the league
run sharing the machine). What remains in the AI is mostly the rules engine itself (game copies and phase runs
inside playouts); the rest of worker CPU is the engine and encoder for the network's own decisions.

### Rules engine from source (2026-12-04)

src/YomiRules is the decompiled YomiRulesAssembly built as our own project (same assembly name and types), then sped
up. `dotnet build src\Yomi.Headless -c Release -p:RulesSrc=true` builds against it instead of the game's DLL; without
the flag nothing changes. Every change keeps the game state after every move identical to the DLL's:
`enginebench --games N [--ai [--fastai]] [--undo] --digestout file` writes one hash per game of the serialized state
(which includes the game log) after each move; compare the files from the two builds. Checked on 1,300 games after
each change (a local loop over enginebench --digestout), then 8,200 more (random moves, cancel/undo included, our Hard AI
and the engine's own), plus 600 bridge games (net vs net, vs Hard AI both seats, Hard vs Hard) with identical results.

Tools: `enginebench --sample` is a sampling profiler that needs nothing installed (a second process suspends the
game thread every ~0.5 ms and reads its instruction pointer and stack; methods are mapped through the runtime's JIT
events). `-p:RulesProf=true` adds timers inside HandleMove. `copybench` times game copies.

What changed:
- Hand auto-sort looked up each card's sort position with a generic array search that boxed every comparison
  (about 12% of a move): now a table. Same for rank-from-character lookups and other enum/char array searches.
- Card stat modifiers are recomputed for every card after every move; their change check built two strings per
  card: now compared field by field, and the rank list is cached per character.
- Log messages (logging is off) were still built: now only when logging is on.
- Display-only work for the game client (the commands string, phase descriptions and texts) is skipped when
  `YRulesGame.clientOutput` is off, which Engine.Init does (YOMI_CLIENT_OUTPUT=1 keeps it).
- Player copies share the cached card-modifier lists (never changed in place) instead of copying them.
Result: random-move games take ~70% of the DLL's time; in a 2,048-game iteration with 34% Hard AI games, worker
CPU went from about 25 to 17-20 CPU-seconds (measured while training shared the machine).

Round 2 (profiled with dotnet-trace and the sampler):
- Game copies made for the AI's lookahead no longer seed a Guid-based random generator or read the clock
  (the generator's state is copied over right after, and the start time is display-only).
- The engine's AI timers and its AI description text (display-only) are off unless YOMI_CLIENT_OUTPUT is set.
- Combo-phase AI moves (YPhase_ContinueCombo.AIMove) now use the ported combo planner too (FastAI/ComboMoveAI.cs,
  generated from the decompiled method); aicheck shows 0 differences from the DLL's AI.
- AIValueOfKeepingCard reuses scratch lists instead of copying the hand twice per call, and counts with loops
  instead of LINQ; player copies use AddRange instead of growing each zone list one card at a time.
- The combo planner builds the plan-key prefix once per node instead of once per candidate card.
Checked after each change: engine digests (1,300 games plus 800 more with undo), aicheck 0 differences over
34,791 AI decisions. Result, with both builds carrying the same FastAI code: worker CPU per 2,048-game iteration
16.0 CPU-s vs 21.3 with the DLL (best of 5, W=8, while a training run shared the machine), iteration 6.2 s vs 7.3 s.
The profile is now flat (no method above ~4% self time); the next big step would be cheaper game copies for the
AI's lookahead (YRulesGame/YPlayer copy is ~20% of AI time).
Round 3: the AI's lookahead copies (combo planner nodes, opener payoff playouts, the AI's own copy per decision)
reuse spare game objects (FastAI/GamePool.cs) with the source engine. YRulesGame.CopyAsNewFrom first resets the
fields SetFrom leaves alone to a new copy's values, so a reused object equals a new copy (with the DLL, Rent is still
a new copy). Checked: 6,700 games of engine digests (random, both AIs, undo) and 600 bridge games identical. AI
benchmark time 0.94 s -> 0.80 s; at the hub the gain is within noise (best 16.1 vs 21.9 CPU-s for the DLL build).
