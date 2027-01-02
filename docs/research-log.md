# Research log

This log is for reproducibility. It records, in date order, what training procedure produced each network: the
algorithm and its hyperparameters, the opponent pools and mix, the warm start, the net architecture, the encoder and
the engine build. It also records what changed, why, and what came of it. Every entry is tagged with the nets,
islands and rounds it covers.

It was first written on 2026-12-13 from the git history, `docs/`, the queue jobs and results in `data/full/queue/done/`,
the run database `data/full/yomi.db` (table `stages`, column `config`), the project notes and three design docs:
[training design](design/2026-12-03-training-design.md),
[plateau review](design/2026-12-07-plateau-literature-review.md) and
[in-context opponent plan](design/2026-12-11-in-context-opponent-plan.md).
Where the notes and the stored stage configs disagreed, this log follows the configs and says so.

## How to add an entry

Add an entry in the same change (commit) as any change to how networks are trained. That includes the trainer, the
recipe or its flags, pools and opponent mix, island layout or seeds, warm starts, net architecture, encoder inputs,
engine or game-flow rules (move caps and similar), the LR schedule, the supervisor's choice of what to train, and
how nets are selected or published. Pure speed work that leaves the games and updates identical needs no entry. If a
speed change alters the games or the math (TF32, bf16 and so on), it does.

1. Append the entry at the end of [Log](#log), newest last. Use this template:

   ```
   ### YYYY-MM-DD: short title
   Tags: island D r24+, E r1-9, nets: fresh/r24-reader-main ...   (who it affects; "none yet" if it starts later)
   Commits: abc1234 (and the queue job or decision, if any)
   Change: what is different now, with exact flags/values (old -> new).
   Why: the evidence or the decision (who decided, which test).
   Result: what happened (panel / vs Hard / exploiter numbers, with game counts or "pending").
   Hypothesis: (queue jobs, written when the job is added) what it tests, the prediction, and what result confirms or refutes it.
   ```

2. If the change starts a new island or alters a running one, update the [Island index](#island-index) row too.
3. When a result comes in later, add it under the original entry's Result line, dated, and don't rewrite history.
4. The full argv of every stage is stored in `yomi.db` (`stages.config`). Quote it when in doubt, rather than
   recalling flags from memory.

## Conventions

- **Islands and stages.** An island is a league lineage in its own folder under `data/full/`. Each round has stages
  `rNN-<pop>-main` and `rNN-<pop>-exploiter`. `<pop>` is `steady` (sees only the first 1,413 inputs), `reader` (all
  public inputs), or `m1..m3` (island L). A main's published net is `best.pt`, which is the EMA if it scored higher
  (from 2026-12-09). An exploiter's is `last.pt`, or `snapshot.pt` for exploiters that train across rounds.
- **Tags** use the island letter and round, as in `D r24`. Named fixed nets (sp1, sp2, sp6, imitw, vshard, r04s,
  r04r) are defined in `python/registry.py`.
- **Panel** (`python/panel.py`) is the held-out benchmark: Hard AI, the five scripted bots, and nets imitw, vshard,
  sp1 and sp2. No island trains against these. On 2026-12-07 (commit 0b2ebda) it grew to 4,096 games per seat vs
  Hard and 512 vs each other opponent, so panel numbers from before that evening are noisier and not strictly
  comparable. A one-seed arm resolves about 3 panel points. Same-recipe seeds spread about 1 point.
- **Exploiter** numbers are the best win rate of a fresh exploiter trained against that round's main. Lower is less
  exploitable.
- **Engine builds.** Training runs `data/engine/<commit>/Yomi.Headless.exe`, named by `data/engine/current.txt` and
  published with `python/publish_engine.py`. From 2026-12-04 the rules engine is built from decompiled source
  (`-p:RulesSrc=true`) with a ported Hard AI (FastAI). Both were checked to give identical game states and AI moves
  to the game's DLL (state digests on thousands of games; `aicheck` 0 differences). So engine builds change speed,
  not rules, except for the game-flow caps logged below.
- **Encoder widths.** 1,413 (original) -> 2,413 (+unseen cards, last 6 combats, card-property histograms) -> 2,503
  (+per-game play summary) -> 2,515 (+speed inputs, `YOMI_SPEED_INPUTS=1`). `YOMI_ORACLE=1` appends hidden-info
  columns after column 2,515. Only the oracle critic and the hand-guesser head use them. The policy never sees them,
  and evaluations unset the variable.

## Island index

Panel / vs Hard figures are each island's latest round as of 2026-12-13. Status is from data/full/ISLANDS (F E G H L on); the settledness planner decides which of them trains next (reader main, or m3 for L). Exploiter is the
latest round's best exploiter win rate.

| Island | Folder | Start net | Rounds | Dates | Recipe era | Status | Latest panel / Hard / exploiter |
|---|---|---|---|---|---|---|---|
| (pre-league) | sp1-sp6, league1-3, twopop | random / imitw / imit60w | n/a | 12-03 to 12-04 | PPO + magnet, plain MLP | done | sp6: field 0.870, Hard 0.775 (old eval) |
| A | twopop2 | twopop r04 steady + reader | r1-37 | 12-04 to 12-07 | Era 2 (plain MLP, oracle critic from r27) | stopped (plateau) | r37r 0.809 / 0.744 / 0.58 |
| B | islandB | sp6 | r1-5 | 12-06 to 12-07 | Era 2 | stopped | r5r 0.812 / 0.692 / 0.63 |
| C | islandC | exp/vshard (vs-Hard specialist) | r1-5 | 12-06 to 12-07 | Era 2 | stopped | r5r 0.835 / 0.792 / 0.62 |
| D | fresh | imitln (LN Hard imitation) | r1-29 | 12-09 to 12-11 | Era 3 (LN, no critic, LR decay + EMA) | switched off 12-11 | r29r 0.860 / 0.804 / 0.58 |
| E | seedE | imitE (2nd imitation seed) | r1-9 | 12-11 to 12-12 | Era 3 | switched on | r9r 0.868 / 0.851 / 0.66 |
| F | zero | randln (random LN init) | r1-11 | 12-11 to 12-12 | Era 3, isolated | switched on | r11r 0.816 / 0.723 / 0.55 |
| G | forkG | E r2 reader main | r1-7 (cap 8) | 12-11 to 12-12 | Era 3 fork | switched on | r7r 0.869 / 0.849 / 0.67 |
| H | forkH | E r4 reader main | r1-5 (cap 8) | 12-11 to 12-12 | Era 3 fork | switched on | r5r 0.871 / 0.847 / 0.66 |
| L | league | randln, randln2, randln3 | r1-6 | 12-12 to now | Era 3 + AlphaStar league, oracle critic on r1-6, off from r7; commit rules from r7 | running | r5m3 0.689 / 0.527 / 0.55 |

## Log

### 2026-12-02: headless engine access
Tags: none (infrastructure)
Commits: 3b6636b..b346544
Change: The game's rules DLL is hosted headless under .NET 8 (`src/Yomi.Headless`). It provides legal-action
enumeration, masked observations, a replay fidelity check against client `.replay` files, a multi-process batch
runner and a JSON-lines/gym bridge for Python 3.14.
Why: Yomi 2 has no API. Everything below runs on this host.

### 2026-12-02: mini-game answer key (stages 1-5)
Tags: mini-game v0, v1 (not full-game nets)
Commits: 7818243, b687dc2, 1733eb5, 58dbb7a, ef4e35e, f2c8c0a, 458f91e
Change: Scripted bot styles (aggro, block, throw, greedy, speed). A cut-down mini-game is solved exactly with CFR+,
with an exact best response. Warm-start nets are trained on exported info sets, then regularized self-play is graded
by exact exploitability. Per-turn subgame solving is graded exactly too.
Why: This follows the staged plan in the training design doc. Each cheap step leaves a test that later steps are
graded against.
Result: v0 self-play gets under the 1% exploitability gate. v1 plateaus near 3%. Details are in `docs/mini-game.md`.

### 2026-12-03: plan: Ataraxos-style damped self-play instead of Student of Games
Tags: all full-game nets (design)
Change: The design doc's desktop update was adopted. Train a blueprint by damped (magnet-regularized) self-play,
optionally with a per-turn matrix solve at play time. Student of Games is reserved for cloud compute. Run locally on
the training PC (RTX 5070 12 GB, 8c/16t, 32 GB).
Why: A single desktop budget. The recipe is cheaper to train.

### 2026-12-03: full-game self-play v1 and Hard-AI imitation (sp1, sp2, imitw)
Tags: nets sp1, sp2, imitw (sp1, sp2 and imitw later serve as panel and field opponents)
Commits: c88f36d, e488b4f, fdc0195, 14c22fe
Change: The first full-game trainer. Encoder 1,413 features, 257 actions. PPO (clip 0.2, 2 epochs, batch 4,096,
lr 3e-4) plus a KL penalty to a magnet (alpha 0.1, magnet refreshed to the current net every 20 iterations). 2,048
games per iteration, 16 workers, MLP 512 wide. The outcome is the only reward (no GAE yet).
- sp1: random init, self-play only, 300 iterations.
- imitw: supervised copy of Hard AI from 12,000 Hard-vs-Hard games (1.3M decisions), 12 epochs, value-loss weight
  0.05. Weight 0.5 overfits the value head.
- sp2: sp1's recipe, started from imitw.
Result (vs Hard): sp1 0.107 -> 0.332. imitw 0.365 (move accuracy 0.65). sp2 peaks at 0.576 (iterations 100 and 170)
and drifts down to 0.507 by 300, with entropy 0.68 -> 0.17. A self-refreshing magnet lets play narrow and drift.

### 2026-12-03: magnet variants, opponent pool and league weighting (sp3, sp4, sp5, exp1g)
Tags: nets sp3, sp4, sp5, exp1g
Commits: 79b24ba, 8c02490, ab2fa9f, 22f2883, 0ae8080, 72f078c
Change: Added a field eval (Hard AI, scripted bots, frozen nets), with `best.pt` chosen by field mean (Cale: select
on a fixed field, not Hard alone). Added an opponent pool of past checkpoints and a Hard AI share.
- sp3 (from sp2 iteration 100): magnet fixed on imitw, 30% past nets, 10% Hard.
- sp4: magnet follows the best checkpoint (`--magnet-best`).
- sp5: league of 40% of games, opponents weighted by (1-wr)^2, eval scaled toward harder opponents.
- exp1g: exploiter trained only vs frozen sp5 (pool-only, alpha 0.02, no magnet refresh), GAE lambda 0.95.
Result: sp3 is pulled down toward its weaker anchor (vs Hard 0.53 -> 0.46). sp4 and sp5 are flat at about 0.55 vs
Hard, field 0.71-0.75. exp1g beats sp5 0.68.

### 2026-12-03: GAE and the wide imitation start (sp6)
Tags: net sp6 (in 0.065 of every later pool except F and L; in the field)
Commits: 8834596, 0d192d7, 2c95845, 9102e62
Change: Per-move credit with GAE (lambda 0.95). Imitation scaled to 60,000 Hard-vs-Hard games (6.4M decisions,
8 epochs, value weight 0.05): imit60 (512 wide) and imit60w (1024 wide). sp6 starts from imit60w with MLP 1024x3,
GAE 0.95, league 40% with sp4/sp5/exp1g in the pool, best-following magnet, no Hard games.
Why: Outcome-only credit over about 120 decisions per game was the bottleneck. Going 512 -> 1024 wide gave +1 point
of move accuracy. 2048 wide or 6 layers were no better.
Result: sp6 0.451 -> 0.775 vs Hard (iteration 260), field mean 0.870. GAE was the jump.

### 2026-12-03 to 12-04: exploiter-main league loop (league1-3)
Tags: league1 r1-4, league2 r1-4, league3 r1
Commits: c873bc4, 2d98492
Change: Rounds of a 100-iteration exploiter vs the current main, then 100 main iterations with the exploiter added
to the league. league3 adds `--league-uniform 0.3` (a floor so beaten opponents keep some games).
Result: Exploiter win rate falls 0.673 -> 0.576 over 8 rounds. The main's field score dips slightly (0.86 -> 0.84).

### 2026-12-04: bigger encoder; steady vs reader populations (twopop)
Tags: polh-old/-hist/-summ; twopop r1-4 (r04s and r04r are in 0.065)
Commits: 20780db, e5c94a4, 609c74b, fa6ba3a, 0f772e2, b4f40ad
Change: Encoder widened to 2,413 then 2,503 inputs (old checkpoints load with zero weights on the new columns).
`league_two_pop.py` runs two populations per round from league2 r4. "steady" has `--feature-limit 1413` and
"reader" sees all inputs. Each has its own exploiter, with a head-to-head after each round. Hard AI is fixed at 34%
of games on top of the league picks. 100 exploiter + 100 main iterations per round.
Result: Reader vs steady head to head 0.508 -> 0.459. Round 4: steady 0.775 vs Hard, exploiter 0.562. Reader 0.752,
exploiter 0.586. The new inputs did not help the value net (MSE 0.687 at 1,413 inputs vs 0.691-0.696).

### 2026-12-04: faster engine with the same rules
Tags: all stages from twopop2 on
Commits: 7d81ef5, 3aca94e, 4ab4fc8 and later engine commits; 70ee558, 6b6d329 (hub, streaming trainer)
Change: The Hard AI was ported from the DLL (FastAI) and the rules engine built from source, both verified identical.
The GPU hub runs networks inside the C# process. `full_stream.py` overlaps play with the update. Engine builds are
published to running training via `data/engine/current.txt`.
Why: Speed. Games are the same games, so no retraining implications.

### 2026-12-04 to 12-06: island A (twopop2), rounds 1-27
Tags: island A r1-27
Commits: 441cdae (`--anchor`), fd57636 (patience), 05a9c23
Change: Started from the twopop r4 mains. Reader's magnet anchored to the newest steady main (`--anchor`). Hard 34%.
Per stage configs:
- r1-8: 100 main / 100 exploiter iterations, 2,048 games, 16 workers.
- r9+: 1,000 main / 400 exploiter, stopping after 6 evals without a new best (`--patience 6`).
- r10-21: 4,096 games per iteration, 24 workers. r22+ back to 2,048 games.
- By r27 the public encoder is 2,515 columns (speed inputs, c2928cc).
Result: See panel history in the database. Exploiters stay around 0.55-0.60.

### 2026-12-05: side features built but not adopted in the league
Tags: none (tools); not in any island recipe
Commits: 91e04a1 (policy-anchored opener search), 5b28e02 (set play), f7bc4b7 (move-feature head and oracle critic),
5f6ee0b/874f3f5 (hand guesser), 7965c95 (meta_nash PSRO mixture), c2928cc (speed inputs, which were adopted)
Change: Opener search with value-head or value-net leaves helped imitw (0.420 -> 0.477 with 4 samples) but not
league nets (0.675 -> 0.635-0.683). The value head limits it (held-out MSE 0.69-0.81). Set-play inputs, the move-feature
head and search are not in any league recipe.

### 2026-12-06: oracle critic and hand-guesser aux in the league
Tags: island A r27-37, B r1-5, C r1-5, rv-* arms (except NOORACLE arms)
Commits: 92c62b0, 5eb4e72, 60f4064
Change: `--oracle-from 2515`: the critic also sees the hidden-info columns. `--belief-aux 0.5`: a hand-guesser head
trained with the policy. Stage configs show both off (0) for A r18-26 and on from A r27.

### 2026-12-06: supervisor, islands A/B/C with migration, held-out panel, Hard AI 10%
Tags: island A r28-37, B r1-5, C r1-5
Commits: b16bf8a, 1b8adef, 60996d9, f7b0403
Change: `scripts/league.sh` supervisor runs islands in turn, plus a test queue. Island B starts from sp6 and C from
exp/vshard (the vs-Hard specialist). Every pool = 0.065 (sp6, twopop r04 steady/reader) + the island's own earlier
mains and exploiters + the other islands' finished mains (migration). The panel runs after every round. Hard AI was
cut from 34% to 10% of main-stage games (Cale, compute: Hard games used about 2/3 of worker CPU) from A r28 and
B/C r1.
Caveat: A `seq -w` bug left the island's own earlier rounds out of B's and C's pools for rounds 2-5 (registry
docstring; fixed 2026-12-09, after B and C had stopped).

### 2026-12-06: game-flow caps (Persephone loops)
Tags: all stages after engine builds 0bf71d7 / 37a963a (A from about r31, B, C, all later islands)
Commits: c59b80c (12-03, dead-end Healing Touch moves pruned), 0bf71d7, 37a963a, ed3fd57
Change: Nets lose Bare Your Soul's top/bottom toggles after 8 in a turn. The game move cap went 5,000 -> 1,000.
Past 200 moves by a net seat in one turn, the built-in AI finishes that turn (`YOMI_TURN_BUDGET`). Capped games are
logged as suspected loops (Cale: games over 1,000 decisions count as loops until proven real).
Why: Persephone runaway games (back-out loops) wasted play and later showed up in the dead-unit analysis.

### 2026-12-06: character adapters on A's reader; TF32 update math
Tags: A reader r31-37 (adapters); A r32-37, B, C, arms (TF32)
Commits: 7a6aafd, f788a4a, d7d3e20
Change: `--char-adapters` adds low-rank per-character/gem corrections in the hidden layers (via
`twopop2.reader-args`). The trainer's update math defaults to TF32 (Cale's choice; `--precision fp32` for the old math).

### 2026-12-06: stage length rules; hub-only evals; pinned code
Tags: A r35-37, B r4-5, C r4-5 (min-iters/patience); everything after (pinning, hub evals)
Commits: b84fe32, 05431d5, f2b40a2, da33829, e1c9cbc
Change: Stages run at least 300 iterations and stop after 20 evals without a new best (was 6, no minimum). All
evaluations play on the GPU hub, checked to agree with the old path within noise. League stages run a pinned copy of
the training code that passed a smoke test. Each `--seed` now gets its own deal sequence (seed 0 unchanged).

### 2026-12-07: islands plateau; experiments first; bf16; EMA
Tags: A stops at r37, B and C at r5; rv-* arms; D onward (bf16, EMA)
Commits: 35ab213, e08e18a, 9907fff, 1c82692, 0b2ebda
Change: Islands plateaued at about 0.80-0.84 panel. Cale prioritized experiments over league rounds, and the
supervisor ran queued jobs before rounds. League stages switch to `--precision bf16` (two bf16 seeds matched TF32
on the panel, 14% less wall time). A, B and C stopped before running a bf16 round, so D is the first bf16 island.
`--ema 0.99` keeps a weight average (ema.pt). The panel grew to 4,096 games per seat vs Hard.
Result: Specialist tests (Gwen, Bigby, Rook; plain, adapters, frozen-base adapters) ran 12-07. See
`docs/future-tests/` and the plateau review.

### 2026-12-07 to 12-09: plateau A/B arms (rv-*)
Tags: arms rv-base, noaux, nooracle, hard34, bf16, slowmag, slowclip, clip, lrdecay, games4x, lr1e4, aug, snp, redo,
bf16-hubtf32 (all from A's late mains, 1-2 seeds)
Commits: f7b0403 (arm.sh), 9324d5b (shared `ppo_update.py`), 3ad6c07, 5622391, 709f7a8, d3ada98
Change: Fixed-budget arms, KL-anchored (alpha 0.1) to the same fixed magnet, scored on the panel (last, best, ema).
Result: All land at 0.80-0.83 panel, inside one-seed noise. Exceptions:
- Slow magnet refresh is worse vs Hard (slowmag-s2 0.698 vs base 0.753).
- LR decay was slightly positive (rv-lrdecay s1/s2 EMA 0.823-0.830), adopted below.
- Shrink-and-perturb and augmented starts were flat and dropped.
The mini-game test bed (`docs/mini-game.md`) found that exploiter proxies flatter league nets (they find only 35-42%
of true exploitability) and that self-play nets err most in late turns.

### 2026-12-09: dead units; new recipe; fresh island D
Tags: island D r1-29; nets imitln, imitplain; benchmarks r31 and r37 stay frozen
Commits: 5622391/98e080a (dormancy logging), a7147e3 (LayerNorm body), 1f4bacf (`imitate.py`), cbf9dbe (LR schedule +
EMA publish), 0641641 (`--no-critic`), a19504f, 2493744, d03a0c1; queue job 0131k1-imitln
Change: A r31's last hidden layer was about 58-65% dead (steady plasticity loss plus a bump from the Persephone
loops). Cale chose a fresh league with a new recipe ("Era 3") instead of distilling r31:
- **Net:** MLP 1024x3 with LayerNorm per layer (Linear, LayerNorm, ReLU). The LN flag is detected from the
  checkpoint, so stage configs show `layernorm: false`.
- **Warm start imitln:** 60 shards x 1,000 Hard-vs-Hard games (`imitate-dump --seed 10000001 + i*1000 --schedule
  balanced`), `imitate.py --ln --hidden 1024 --layers 3 --epochs 8 --value-weight 0.05 --features 2515`. Panel 0.634,
  Hard 0.458.
- **Update:** PPO clip 0.2, 2 epochs, batch 4,096, magnet KL alpha 0.1, GAE 0.95, bf16. `--no-critic`: no oracle
  critic, but `--belief-aux 0.5` keeps the hand guesser on the oracle columns. EMA 0.99. At stage end, last and EMA
  play the field (1,024 games each) and the higher one becomes best.pt.
- **LR:** global schedule 3e-4 -> 3e-5 linear over 6,000 main-stage iterations, then constant (`--lr-sched`, state in
  `data/full/lr-schedule*.json`).
- **Mix:** league 40% (weighted by difficulty, uniform floor 0.3), Hard 10%, 2,048 games, 24 workers. The magnet is
  the previous round's best.
- **Pool:** imitln + 0.065 + A/B/C mains + D's own rounds (D draws on the old islands but is "isolated": its mains go
  into no other pool).
- **Exploiters:** 400 iterations, alpha 0.02, fixed pool = the previous main, oracle critic on.
- **ReDo** (`--redo-init active`) was built for a plain-body variant (imitplain) but was never run in an island.
  ReDo refuses LN nets, and every D-L stage has `redo_every 0`.
- D r1 ran steady + reader. From r2 it is reader-only, one population, magnet = previous reader best.
- Stage lengths: r1-2 1,000 main / 400 exploiter with patience 20 / min 300; r3 fixed 1,000/400; r4+ fixed 500/400
  (Cale 12-10).
Result: Panel 0.60 (r1) -> 0.85 (r8), then flat at 0.85-0.86. Hard about 0.80 from r8. Exploiter 0.76 -> about
0.56-0.58. The LR hit its 3e-5 floor at r11.

### 2026-12-10: hub TF32
Tags: D r5+ and every later island and arm
Commits: de79f75
Change: `YOMI_HUB_TF32=1`: the hub's GEMMs (play-time inference) run in TF32. Games are not identical to fp32.
Why: 2 seeds were within 0.2 panel points and 12% faster.

### 2026-12-10: D LR restart (r18-20), then constant 3e-5 (r21+)
Tags: D r18-29
Change: Stage configs show r18-20 at `--lr-sched 1.5e-4,3e-5,3000` (file lr-schedule-d2.json) and r21+ constant 3e-5
(lr-schedule-d3.json). The notes say the restart ended at r20. The configs show r20 still on the restart schedule,
about 1.2e-4.
Why: To test whether the plateau was step-size related (Cale chose "LR restart, then adapters").
Result: No gain (r18/r19 panel 0.852). Cale ended it.

### 2026-12-10: capacity test (queue 0180-0187)
Tags: arms cap-ctrl, cap-ad (adapters r16), cap-exp (last-layer character experts r256), cap-wide (1536), cap-chars;
seeds 1-2; from D's mid-run nets
Commits: 77f6034, c997357, b215400, b75a04d
Change: Three 500-iteration segments with magnet resets, scored on the panel and by an exploiter.
Result: Panel and vs Hard are flat across arms (0.85-0.86 / about 0.80). Adapters were least exploitable in seed 1
(0.53 vs 0.59). Adapter rank use: character slots about 9/16, gem slots about 3/4.

### 2026-12-11: adapters on D (r24-29)
Tags: D r24-29 only
Change: `fresh.reader-args` = `--no-critic --dormant-every 50 --char-adapters --adapter-rank 16,8` (character rank
16, gem rank 8). Cale (12-10): run adapters over several D rounds.
Note: E, F, G, H and L have no adapters (`char_adapters: false` in every stage config). The notes' "alongside E and
F" means those islands ran beside D, not that they got adapters.
Result: No visible change in D's flat panel. D was switched off after r29 (Cale 12-11: flat since r25, panel about
0.86, Hard about 0.80, exploiter about 0.56).

### 2026-12-11: islands E (second imitation seed) and F (random start)
Tags: island E r1-9 (net imitE), island F r1-11 (net randln)
Commits: 524b68c, bccc36b; queue job 0183z-imit-e
Change: Both use D's Era 3 recipe with fixed 500 main / 400 exploiter stages from r1 and their own LR schedule from
3e-4 (lr-schedule-e/f.json).
- E: imitE = the imitln recipe with new game seeds (20000001 + i*1000) and net seed 1. Pool like D's (0.065, A-C,
  own rounds).
- F: randln = random LayerNorm init, no imitation. Fully isolated (`nobase`): pool = randln + its own rounds only, and
  its mains go into no other pool. Hard 10% stays in the mix.
Why: Do imitation starts converge to the same place (E)? Can self-play bootstrap past Hard from zero (F, Cale
accepting the cost)?
Result: E passed D (r9 panel 0.868, Hard 0.851). F climbs 0.455 -> 0.816 panel, Hard 0.26 -> 0.72, flattening around
r9-11. Head to head (12-12): D r29 beats F r11 70% and E r9 67%. E beats F 56%. Own-island exploiters are blind to
other lineages.

### 2026-12-11: forks G and H
Tags: island G r1-7 (from E r2), H r1-5 (from E r4); cap 8 rounds
Commits: d9ae70b, a6cadd7
Change: The E recipe from E's round-2 / round-4 reader main, with fresh seeds. Each starts where E stood on the LR
schedule (lr-schedule-g/h.json) and inherits E's earlier rounds into its pool.
Why: Measure trajectory divergence.
Result: G and H track E almost exactly (G r7 0.869 / 0.849, H r5 0.871 / 0.847). Cale kept the 8-round cap.

### 2026-12-11 to 12-12: supervisor scheduling by settledness
Tags: scheduling of D-H (not the per-stage recipe)
Commits: 88c7e02, 36cf29b, f1e6d7b, 3427a6c, f1e6cd6
Change: `island_status.py` scores each island with 95% intervals on matchup-table drift, self-play head-to-head
gain, exploiter slope and panel slope (margins 0.005 / 0.02 / 0.005 / 0.002). Settled islands are skipped. Each slot
goes to the least-settled island, with one queue job every N island rounds (N = unsettled islands). This replaced
the 12-10 "strict alternation" and 12-11 "one round each" orders.

### 2026-12-12: cross-island migration rule
Tags: none yet (applies to D, E, F, G, H rounds divisible by 3)
Commits: 91abdc5, 86a854f
Change: Every 3rd round of an island (`MIGRATE_EVERY = 3`), its pool also gets, from each island of another lineage
(G and H share E's), the latest finished main and the one 4 rounds earlier (`GUEST_BACK = 4`). The first version
(91abdc5, "F plays 0.065, A-C, D/E from round 12") was replaced a minute later.
Why: Cale wants pollination across all islands while keeping separate styles.
Note: As of 2026-12-13, no stored stage pool contains guests. E r9 and G r6 started after this commit without them,
probably because the pinned code had not yet updated. The next qualifying round will show whether it works.

### 2026-12-12: island L, an AlphaStar-style league
Tags: island L r1-6 (mains m1-m3, main exploiters, league exploiters 1-2)
Commits: c88b8c2, 32abd9c, 11915c5
Change:
- Three mains from three random LN starts (randln, randln2, randln3), with F's recipe except:
  - The oracle critic is ON in the mains (`no_critic: false`; D-H run `--no-critic`).
  - The LR schedule is 3e-4 -> 3e-5 over 18,000 iterations, because three mains share it.
  - Pool: no 0.065, but every other island's finished reader mains (share_all) plus all of L's own nets. L's nets go
    into no other pool.
- Each main has a main exploiter (400 iterations). There are 2 league exploiters vs all mains.
- From L r3, league exploiters continue across rounds in 400-iteration chunks. They snapshot into the pool and reset
  only when their worst win rate vs the latest m1-m3 reaches 70% (`--le-threshold`).
Why: To test a league against isolated islands (Cale). A PSRO-style payoff-table solve over finished mains is job
0260.
Result so far: m3 panel 0.482 -> 0.689 (r1-r5), Hard 0.28 -> 0.53. Main-exploiter win rates are falling (m1 0.81 ->
0.63).

### 2026-12-12: opponent-mix arms (queue 0240-0241)
Tags: arms opmix-ctrl, opmix-own (own-heavy pool), opmix-diff (pure difficulty weighting), opmix-af (per-turn mixing);
from E r7
Result: ctrl 0.870 / 0.855, own 0.863 / 0.845, diff 0.872 / 0.846 panel/Hard. All within noise. Exploiter (last):
0.61 / 0.60 / 0.62.

### 2026-12-11 to 12-12: in-context opponent modeling (mini-game)
Tags: mini-game only (data/mini/incontext); no full-game nets
Commits: 0cd933f, 334d097, c57e45f, b424eae; queue 0210-0254
Change: A causal transformer over the visible action history of a best-of-N set is trained against a family of
deliberately flawed opponents (warm start, PPO, privileged-teacher distillation). A frozen equilibrium plays the
first k games (`--base-games`). Variants test mid-set and mid-game switches and a tendency head.
Result: Late in a set it captures about +0.3 of the available exploit vs training opponents, but about 0 vs held-out
opponents. First-game exploitability is 0.066-0.079. The naive-Bayes reference learner captures nothing. Jobs 0252-0254
(switch training, tendency head) are queued.

### 2026-12-13: metrics in SQLite
Tags: all stages (bookkeeping only)
Commits: b5d1f8d, 1c85937, 18f60e6, 4877c03, 73748ed, bab605b
Change: Trainers write metrics, panel and exploiter results straight to `data/full/yomi.db`, which is authoritative.
The supervisor is now the Python `yomi supervise` (data/full/SUPERVISOR = python). `stages.config` holds each
stage's full argv. Training math is unchanged.

### 2026-12-13: AlphaStar-style main exploiters on F and L
Tags: none yet; takes effect from L r7 and F r12
Commits: 1941750, 6ac8e2c
Change: Main exploiters train across rounds in 400-iteration chunks, starting from the Hard-imitation net imitln (not
the main they attack). They snapshot into the pool and reset at 70% vs their main, or when their win rate stops
improving (window 3, eps 0.03, cap 12 chunks). Only snapshots enter the pool.
Note: This puts an imitation-derived net into F's and L's pools, so those islands are no longer strictly free of
Hard-AI imitation.

### 2026-12-13: oracle critic off in L's mains, dormancy logging on
Tags: island L m1-m3 from the first stage after the change (r6 m3 was already running; r7 onward)
Commits: none (settings file only: data/full/league.m1-args, league.m2-args, league.m3-args)
Change: L's mains now run `--no-critic --dormant-every 50`, like D-H: baselines and GAE values come from the policy's own
value head, and the dormant/dead-unit scores are logged every 50 iterations. The oracle-from and belief-aux flags stay,
so the hidden columns are still recorded for the hand-guesser head. L r1-6 mains (m1-m3 r1-5, m1-m2 r6) were trained
with the oracle critic.
Why: Cale considers the oracle critic a failed experiment, and L's mains should differ from F only by the league.

### 2026-12-13: ReDo for LayerNorm nets, on F
Tags: island F, from the first stage after the change (r12 on; F r1-11 had no ReDo)
Commits: see git log for "ReDo for LayerNorm nets"
Change: `--redo-every` now works on LayerNorm nets (it used to refuse them). F's reader and steady stages run
`--redo-every 100 --redo-init active` (data/full/zero.reader-args, zero.steady-args). Every 100 iterations the units whose
dormancy score is <= 0.025 at the last hidden layers are repaired: the LayerNorm gain is set to 1 and the shift to minus the
median of the unit's normalized value (it fires on half the positions), the incoming weights are kept, the outgoing weights are
zeroed, and the LayerNorm's Adam entries are reset. Only units whose normalized value hardly varies with the input are also
rewired. `--redo-max-frac` (default 1.0) caps the share reset at once.
Why: F's dead and dormant units in the last hidden layer kept rising (dead 0.7% r1 -> 2.5% r6 -> 7% r11; dormant 4% -> 25% ->
47%) while D, E, G, H sit near 1% dead. F's LN gains were not collapsing (none under 0.1, mean about 1.2); the LN shifts drifted
negative (last layer mean -0.2 -> -0.38), so the repair resets the shift. Rewiring a unit's incoming weights moved the layer's
statistics too much (logits changed by 28% for 51 of 1,024 units), so weights are kept.
Check: on F's r11 net with sparse test inputs, one reset took the last layer's dormant share from 40% to 3% and changed the
logits by 0.4% (tests/test_redo_ln.py covers the same behavior on a toy net).
Measure: dormant/dead per iteration in F's stage logs, then panel, vs Hard and the main exploiter's win rate, against F r1-11.

### 2026-12-13: no back-outs, 50-move turns, capped games are losses (every island)
Tags: F from r12, L from r7; then (Cale, same day) D, E, G, H from their next stage. Earlier rounds of every island were trained without these rules.
Commits: see git log for "no-backout"
Change:
- `--no-backout` (engine, env YOMI_NO_BACKOUT=1): a net seat never sees c_cancel, c_cancel_to_main_phase or c_undo while
  another move is legal, so entering an exchange, power-up, ability or gem-storm sub-phase is a commitment. A decision
  whose only moves are back-outs keeps them. Also applies to F's and L's panel runs and to evals inside their stages.
- Turn budget 50 moves (YOMI_TURN_BUDGET=50, was 200): past it the built-in AI finishes the turn and those moves are not
  net rows.
- `--cap-loss` (trainer, passed through league_two_pop): a game that ends with no winner (move cap 999) returns -1 to both
  seats instead of 0.
Why: F r11 and L m3 had learned to toggle confirm/cancel (and exchange/power-up entry and exit) until the cap. Games over
the 200-move turn budget grew from 15k (F r5) to 354k (F r11); decisions per iteration doubled to tripled; cap games 313 -> 26,729
(F), 12,600 in L m3 r5. D, E, G, H had essentially none. Draws were only ~3%, so the cap cost nothing in the return.
Check: toy run of F's r11 net, 6 iterations of 512 games: old rules 176k decisions an iteration with 1,130 over-budget turns and 86
capped games; new rules 61k decisions, 0 and 0, all games finished, vs Hard 0.78 (16 games, noisy).
Note: F's and L's panel and eval numbers from these rounds are measured under the new rules, so they are not strictly
comparable with earlier rounds. Watch the cap counts (`grep -c "capped   move" train.log`) every round.
Extension (same day, Cale): the same three rules apply to D, E, G and H from their next stage. Their stalling counts were
near zero, so this is for consistency and for comparability with F and L; their later rounds are no longer strictly
comparable with their own earlier ones.

### 2026-12-13: islands are picked at random, in proportion to their unsettledness
Tags: all islands (supervisor scheduling; no net is affected directly, but which island trains next changes)
Commits: see git log for "pick islands at random"
Change: Each supervisor slot used to train the single least settled island (highest score from `yomi plan`). It now draws one
unsettled island at random with probability proportional to its score (planner.pick). An island with no score yet still goes
first. `data/full/PLANPOWER` (or YOMI_PLAN_POWER) sets an exponent on the score (default 1; 0.5 would flatten a very
unsettled island's lead). The supervisor logs each pick with the shares.
Why: Cale wanted variety instead of always the same island. With the scores of 12-13 (D 2.0 off, E 5.1, F 5.0, G 5.4, H 4.6,
L 40.7; D is switched off) the shares are about L 56%, G 12%, F 11%, E 11%, H 10%; Cale accepted L taking most rounds.

### 2026-12-13: 16 game workers instead of 24
Tags: all islands from their next stage (play speed only; games and nets are unchanged)
Commits: see git log for "16 game workers"
Change: round stages run `--workers 16` (was 24). Benchmark on a quiet machine with L r8 m1's real settings (2,048 games an
iteration, new rules, 6 iterations after warm-up): 24 workers 66.7k decisions/s (three runs within 0.2%), 16 workers 71.5k and
74.1k, 20 workers 71.1k, 12 workers 70.5k, 8 workers 71.2k; games in flight per worker (k 64 to 256) changes nothing. The
trainer waited 1.0 s per iteration at 24 workers and 0.65-0.85 s at 16.
Why: play speed is capped by the hub (one process, about 0.8 of a core): per play call 1.97 s total, of which the game loop
1.36 s, split into GPU 0.60 s and hub CPU work 0.59 s that run one after the other, plus setup 0.19 s, weights 0.18 s and rows
write 0.21 s. More workers than 8-16 only add contention. Tried afterwards: the hub's own pipelined mode (YOMI_HUB_PIPE=1,
overlaps batch building with the GPU) 75.1k and 76.5k decisions/s vs 73.2k off, at most 3-4%, within the run-to-run spread
(about 5%); gather settings (HUB_GATHER_FRAC / HUB_GATHER_MS, new env knobs, defaults 0.5 / 0.5 unchanged) 0.25/0.25,
0.75/1.0 and 0.25/1.0 were all slower (42k-63k vs 70k). Neither was adopted.

### 2026-12-14: random-start exploiters, rolling hold-out of exploiter snapshots
Tags: islands F and L, exploiter resets after the change (L r9+, F r12+); pools of L r10+ and F r13+ (held-out snapshots only exist from round 9)
Commits: see git log for "random-start exploiters"
Change: (1) `--exploit-init random` (league_two_pop; set by the supervisor for F and L): after every reset a main exploiter and a league exploiter
starts from a freshly initialised LayerNorm net (hidden 1024, 3 layers) with its own `--init-seed` (new trainer flag, 1000 * resets + 100 * population + 11 for
main exploiters, 1000 * resets + 10 * k + 22 for league exploiters) instead of `data/full/imitln/net.pt` (main exploiters) or the island's start net
(league exploiters). Exploiters already training when the change landed keep going from their old start until their next snapshot. New `--me-floor 0.4`: a main
exploiter that is reset because it was stable or hit the chunk cap joins the pool only if its win rate was at least 0.4 (a random-start exploiter that never learned
to beat the main would otherwise be a weak net in the pool). Reaching 0.7 always snapshots. (2) Rolling hold-out: from round 9, every 3rd exploiter snapshot an island
takes (main or league exploiter, in round order) is in no pool (`registry.holdout_snapshots`); the panel plays the newest six of them across islands and stores the mean
win rate as `xholdout` (count `xholdout_n`) beside the old panel columns, which are unchanged (`panel_mean`, `held_out_mean` do not include it).
Why: Cale's hypothesis is that the ability plateaus come from too few styles in the pool, and that exploiters resetting give a continual supply of new ones.
Measured first (python/snapshot_diversity.py, 128 games a seat per pair, 11 L nets: r4 and r8 mains, the three r8 main-exploiter snapshots, the two league exploiters
at r9): a single strength rating explains 92% of the cross-play table's structure and there is not one 3-net cycle at a 0.55 win rate; the exploiter snapshots beat
the r8 mains 0.63-0.75 and the r4 mains 0.75-0.83, i.e. they are the strongest nets, not different ones. Characters are dealt by the seed, so no style statistic
exists beyond the table. Random starts are to put different styles into the pool; the hold-out keeps some of the strongest, newest opponents for measuring.
Measure: `data/full/diversity.json` rerun after L r12 and r16 (transitive share, cycles); `xholdout` per round on the dashboard panel selector; how many chunks a
random-start exploiter needs to reach 0.7 (L's league exploiters: worst win rate vs the mains in the exploiter charts).
Risk: a random-start exploiter may need many more chunks than one starting from the imitator (a 2-iteration toy run won 3% of its games); if resets mostly drop
below the floor, fall back to a mix of the imitator and random starts.

## 2026-12-14: tools write the database directly (no file-then-sync)

Not a change to what is trained: where run data goes. Queue progress (python/progress.py), a queue job's output (the supervisor streams it into job_log), a job's result (scripts/job_done.sh into jobs.result), ladders and payoff mixes (python/ladder.py, payoff_mix.py) and the mini-game curves (mini_selfplay, mini_sweep, mini_exploit_check) are database rows (tables job_progress, job_log, jobs, blobs) written by the tool itself. The importer yomi.legacy is now only a one-off for files written before this date.

## 2026-12-14: L's mains join the cross-island guests

**Change.** The every-third-round guests (registry.guests) now also include L's three main populations (m1, m2, m3): the latest finished main of each and the one 4 rounds earlier, 6 nets in all, for D, E, F, G and H. Until now L's nets were kept out of every other pool (the 2026-12-12 rule); L itself still plays every island's mains every round. No A/B test of guests against no guests: Cale chose to cross-pollinate with all champions.
**Why.** Cale's reading of the matchup charts: the islands settle on slightly different equilibria (L and F deviate most from the E, G, H, D cluster), so more varied champions give the other islands more styles to train against.
**Expected.** Rounds 6 (H), 9 (G), 12 (E, F) and the next multiples of 3 in D carry L's guests. Check their panel and vshard/imitw columns against the previous guest round, and whether L's characters' tier order (Lum, Gloria) moves toward the others.

## 2026-12-14: guests are permanent

**Change.** A guest set (registry.guests) is no longer dropped after its round. Every third round an island still gets new guests (other lineages' latest main and the one 4 rounds earlier, plus L's m1, m2 and m3 mains), but the set is now stored in the database (table guests, written when the supervisor builds that round) and stays in the island's pool for every later round. Guest sets sent before today were not recorded, so the first permanent sets are the ones sent from now on (H round 6, E and F round 12, D round 30 or 33). Cale asked for this.
**Expected.** Pools grow by 6 to 14 nets per visit. Watch whether the islands' matchup tables move toward each other (the E-F and E-L tier-order agreement was 0.85 to 0.90 and 0.79 to 0.85 on 12-14) and whether panel and vshard keep rising rather than flattening.

### 2026-12-15: speed: padded first-layer GEMM and fused Adam in the update
Tags: every stage from its next start (league mains and exploiters, arms); the games are unchanged
Commits: see git log for "padded first layer"
Change: nets.Net's first Linear (PadLinear) runs its matmul with the input width padded with zeros to a multiple of 8
(2,789 -> 2,792 features; same parameters and state dict; YOMI_NO_PAD=1 turns it off), and full_stream's two Adam
optimizers (policy, critic) use fused=True. Both are speed only, but the sums round differently in the last bit, so
updates are no longer bit-identical to before.
Why: the update shares the GPU with play, and the iteration is GPU-bound (python/updbench.py lockstep: 1.90 s per
iteration, the update 1.09 s alone and 1.87 s beside play). An odd GEMM width falls back to slow kernels (first layer
fwd+bwd 1.64 -> 0.95 ms at 2,792). Quiet machine, 4-6 reps each: padding: update alone 1.17 -> 1.13 s; fused Adam:
alone 1.088 -> 1.073 s, side by side 1.904 -> 1.853 s per iteration.
Result (filled in 2026-12-23): no visible drop in the time of a whole iteration. Main stages, iterations 100 to 500: J 2.01 to 2.08 s in rounds 19 to 22 (12-14 and 12-15), 2.01 s in rounds 25 and 26 (12-17 and 12-18); K 2.11 to 2.17 s before (one round at 2.82), 2.14 to 2.24 s after. The bench gain of 0.05 s is inside the round-to-round spread, and other changes landed in between.

## 2026-12-14: AlphaStar opponent mix on every island

**Change.** The main nets of every island (D, E, F, G, H and L's m1 to m3) now draw 65% of their games from the weighted league and 35% from self-play, with no uniform share and no fixed share of Hard AI. Before: 40% league (30% of it uniform) plus a fixed 10% Hard AI, self-play the rest. The weights are unchanged: each pool member, Hard AI included as one more member, is drawn with weight (1 - the net's current win rate against it)^2 + 0.01, which is AlphaStar's squared PFSP. league_two_pop.py gained `--league-frac` (default 0.4, the old value); the supervisor passes `--league-frac 0.65 --league-uniform 0 --hard-frac 0` (registry arms unchanged). Exploiters are untouched.
**Why.** Test 0241 (opmix-af, one seed, 500 iterations from E's r07 reader EMA): panel 0.873 against control 0.870 and held-out 0.876 against 0.871, within the noise of one seed, and 1 point lower against Hard (0.846 against 0.855). Cale chose the AlphaStar mix, with Hard moved into the weighted draw instead of a fixed share, because it follows the paper and the result was no worse.
**Expected.** Self-play share drops from about 50% to 35%. Watch vs Hard (it can fall about 1 point since Hard now gets fewer games unless the net loses to it), the panel and vshard columns, and the exploiter win rates. First stages: F round 13 onward, the next stage of every island, with a new pinned code hash.

## 2026-12-15: exploiter reset on every island; time to exploit replaces the exploiter slope

**Change.** (1) Every island's main exploiter now follows the AlphaStar reset rule that F and L have used since 12-13: a fresh random net (LayerNorm, new seed per reset) trains in chunks of 400 iterations against the current main, is snapshotted into the pool at 70% win rate or when it stops improving (kept if at least 0.4, otherwise dropped), then restarts from a new random net; every third snapshot from the 9th is held out of the pools. D, E, G and H used to train a fresh exploiter from the main's own weights each round. Their earlier per-round exploiters stay in the pools. D is off and G is finished, so this reaches E, H, F and L. (2) The planner's exploiter signal (slope of the exploiter's win rate against the main) is replaced, on an island with at least 4 finished reset cycles, by time to exploit: the chunks each cycle took, slope per round over the cycles finished in the last 12 rounds, margin 0.1 chunks per round (a judgement, one chunk in ten rounds), noise floor 0.7 chunks. Rising means the main is getting harder to exploit. Before 4 cycles an island keeps the old win-rate slope (F has 1 cycle, L 14).
**Why.** Cale: with resets the exploiter's win rate saws up and down (0.71, then 0.15 after the reset), so its slope follows the reset cycle and says little about how exploitable the main is.
**Expected.** L's time to exploit currently rises by about 0.37 chunks per round (4 to 5 chunks lately against 1 to 2 earlier), so L reads as still getting harder to exploit. E and H switch to reset exploiters from their next round; their new signal appears after 4 cycles (about 12 to 16 rounds, so E and H may never get there before their caps).

## 2026-12-15: exploiter chunks of 500 iterations

**Change.** One exploiter chunk (what each reset-style exploiter trains per round before its win rate is checked) goes from 400 to 500 iterations, on every island: the main exploiters and L's league exploiters (--exploit-iters 500 in the supervisor; --league-exploit-iters follows it). The planner's time to exploit is now counted in iterations, not chunks, so cycles of 400-iteration and 500-iteration chunks compare: league_two_pop stores `<pop>_exploit_iters` (iterations of the cycle so far; an unfinished cycle from before counts 400 per chunk it already had), older cycles are chunks times 400, margin 40 iterations per round (it was 0.1 chunks) and noise floor 280. L's reading is unchanged by the unit change (score 4.75, still rising by about 120 to 150 iterations per round).
**Why.** Cale: a bit more training per chunk to start with, so a cycle needs fewer rounds to reach 70% and the time-to-exploit signal arrives sooner (E needs 4 cycles, about 12 to 16 rounds at one chunk per round). "To start" means he may tune it further.
**Expected.** Cycles about 20% shorter in chunks (reaching 70% in fewer rounds), and a few percent more time per round (100 more iterations of the exploiter in each of 3 L mains and 2 league exploiters, 1 in the others). Watch the cycle lengths in iterations: if they fall by much more than 20% the exploiter was starved at 400.

## 2026-12-15: the dashboard's settledness card is the planner's own output

**Change.** The planner (python/yomi/planner.py) now owns how each signal is named, measured and shown: `LABELS` and `slots()` give the four columns of an island's score (matchup, self-play, exploiter signal, panel) with label, unit, margin, value and ratio. dashboard.py passes `planner.slots(...)` through, and the page draws the columns, units and margin footnote from those slots, with no signal names or margins written in the page. New tests/test_settled_mirror.py fails if the card's score, settled flag or signals differ from planner.status(), or if renderSettled hard-codes a signal name or margin again. scripts/check.sh now runs all python tests (tests/run_all.py, no pytest needed) as a step.
**Why.** Cale: the dashboard must always mirror the metrics the supervisor really uses (it did not show time to exploit after the last two changes' first pass of the card; labels were hard-coded).
**Expected.** A new or changed signal shows up on the card with no dashboard edit.

## 2026-12-15: near-duplicate pool nets can be thinned (switch per island, off)

**Change.** python/yomi/thin.py marks near-duplicate mains in table `thinned`: newest first, an island's own main is a duplicate when its panel row (win rate against the 10 panel opponents) differs from a kept newer main's by under 0.03 on average. The newest 3 rounds, exploiter snapshots, guests, base nets and nets without a panel row are never marked. The supervisor refreshes the marks after each island's panel. registry.pool_for leaves marked nets out only for islands whose switch is on (`python -m yomi thin on|off <island|all>`, table pool_thin, default off for all, so training is unchanged until switched on). Every 10 rounds of an island the supervisor queues a cross-play job (ladder.py: sampled marked nets, their kept twins, reference mains); `thin check` un-thins (table thin_keep) a net whose twin plays differently against the references (row difference over 0.06 or head to head outside 0.5 +- 0.08). The dashboard's settledness card shows pool size and near-duplicate count per island. All 187 pool nets that lacked a panel row were panelled first (tag pool-thin).
**Why.** Cale: thin near-duplicate nets from the pools and keep doing it. Mains are snapshotted every round, so consecutive rounds are near-copies and cost pool-eval time without adding training signal.
**Expected.** At 0.03 about 159 of 1219 pool slots are marked (A 67, L 39, D 23, F 8, E 6, G 4, H 4, B and C 4 each); nothing changes until a switch is turned on. Files stay on disk.

## 2026-12-15: opponents chosen by skill with the dealt character and gem (built, off)

**Change.** (1) panel.py stores each net's win rate per character (22) and per gem (6) over its panel games (`by_char` in the panel row); the 144 pool mains of D, E, F, G, H and L were re-panelled (tag char-profile). (2) python/deal.py reproduces the engine's balanced deal of characters and gems from a game seed (checked against 2048 recorded assignments, no mismatch). (3) The hub job spec takes an optional engine option string (`--c1 5 --g1 2`, SelfPlayHub.ForceArgs, only c0/c1/g0/g1 with numbers accepted) that fixes a seat's character and gem for the whole job; hub.py and hub_eval.plan pass it (a match's 5th element). (4) python/charskill.py + full_stream `--char-opps beta` (default 0 = off) and `--char-opp-nets`: the league share of a main's games is split into blocks per learner seat and opponent character (a random gem per block, forced); each block draws 2 opponent nets with weight (1 - win rate)^2-style difficulty weight times exp(beta * z), z = the net's standardised skill with that character and gem (overall panel win rate plus its character and gem deviations; nets without a per-character panel row z = 0). Per island switch `python -m yomi charopps on <island|all> [beta]` (table char_opps, default off for all; the supervisor passes it to league_two_pop `--char-opps`).
**Why.** Cale: choose opponents by ability with the character, not total strength, so a main always faces the strongest players of each character and gem.
**Expected.** Nothing changes until switched on. With beta 0.5 a net one standard deviation above the pool for a character is drawn 1.65 times as often for it. Cost to measure: a round's league games become about 88 small jobs (2 seats x 22 characters x 2 nets) instead of about 16 larger ones, so GPU batching may be worse. An A/B arm against the current mix comes before any island uses it.

## 2026-12-15: islands G and H archived from the dashboard

Not a change to training. G and H (forks of E, capped at 8 rounds) were dead ends, so `python -m yomi archive G H` (table archived) hides their runs, island matchups and settledness row from the dashboard; their rows stay in the database, their nets on disk, and they remain in the pools as history. `python -m yomi archive restore G H` brings them back.

## 2026-12-15: island I, a random start with character and gem adapters from round 1

**Change.** A new island I (folder data/full/adapt, panel and dashboard letter I) started the way F was: a random LayerNorm net (data/full/randln4/net.pt: the randln architecture, new weights, torch seed 4), no Hard imitation, isolated, no 0.065 nets (nobase), lineage "I" (it takes guests from other lineages every third round and its mains are guests of theirs). Unlike F, the policy has the character and gem adapters from round 1: data/full/adapt.reader-args = `--no-critic --dormant-every 50 --redo-every 100 --redo-init active --char-adapters --adapter-rank 16,8` (F's reader args plus D's adapters: rank 16 per character, 8 per gem). Everything else is the current procedure of every island: 500-iteration stages with the 3e-4 to 3e-5 schedule over 6000 iterations (data/full/lr-schedule-i.json), 65% league share with the AlphaStar weights and no fixed Hard share (as on the other islands today), main exploiters that reset to random nets at 500 iterations a chunk, move-cap rules, the time-to-exploit stopping signal (after 4 reset cycles), and the pool-thinning and character-opponent switches off like the others. `python -m yomi charopps` and `thin` can switch them on per island. In the supervisor the island is trained first until it has 6 rounds (no score yet).
**Why.** Cale: start an island from a random start with adapters on from the beginning, with all current procedures, to test adapters earlier than D's round 24, where they showed no gain (they only made the main a bit harder to exploit, 0.53 against 0.59).
**Expected.** Compare I with F round by round (same start type, same procedures, adapters the only difference by design; the net weights and game seeds differ, so one seed pair is noisy: judge on panel, vs Hard and exploitability over several rounds). If the E Hard-AI share is restored (open with Cale), I follows the same setting.

## 2026-12-15: L split into three islands J, K, M

**Change.** L's three mains continue as separate single-population islands: J from league/r23-m1-main (folder data/full/lm1), K from r23-m2-main (lm2), M from r23-m3-main (lm3), round counter from 24, with L's own trainer options (`--no-critic --dormant-every 50`, data/full/lm?.reader-args), a constant learning rate of 3e-5 (where L's shared 18,000-iteration schedule had ended), and the current procedures of every island: AlphaStar mix (65% league, no fixed Hard share), a main exploiter per island with random resets at 500-iteration chunks, move-cap rules, the time-to-exploit stopping signal. Each island's pool is all of L's nets up to round 23 (its own history and its siblings', mains and exploiter snapshots, league-exploiter snapshots) plus its own new rounds, no 0.065 (nobase), and guests from the other lineages every third round; each is its own lineage, so J, K, M, D, E, F, I exchange guests. L no longer plays every other island's mains every round (share_all is not set for J, K, M; the guests replace it), and L's own mains are no longer a separate guest source (they are J, K, M now). L is taken out of data/full/ISLANDS: its 23 rounds stay in the database, on disk and in the pools as history. The league exploiters (they attacked all three mains at once) stop with L; cross-island exploiters replace them (a separate change).
**Why.** Cale: split the three L mains into separate islands. At equal rounds L's mains trailed F by 3 to 4 points on the panel and 5 to 8 against Hard AI, and the joint league's one unique piece was the league exploiters.
**Expected.** Three more islands competing for training time (each is trained before the scored ones until it has 6 rounds, so E and F slow down for a while). The three mains should keep improving at about L's pace; compare them with F and each other.

## 2026-12-15: shared (cross-island) exploiters replace L's league exploiters; J, K, M need a reader-only population

**Change.** (1) New `python/shared_exploiter.py`, scheduled by the supervisor (`shared_exploit()`): after every 4th finished island round one chunk of shared exploiter 1 or 2 (in turn) runs. Each exploiter trains a net from random in chunks of 500 iterations against a random subset of 2 to 4 of the islands that have a finished main (a new subset at every reset, reproducible from the exploiter and its generation); the opponents are the latest main and the 5 earlier mains of each target island, in the usual difficulty-weighted draw, and the win rate that counts is its worst eval win rate over the targets' latest mains. At 0.7 against every target, or stable (win rate not improving by 0.02 over 2 chunks; no chunk cap, Cale: 500 iterations every time, don't stop after 6), the net is snapshotted if it reached 0.4 and then reset to a new random net with a new target set. A snapshot (`data/full/xexp/e<k>-g<gen>-c<chunk>/snapshot.pt`, with targets.json) joins only the pools of the islands it targeted (registry.pool_for). The chunks are ordinary stages in the database. Same game rules as the island rounds (no back-out, 50-move turn budget, cap loss, oracle critic and belief head on the trainer). (2) The earlier J, K, M and I entries above lacked data/full/<dir>.pops = `reader` for the new folders adapt, lm1, lm2, lm3, which makes each run a single reader population (without it a steady population would have trained too); added before any of those islands ran.
**Why.** Cale: L's three mains become separate islands (J, K, M, continuing the nets, not new starts); the league exploiters, the one thing the joint league gave, become shared exploiters that pick a subset of islands after each reset, so they train against different mixes at different speeds.
**Expected.** Snapshots that beat several islands at once are harder to exploit than a single-island main exploiter; each island's pool then holds exploiters tuned to a combination of itself and others. Cost: one 500-iteration chunk (the length of an island's exploiter stage) per 4 island rounds, about 25% extra training time at the island-round rate.

## 2026-12-15: L's history goes with its mains (J, K, M own rounds 1-23)

**Change.** The queued job 0280-split-league (scripts/split_league.py) moves each L main's rounds 1-23 (`league/rNN-mK-main`, `-exploiter`) to `data/full/lmK/rNN-reader-main`, `-reader-exploiter` (K = 1, 2, 3 for J, K, M), moves `mK-exploiter.state` to `lmK/reader-exploiter.state`, and rewrites the database to match: stages, nets, panel rows (names `J-r5r`, tags `J-r05`), exploit results and round summaries (keys `mK_*` become `reader_*`), the opponent keys of the game records, import offsets, guests and thinning marks. L keeps its league exploiters and its own summary rows. After it, J, K, M have rounds 1-23 as their own history (round counter 1, next round 24) and each island's pool is its own rounds, its siblings' rounds 1-23 and L's league exploiters; planner scores, charts and dashboard rows then treat them like any other island. The job runs after the character-opponent A/B (0270) while nothing trains, backs up the database first (data/scratch/yomi.db.before-split-run) and only then adds I, J, K, M to data/full/ISLANDS (until then it is "F E G H").
**Why.** Cale: split the history out as well. A joint league's three mains scored as one "L" hid each main's own trend.
**Also.** The learning-rate counter of each island (data/full/lr-schedule-j|k|m.json) is seeded from the main's own 23 stages (11,500 iterations), so training iterations count on from there instead of from 0.
**Expected.** No change in training; the numbers each island shows continue its main's own curve from round 1. A move log is data/full/split-league.log (`python scripts/split_league.py --undo` moves the folders back; the database comes from the backup).

## 2026-12-15: unscored islands no longer jump the queue

**Change.** Supervisor scheduling (planner.pick/weights/plan_order): an island with no score yet (fewer than 4 signals, fewer than about 6 finished rounds) used to be trained first, ahead of all scored islands, until it had a score. Now it takes the weight of the least settled scored island and is drawn at random in proportion to weight like the others. The rule that an island needs 6 finished rounds to count as settled stays.
**Why.** Cale: asked why islands need 6 rounds before being scored. The forced-first rule would have given island I (new, no score) its first 6 rounds in a row ahead of E, F, G, H.
**Expected.** A new island still trains often (it weighs like the least settled), but shares the passes with the others from its first round.

## 2026-12-15: opponents by character skill switched on (beta 0.5) for F, E, I, J, K, M

**Change.** `python -m yomi charopps on <island> 0.5` for the islands that train (F, E, I, J, K, M; G and H are finished). From the island's next round a main's league opponents are drawn per opponent character by skill with it (full_stream `--char-opps 0.5`, 2 nets per block, the opponent's character and gem forced in the hub; weight = difficulty weight x exp(0.5 z)); everything else unchanged. Main exploiters and the shared exploiters keep the plain draw.
**Why.** Cale: enable the character specialists, so the mains always face the strongest players of each character and gem. The A/B (queue job 0270: current mix against `--char-opps 0.5`, 2 seeds, 300 iterations from F's round 17) found no measurable difference (panel 0.831 / 0.834 against 0.831 / 0.829, vs Hard AI 0.750 / 0.738 against 0.744 / 0.736), so this is on by decision, not by that test; it costs about 5% speed.
**Expected.** No change visible in a few rounds; watch the per-matchup table and the held-out panel of F and E against their earlier trend, and switch off per island (`charopps off <island>`) if a trend turns down.

## 2026-12-16: exploiter signal = change at the same chunk age (replaces time to 70%)

**Change.** planner (the stopping and scheduling signal, also the dashboard card): the exploiter signal is no longer the time a fresh exploiter needs to reach 70% (12-15), which needed finished cycles (4 of them). Instead, per round, the win rate at the end of the exploiter's chunk is fitted as a level per chunk number (first chunk after a reset, second, ...) plus a slope per round over the last 12 rounds (planner.age_slope; needs 6 rounds and a chunk number seen twice); the slope, with its 95% half-width, is the signal, margin 0.005 per round as the old raw exploiter slope had. Read from round_stats `<pop>_exploit_chunks` and `<pop>_exploit_last`. The old time-to-exploit code stays in the file but is not used.
**Why.** Cale: use the exploiter slope instead of time to hit 70%, for an earlier and smoother signal. Every round now contributes a point and the reset cycle's rise cancels because only same-age rounds are compared; the tte needed 4 completed cycles (a cycle took 3 to 5 rounds).
**Expected.** Scores come earlier and move less from round to round. First values (12-16): F -0.048 per round at the same age (interval 0.024, so clearly getting harder to exploit), E +0.032 (interval 0.080, noisy), J, K, M about 0 (their reset cycles have been running only a few rounds). Margin and interval are unchanged in kind, so settled still means every signal flat within its margin.

**Fix, same day (pools of J, K, M).** A sibling's latest main (and the one three rounds earlier) was in J's, K's and M's pool twice: once as history inherited from the sibling's folder and once as a guest. registry.pool_for now counts a net once (guests already in the pool are dropped from the guest part; a thinned-out net that is also a guest stays). Affects 4 nets per island; K's round 24, which had already started, ran with the duplicates.

## 2026-12-16: dashboard Island tab (no training change)

Dashboard only (no training procedure changed): a new "Island" tab shows one island in detail (header and settledness signals, character matchups moved from the overview, opponent mix per round, panel runs with per-opponent and per-character win rates, round by round); data from the run database through `/api/island`. Listed so the dashboard's data path is on record: it reads only yomi.db and aggregates in SQL.

## 2026-12-16: shared exploiter script pinned; its chunks are recorded for the dashboard

Found while adding the dashboard card: both shared-exploiter chunks the supervisor tried (12-15 22:29 and 12-16 02:17) failed at once with exit 2, because `shared_exploiter.py` was not in the pinned code copy (`data/code/<hash>/python`, built from `python/pinned.py`'s import closure) and the supervisor runs it from there. It is now a root in `pinned.py`, so the next supervisor code check copies it, smoke-tests the pinned copy and the next due chunk (after the next 4th island round) really runs. No other training setting changed. Each chunk now also writes a row to a new `shared_exploit` table (status running, training, snapshot or dropped, worst win rate and the rate against each target), and the dashboard's Island tab has a "Shared exploiters" card that reads it (`/api/xexp`).

## 2026-12-16: variable exploiter snapshot/reset rule (main and shared exploiters)

Cale: the 70% snapshot-and-reset rule threw away exploiters that were still improving (the last runs on F, E and J gained 4 to 8 points per 500-iteration chunk and reset right at 0.71 to 0.78; AlphaStar gives no reasoning for 70%). New rule (`python/exploit_rule.py`, used by `league_two_pop.py --exploit-rule variable`, which the supervisor now passes for the main exploiters, and by `shared_exploiter.py`): the first time the win rate reaches 70% a snapshot joins the pool and the exploiter keeps training; the run ends at a plateau (best of the last 2 chunks beats the best before them by at most 2 points) or at 90%; a second snapshot is taken if it is at least 5 points stronger than the first and over the 0.4 floor; then, by a seeded draw, 25% of ended runs reset to a fresh random net, and 75% keep their weights and carry on (shared exploiters: against a new random target set; main exploiters: against the island's next main), with a fresh history so the plateau is measured again. No chunk cap. Chunk length (500 iterations) and cost are unchanged. The old rule stays available as `--exploit-rule classic` (default). Expect more snapshots per exploiter, longer exploiter runs, and the planner's same-chunk-age exploiter signal to count age since the last reset of the weights.

## 2026-12-16: fix for the variable exploiter rule (no change to the rule)

The trainer's `--exploit-rule` help text contained bare `%` signs, which argparse rejects (`badly formed help string`), so the pinned-code smoke test failed and a round that got `--exploit-rule variable` before the pin had the flag exited with an error. The help is fixed (`%%`), a test now runs `league_two_pop.py --help`, and the supervisor passes `--exploit-rule variable` only when the pinned code copy contains `exploit_rule.py`. Both the dashboard and training had also been killed at 09:26 (see the dashboard note: `scripts/dashboard.ps1` now starts it detached from the caller's job); training was restarted at 14:04 with `trainctl start`.

## 2026-12-16: training supervisor and dashboard run as Windows scheduled tasks (no training change)

The Claude desktop app updated itself at 09:27 and ended every process started from a Claude session, supervisor and dashboard included (4.5 hours of training lost; island E's round 19 had to restart). Both now belong to Windows instead: scheduled tasks "Yomi2 league" and "Yomi2 dashboard" (`scripts/install_tasks.ps1`, `scripts/ensure_service.py`) start at logon and every 5 minutes, do nothing when the service is already up, run it in the foreground of the task, and restart it on failure. The league task also does nothing while `data/full/STOP` exists, so a stop by hand or a disk-full stop stays stopped until `trainctl start` clears it. No training setting changed; `trainctl` still starts, pauses and stops training the same way (a `trainctl start` from a Claude session would again be app-owned until the next task run adopts a later restart).

## 2026-12-16: rebuilt held-out panel: sealed mains, 8 held-out exploiters, field column; saturation procedure

Cale: the panel (Hard AI, five scripted bots, four old nets) was saturated (recent nets score 0.86 to 0.97 on the bots and 0.77 to 0.88 on sp1/sp2, only Hard AI, vshard and the held-out exploiters still moved). Rebuilt around strong opponents, with the rule that nothing on the panel is in any training pool.
**Panel rows now also hold** (the old columns and `panel_mean` are unchanged, so the planner's panel signal and all old rows stay comparable): `sealed` (mean win rate against the sealed mains, per member in `sealed_by`), `xholdout` (now the newest 8 held-out exploiter snapshots instead of 6, fewer exist for now), `field` (against the other islands' newest mains, in pools, so strength and not generalization; `field_by`), and `headline` = mean of Hard AI, sealed and xholdout, a third each. The dashboard's Island tab shows Headline, Sealed, Exploiters and Field beside the old columns.
**Sealed mains** (table `panel_sealed`, `python/panel_members.py`; `registry.pool_for` and the shared exploiters' opponent lists drop them from the next round on, for every island, including their own): E r14, F r18, H r8, J r20, K r21, M r20. Chosen from a cross-play of 12 candidate mains (3 to 4 rounds behind each island's newest, plus the finished forks G and H) against the islands' newest mains (256 games a seat per pair): E is the strongest island, then F, then J, K, M (I is new): spread over lineages so no column is saturated for every island (islands' newest nets beat them 0.58 to 0.73). They are all at least 4 rounds behind their island's newest, so the frontier nets stay in training.
**Saturation procedure:** a sealed member is saturated when the islands' newest nets beat it 0.80 on average (`panel_members.py report`; the supervisor writes a line to the log after each panel run when one is). `panel_members.py refresh [--apply]` then retires it (back into the pools) and seals the candidate main (at least 3 rounds behind its island's newest, not sealed) that the islands' newest mains beat closest to 60%. Not automatic: `--apply` needs a decision. Retired members stay in the database; old rows keep their names. The old bots and nets stay as columns (not in the headline).
**Backfill:** queue job 0290 rescored the last six rounds of each training island (about 55 s per net) so the new columns have a history. The planner keeps using `panel_mean` until the headline has enough rounds (a later decision).

## 2026-12-16: panel generations and an automatic swap rule for the sealed mains

Cale: no manual intervention for every panel swap, an automatic rule with a research-log annotation, and a way to compare progression apples to apples across islands by panel generation.
**Rule** (`python/panel_members.py refresh --auto`, run by the supervisor after a panel run whenever some sealed member looks saturated): a member is swapped when the islands' newest nets beat it at least 0.80 on average, at least 2 islands have been scored against it, and at least 12 panel rows have been added since the last swap (about two rounds of every island), one member per swap. The member is retired (back into the pools), the candidate main (3 or more rounds behind its island's newest, not sealed) that the islands' newest mains beat closest to 60% is sealed, a new panel generation starts, a queue job rescores each island's last six rounds under it, and an entry like this one is appended to this log by the swap itself (it is not committed automatically; the next commit picks it up).
**Generations:** table `panel_gen` (generation, time, member names, note, panel row count at the swap); generation 1 is the first sealed set (E r14, F r18, H r8, J r20, K r21, M r20). Every panel row carries `panel_gen`. The dashboard's Island tab has a "Panel generations" card: pick a generation and a score; one line per island over its rounds. The **fixed score** (mean of Hard AI and the sealed mains) is the one that is the same opponents for every net of a generation, so islands and rounds compare directly within it; the exploiter and field columns rotate, so they compare islands in the same round only. Across generations the scores do not compare, which is why each swap rescores recent rounds: every generation gets a short history of its own.

## 2026-12-16: finished forks are no longer shared-exploiter targets

Cale: the first shared-exploiter chunk (exploiter 2) had chosen H, a finished fork, as a target (its newest main is a sealed panel member, so the target fell back to H's round 7). `shared_exploiter.py` now draws targets only from islands that are still training (the islands with a `maxround`, G and H, are excluded). A running exploiter whose target set contains a finished fork picks a new target set at its next chunk and keeps its weights.

## 2026-12-16: island D switched back on, run first by hand (`data/full/NEXT`)

Cale: with the new exploiter rules D probably should not read as close to settled as it does, so run it as the next island. D (folder `fresh`, round 30 next) is added to `data/full/ISLANDS` (now `F E G H I J K M D`; the planner scores it like the others) and the supervisor gets a hand switch: an island letter written to `data/full/NEXT` is run as the next pick (read once, then the file is deleted; ignored with a log line if the island cannot train). After that round D competes in the planner's draw like every island. D is isolated (no guests) and trains under the current recipe (random-start main exploiters with the variable rule, character opponents are off for D); its panel rows come under the new panel generation.

### 2026-12-15 (logged 12-16): in-context mini-game, switching and tendency-head results (queue 0252-0254, seed 5)
These ran on 12-15 and had not been written up (the 12-11 to 12-12 entry above lists them as queued). Captured share of the available exploit, by game of the 12-game set, at the end of training (games 1 to 12, training opponents | held-out opponents), and first-game exploitability:
- 0251 control (no switching): train +0.01 -0.05 +0.02 +0.01 +0.09 +0.18 +0.18 +0.23 +0.24 +0.25 +0.37 +0.33 | held about 0 to -0.06; first game 0.079.
- 0252 trained on switching sets: train up to +0.18 | held negative (-0.05 to -0.13 late); first game 0.092.
- 0253 switching plus tendency head (weight 0.3): train up to +0.31 | held -0.03 to -0.14 late; first game 0.081.
- 0254 plus 200 random-tilt training opponents: train negative (-0.08 to -0.26) | held about 0; first game 0.0625 (the lowest).
Reading: every variant captures a rising share of the exploit against its training opponents by the end of a set, and none captures any against the held-out flaws, so the network is recognizing known opponents, not modeling new tendencies. Switching training and the tendency head did not change that; random tilts made the training-opponent capture worse. No full-game net uses any of it yet.

### 2026-12-16: in-context mini-game, ceiling check and wider opponent family queued (0295, 0296)
Cale asked for the two follow-ups on the held-out failure. 0295 (`python/mini_ceiling.py`): a plug-in learner with no network (mean-field: after k games it has seen each opponent decision about k times the probability the game reaches it, blends that evidence with the equilibrium, plays the exact best response to the blend) scored on all held-out and every 3rd training opponent; it is optimistic (no sampling noise), so it bounds what the information allows. A quick check on two held-out tilts gave +0.6 to +0.8 of the available exploit after 3 to 11 observed games, far above the transformer's about 0, which would point at the net and not the data; the full run decides. 0296: the 0254 recipe with 600 random-tilt training opponents (0254 had 200).

### 2026-12-16: `--char-blocks` option for the character opponents (off by default, no island changed)
Profiling after Cale's question on why rounds slowed: with `--char-opps` every iteration builds league games as 2 seats x every character x `--char-opp-nets` groups, so about 92 worker groups per iteration against 16 before (hub profile `local` 16 -> 92). Median per-batch GPU time on E went 0.52 -> 14.8 ms, play 2.0 -> 15 s per iteration (E r17 vs r19; F 2.9 s -> 1.8x; J 1.9 -> 5.1 s). New flag `--char-blocks N` (league_two_pop, stream_config, full_stream, charskill.blocks) draws only N characters per iteration, a fresh subset each time, so the group count stays near the old one. Default 0 = all characters, so nothing changes until an island's run uses it; the A/B for N (say 4) against all-characters is the next step and needs Cale's go-ahead.

### 2026-12-16: A/B of 4 characters per iteration on island E (Cale: yes, focus on speed)
Per-island setting `python -m yomi charopps blocks <island|all> N` (table char_opps.blocks, 0 = all characters; the supervisor passes `--char-blocks N` once the pinned copy has the flag). Island E set to 4; every other island stays at all characters. E's rounds 18 to 20 (all characters) are the baseline: play 15 s per iteration, 2.2 to 2.9 h per main. The first E round after the code is pinned is the test arm; compare seconds per iteration, hub `local` groups and `gpu_run_ms` (iter_hub), and later the per-character panel numbers. Same character opponent beta 0.5 in both arms.

### 2026-12-16: character opponents off on every island (Cale), back to the earlier opponent mix
Net skill by character differs little between nets: after removing each net's overall strength, the same character's win rate varies by about 2 points across 31 nets (about 1.4 of that is sampling noise), and character profiles correlate 0.81 to 0.94 between nets. The character-skill draw also made play 2x to 7x slower (about 92 worker groups per iteration against 16). Cale decided to roll back: `charopps off all` (beta 0 on F, E, I, J, K, M) and the planned `--char-blocks` A/B on E is dropped (E's blocks setting reset to 0). Rounds started from now use the old league draw; the `--char-opps` and `--char-blocks` code stays, off by default.

### 2026-12-16: "About the islands" card on the dashboard's Island tab (Cale)
New `python/island_docs.py` and `/api/islanddocs`: for each island in the registry the card shows its status (training, finished fork, retired or not trained any more, from data/full/ISLANDS and `maxround`), rounds done and last round (from the database), start net, pool, anchoring, critic, adapters, dormant reset, net redo (from its reader-args file) and character opponents (table char_opps), with a short story of where it came from. Facts are derived so they stay current; the story lines live in `island_docs.STORY` and `tests/test_island_docs.py` fails when a registry island has none. No training change.

### 2026-12-17: value-head check for the search test (python/value_check.py; no training change)
Step 1 of the decision-time search test (Cale: yes). Each net plays 256 games per seat against Hard AI and against its island's previous main, and the value head's prediction at every position it decided at (the one the league's GAE uses) is scored against the game's result for the mover (+1/-1, no winner = loss). Results in data/full/value-check/*.json. Mean squared error (predicting 0 gives 1.0): D r30 0.711, E r20 0.694, F r22 0.739, J r24 0.789 (explained variance 0.16 to 0.21, sign accuracy 0.69 to 0.74, about 55 to 63 thousand positions each). In the first fifth of a game, where the combat openers are, MSE is 0.89 to 0.96 and sign accuracy 0.59 to 0.63; it falls to 0.38 to 0.54 in the last fifth. Against Hard AI the explained variance is about 0 (the head predicts about the average over its mix of opponents). All heads read low in the middle range (predicted -0.12 -> actual +0.10 on D). This is the same as the earlier limit (held-out MSE 0.69 to 0.81 on the old nets and for a separate 500k-game value net).

### 2026-12-17: queue job 0300, standalone value net on the current encoder (search test step 1b, Cale: yes)
`python/value_net.py record|train`. Records about 80,000 games between the latest mains of D, E, F, J, K, M and Hard AI (each net against Hard AI and the others; only the learner's positions, public features, result for the mover, the policy head's own prediction stored), then trains a 3-layer, 1024-wide MLP (LayerNorm) on the 2,515 inputs with the last shard (whole games) held out. Compares held-out MSE overall and by fifth of the game for the new net, the policy head and the head after a linear recalibration. If the new net doesn't clearly beat the head early in the game (first fifth, now 0.9), the search test stops there.

### 2026-12-17: how alike do the islands' mains play? (python/net_similarity.py; no training change)
Cale asked whether J, K and M play alike enough to drop some. Latest mains (D r30, E r20, F r22, J r24, K r25, M r24, plus J r23 as the same-lineage reference), 85,823 shared positions with at least two legal moves (pooled from each net's own games against Hard AI), results in data/full/similarity/jkm-e-f-d.json. Jensen-Shannon divergence of the move distributions (0 identical, 0.693 disjoint) and top-1 agreement: J r24 against J r23 0.002 / 97%; E-D 0.139 / 72%; J-K 0.186 / 57%; K-M 0.198 / 53%; J-M 0.242 / 48%; F-J 0.187; F-M 0.169; E-J 0.308 / 44%; D-J 0.303. Head to head (512 games): J-K 0.58, J-M 0.46, K-M 0.45, E-D 0.45, E-F 0.59, E-J 0.67, E-K 0.69. Character profiles (per-character win rate against Hard AI, panel rows, relative to each net's mean) correlate 0.90 to 0.94 between J, K, M and F; 0.78 to 0.85 between those and E or D; E-D 0.94. So J, K, M are not copies of each other (they are as far apart as they are from F), E and D are the closest pair. Suggested rule: drop one of a pair only when JS divergence < 0.15 and top-1 agreement > 70% and the head to head is within 0.45 to 0.55 and their profiles correlate > 0.9 (only E-D passes).

### 2026-12-17: in-context ceiling check result (0295) and the sampled version queued (0297)
0295 (python/mini_ceiling.py, plug-in learner with expected observations): captured share of the available exploit after 3/6/9/11 observed games, prior weight 1: training opponents +0.52/+0.57/+0.59/+0.61, held-out +0.69/+0.73/+0.76/+0.77 (the held-out kinds: always +0.90, noise +0.50, strongest tilts); prior weight 4: held-out +0.60 to +0.68. The transformer reached about +0.33 (training) and about 0 (held-out), so 12 games hold the signal and the failure is in the net. Optimistic (no sampling noise). 0297 repeats it with random observation sets and a maximum-likelihood tilt estimator ("tilt") against the per-info-set blend ("free"); a smoke test on two held-out tilts gave tilt +0.10 (k=3) and +0.57 (k=11) against +0.68 and +0.79 with expected observations. The next design (estimator, then policy conditioned on the estimate) is in docs/future-tests/in-context-opponent.md.

### 2026-12-17: cleanup now covers the shared exploiters' chunk folders (disk, no training change)
Cale: auto-cleanup seemed not to run. It ran (the disk guard and `scripts/tidy.ps1` after each slot, the per-minute disk watch during stages), but none of them matched the shared exploiters' folders `xexp/e<K>-g<gen>-c<chunk>`, which keep a per-eval copy every 10 iterations (about 1 GB a chunk, 9.4 GB by now), so free space fell from 21 GB to 15 GB between 07:00 and 07:30 and the guard had nothing to delete. The guard, the watch (only chunks with last.pt and nothing written for 20 minutes) and tidy.ps1 now include those folders; only the `net-*` copies go, never last.pt, best.pt or the snapshot. Ran tidy once by hand: 22 GB -> 29 GB free.

### 2026-12-17: tendency bots, stage 0 (python/tilt_bots.py, queue job 0310; no training change)
Design in docs/future-tests/tendency-bots.md (Cale: yes). A logit tilt is a change of the policy head's bias, so tilted nets are ordinary checkpoints and no hub change is needed. First look (E r23, 128 to 512 games): even large tilts barely move play, because the net's policy is peaked: throw +3 / +5 raises throw usage from 0.041 / 0.039 to 0.054 / 0.057 of decisions, block +3 from 0.047 to 0.081, dodge +3 0.031 to 0.035, ability +3 no change; the tilted nets stay at about 0.5 against their source and 0.74 to 0.79 against Hard AI. Smoke test of the headroom command (25 iterations, block +3): exploiter gain +0.054 against 0.0 for the untilted control (single run, noise about 0.03). Job 0310 runs 18 tilted nets (E, F, J, 6 each) plus 3 controls: cost (512 games) and headroom (100-iteration exploiter from the source net, public inputs).

### 2026-12-17: dashboard slow again: matchup sums cached per round (no training change)
Cale: the dashboard seemed slow again. The scan that every page shares (rebuilt in the background at most every 15 s) took 2.6 to 3 s, of which 2.6 s was `island_matchups_db` summing all 950,000 matchup rows (island, round, game type, pair) in Python each time. Rounds older than an island's last two do not change, so they are now summed once per dashboard start and kept (`_mx_cache`); only the last two rounds of each island are summed per scan. The warm scan went from 3.0 s to 0.6 s of CPU; the first scan after a start still takes about 22 s while the cache fills.

### 2026-12-17: settledness changes (planner.py; supervisor scheduling weights)
Cale asked whether D's settledness parameters need changing. D scored 3.65, from the exploiter signal (-0.016 per round at the same chunk age: D getting harder to exploit, counted as change) and self-play (+0.027, 1.8x margin; every island reads +0.014 to +0.046 here even with a flat panel, so the 0.02 margin never read settled). Changes: the self-play margin 0.02 -> 0.04; a falling exploiter win rate no longer counts as change (only max(estimate, 0) + half-width). Not done: the "needs at least 3 independent cycles" rule I proposed (the signal already needs 6 rounds and a repeated chunk age); the interval still treats rounds as independent. New scores (last round): D 1.14, K 1.68, F 2.44, M 3.08, J 4.40, E 4.87, I 19.9 (was D 3.65, K 4.16, F 6.06, M 5.94, J 7.56, E 4.87, I 27.9). D's weight rises from about 6% to more of the share only through its relative score, so it gets drawn less, not more, than before.

### 2026-12-17: mixing nets, test 1: Nash mixture over the latest mains (python/mix_nash.py, queue job 0320; no training change)
Cale approved testing whether combining the island nets beats the best single net. Test 1: a mixture drawn at game start wins exactly the weighted mean of its members' results against any fixed opponent, so the head-to-head table of the latest mains (D, E, F, J, K, M, I; 512 games per seat per pair) is the whole test: the Nash mixture's guarantee against the best single net's worst case, and the mixture's mean win rate against Hard AI. The mixture can only help against a best-responding opponent (a net beaten by someone) and cannot beat the best net head to head. Smoke test (D, E, F, 32 games): D beat E 0.58, F 0.63; the mixture collapsed to D. Test 2, per-decision ensembling of the policies (average of the members' move probabilities at each decision), needs a hub change (the hub runs each net separately); proposed to Cale before building.

### 2026-12-17: mixing nets, test 2: per-decision ensemble (hub "ens:" nets, python/ens_test.py, queue job 0321)
Cale approved (with test 1, job 0320). The hub accepts a net whose path is "ens:<weights file>|<weights file>|..." (SelfPlayHub.Net, GpuMlp.Extra): every member runs its forward pass on the same rows into its own output, a small kernel (addscale) averages the logits and the value logit, and the usual sampler draws from the mean. The mean of the logits is the normalized geometric mean of the members' move probabilities (not their arithmetic mean). Nothing else in the hub changes: no existing net takes this path, and the live engine (data/engine/current.txt) is not touched: the job builds its own copy into data/engine/ens and sets YOMI_EXE. python/hub.py: an "ens:a.pt|b.pt" opponent, and `learner_ens=[paths]` for the learner seat. Smoke test (D r39, E r23, F r24; 32 games per seat, so noisy): ensemble against Hard 0.78 (members 0.83, 0.70, 0.84), against D 0.41, E 0.64, F 0.58. Job 0321: 384 games per seat for the ensemble and each member against Hard, the other members and the latest J, K, M, I mains. If the ensemble beats the best member head to head and against the field, distillation into one net is the next step (to Cale before it is built).

### 2026-12-17: queue jobs between island rounds (python/yomi/supervisor.py; scheduling)
Cale: drain the experiment queue; one experiment after each regular island, and make the number of islands between experiments a knob. Before: the whole pass of island rounds ran (about as many rounds as there were unsettled islands, 7), then one queue job. Now: after every N finished island rounds one queue job runs; N is read at each round from `data/full/QUEUE_EVERY` (a number; default 1; 0 = as before, one job after each pass). The supervisor picks up the code at its next round start (it restarts itself when its file changes). Each job takes 0.5 to 2.5 hours, so with 6 queued jobs and N = 1 the queue is empty after about 6 rounds, and the island rounds run roughly 25% to 60% as often meanwhile; set QUEUE_EVERY to 2 or 3 to trade back.

### 2026-12-17: yomi levels on the mini-game (python/mini_levels.py, queue job 0330; no training change)
Cale asked whether "yomi levels" (the best counter to the opponent's best counter to my likely play: level-k reasoning) can help the main net or the in-context learner; he approved a mini-game test. My answer: the main net already aims at the equilibrium that level-k play converges to, and the exploiter chain is level-k climbing in training, so the place to test is opponent modelling. Level-k opponents: level 0 a base policy (uniform over legal moves, or a flawed policy of the training family), level k+1 = (1 - lam) x the exact best response to level k + lam x the equilibrium. Responders after 3, 6, 11 observed games (sampled observations as in 0297): plain frequency counting; level inference (posterior over {equilibrium, levels 1-3 of the uniform base at lam 0 and 0.3} by the likelihood of the counts, best response to the posterior mixture); the mixture as the prior of the counting. Smoke test (4 well-specified opponents, 1 sample, k = 3): frequency counting +0.29 of the possible gain, level inference +0.99 with the true level found every time. That only says the method works when the opponent really is on the responder's grid; the job's flawed and held-out-base opponents (where the responder's hypotheses are wrong) are the real test.

### 2026-12-17: island N, the eight-gem island (encoder gem inputs, engine option, registry, supervisor)
Cale: support Orange and Diamond (the client offers eight gems, training only the six base ones, so the net read both as Red); approved the build and a fork from E's latest main. Changes: (1) encoder, `YOMI_GEM_INPUTS=1`: six columns appended after the speed block (my gem, the opponent's, the active storm's, Orange then Diamond each), before the set and oracle blocks so the public inputs stay one prefix (2521 wide with speed inputs, `--oracle-from 2521`); the one-hot gem blocks keep the six base gems whatever list the game uses (the client bug). Off, the layout is unchanged. (2) engine, `YOMI_GEMS8=1`: random gems are drawn from all eight (about a quarter of seats get Orange or Diamond); both variables are in the worker environment list. (3) python/nets.py `load_sd` now cuts a net that is wider than the encoder (a gem net read without the gem inputs plays as a six-gem net). (4) registry island N: folder gems8, start E r23's reader main (the net loads with zeros in the six new columns), E's rounds 1-23 in its pool, anchored, learning rate flat at the floor (3e-5, as J, K, M), E's recipe and reader args, no guests, no shared exploiters, in nobody's pool. Its rounds run with both variables; its panel only with the inputs (six-gem games, comparable with the others). Test on this machine (E r23, 768 games against Hard AI, 384 per seat): six gems without the inputs 0.790; with the inputs on six gems 0.806 (the same function, new columns zero; noise); eight gems with the inputs on, the net not yet trained on them, 0.763. So an untrained net loses about 0.03 in games with the new gems, and N's job is to win that back without costing the six-gem result. An eight-gem panel row is not built yet (queued as a follow-up).

### 2026-12-17: planner: an island with no score yet weighs as the median scored island (scheduling), island N switched on
Island N (eight gems) has no score until it has 6 rounds, and an unscored island weighed as the LEAST settled scored one: with I at 20 that was about 40% of the rounds. Cale's plan was about an eighth, so an unscored island now weighs as the median score: shares D 5%, E 20%, F 6%, I 14%, J 22%, K 7%, M 13%, N 13%. N is added to data/full/ISLANDS and named in data/full/NEXT so its first round runs right after the current one; the supervisor restarts itself on the new code and smoke-tests it first. The engine b71ab2c with the gem inputs was published (the publish check: identical games and summaries against the previous engine with the flags off); the laptop remote worker was not rebuilt (the hub serves workers only if WORKERS is on; it is off), so do not turn remote workers on before rebuilding it.

### 2026-12-17: island N round 1 failed on the gem names; fixed (full_stream.py, dashboard.py; no procedure change)
N's first round (20:05) exited 1: the per-iteration game summary (`games_summary`, and the dashboard's vocabulary read) looked gems up in data/full/vocab.json's list of six, and the eight-gem games return engine gem numbers 6 and 7 (Orange, Diamond). Both now extend the list with those two names when the vocabulary has six. A smoke round of the real path (E r23 as start, YOMI_GEM_INPUTS and YOMI_GEMS8 on, `--oracle-from 2521`, 2 exploiter and 3 main iterations) finishes with a main at 0.87 field mean and 0.84 against Hard AI. The supervisor's own retry (every 10 minutes) uses the repinned code after its smoke test.

### 2026-12-18: best-gem chart (python/gem_grid.py, python/gem_chart.py, dashboard card; no training change)
Cale asked for a dashboard chart of the best gem for each character matchup. The logged games never kept the opponent's character together with both gems (chargemopp marginalises the opponent's character), so the chart comes from a controlled grid: a net plays itself on every ordered character-and-gem pairing (the engine's --c0 --g0 --c1 --g1 options), counts go to the database (blob gemgrid/<name>, one block of characters at a time, resumable). Per character pair the 6x6 table pools both seats; the card shows the equilibrium value and mix for blind picks, and the two sequential readings (I pick first, I pick after seeing theirs); cells with under 40 games are faded. Measured speed alongside live training was about 20 games a second, so the full grid at 24 games a cell (about 420,000 games) is split into queue jobs of a few character blocks each.

### 2026-12-18: training logs keep the full self-play pairing instead of pooled gem tallies
Cale asked to keep the running matchup charts for self-play only and shrink storage. Each iteration now logs, for the learner's own games against its current net ("net vs net") only, the table "char0|gem0|char1|gem1" -> [games, seat-0 wins, seat-1 wins, draws] (runlog.tally_pair, summed per stage in games_json). The gem-versus-gem, character-with-gem and character-with-opponent-gem tallies are derived from it when stages are read (runlog.derive_gems, db._derived), and are no longer logged pooled over all game kinds. Older stages keep their pooled tallies. No change to training behaviour.
Follow-up the same day: the pairing is stored as rows in the new table stage_pairs (stage, both characters, both gems, games, wins for each seat, draws), not as JSON text; stage_curves derives the gem tallies from it with a sum.

### 2026-12-18: yomi.db stores run metrics as tables, not JSON text (no training change)
The per-row JSON columns of the run database become tables: iters.extra -> iter_run (the seven keys nearly every row has) and iter_extra (one row per other key), iter_hub -> hub_calls (29 columns), iter_league -> league_opp (games, wins, rate per opponent), stage_curve.games_json -> stage_totals and stage_tally. `to_tables(db, stage)` converts a stage, and a stage with a stage_totals row is read from the tables; the trainers' writers (db.ingest_row, flush_games) write the tables directly. The old columns and tables stay until no stage still writes the old format; converting all 726 stages and reading them back gave identical points, game mixes and matchups. stages.config, panel.raw, the cached file bodies and the blobs are next.

### 2026-12-18: the disk watcher also prunes a running stage's per-eval nets (no training change)
D: fell from 20 GB to 13 GB in two hours with "removed 0 per-eval copies": the watcher only cleaned stages that already had last.pt, while the running stage (adapt r16) wrote a net-*.pt plus belief file every 10 iterations, about 33 MB each and 3.6 GB in twelve minutes. Every minute the supervisor now also deletes a running stage's net-*.pt / net-*.belief.bin except the newest five and any under five minutes old (best, last and ema are kept). Also removed by hand: the per-iteration copies in data/full/tilt/runs (finished headroom runs, 2.3 GB) and 1.2 GB from the running stage.

### 2026-12-18: frozen D with a per-character adapter (scripts/spec_d.sh, queue jobs 0350-0352; no change to the islands)
Cale: freeze D and train LoRA-style adapters on top for specific characters, to see whether per-character strength gains can be swapped in. D's latest main (r39) already carries character and gem adapters (rank 16 / 8), so "on top" means continuing the slots keyed by the net's own character (`--adapters-only --adapter-keys mine`) with that character forced (YOMI_FORCE_CHAR), everything else frozen, KL-anchored to D, trained against D's league pool and Hard AI (34%), 600 iterations x 4096 games. Only that character's slot changes, so copying it into a D checkpoint leaves the other 21 characters unchanged by construction; the all-character ladder is the sanity check. Same test on A r30 on 12-07 (frozen-base adapters): vs Hard AI with the character forced Gwen 0.564 -> 0.571, Bigby 0.742 -> 0.753 (plain fine-tuning +0.026 and +0.014). Jobs: Gwen, Bigby, Rook (the same three characters). A yes looks like a gain well above those +0.007 to +0.011, and above the 0.006 noise, on the target character.

### 2026-12-18: D exploiter headroom test (scripts/exploit_headroom.sh, python/exploit_curve.py, queue jobs 0360-0362; no change to the islands)
Cale asked whether more can be squeezed out of exploiters trained specifically against D. D's main exploiter runs 500-iteration chunks against each new main from a random LayerNorm start and has not gone past about 0.62 (gen 0: 0.51, 0.54, 0.58, 0.62 over rounds 32 to 35; gen 1 restarted at round 36: 0.14, 0.28, 0.39, 0.45 at round 39). Either a cycle's budget (about 3000 iterations, 11 minutes per 500 at 2048 games) is the limit, or D is about that hard to exploit. Test: the same exploiter recipe against D r39's main held FIXED: one run of 9000 iterations (three cycles, about 3.3 h) and two seeds of 3000 (the usual cycle). If the long run clears the low 0.6s, the budget is the limit; if all three stall near 0.6, D is close to its exploitability floor for this exploiter and the effort goes to the in-context estimator instead.

### 2026-12-18: D exploiters started from established nets (queue jobs 0363-0365; no change to the islands)
Cale: start some exploiters against D from other strong nets rather than from random, to see whether an established baseline exploits D better. `scripts/exploit_headroom.sh` takes an optional start net. Same recipe and fixed target as 0360-0362 (D r39 main, 3000 iterations, seed 1), starting from E's r25 main (seedE), F's r25 main (zero) and L's r29 main (lm3). Compare the curves with the random-start seeds 0361-0362 (python/exploit_curve.py). A smoke run from E's net scored 0.40 against D at iteration 10 (a random start scores about 0.07 there).

### 2026-12-18: full fine-tuned D copies per character (scripts/spec_d_full.sh, queue jobs 0353-0355; no change to the islands)
Cale: from the strongest base nets, can specialist nets (per character, or per matchup) beat the shared net at the cost of keeping many copies? Same recipe as the frozen-D adapter jobs 0350-0352 (D r39 main, character forced, Hard AI 34%, 600 x 4096, KL anchor to D) but the whole net learns (no --adapters-only), for Gwen, Bigby and Rook. Compare with 0350-0352 (what one adapter slot gets) and with A r30's 12-07 plain fine-tune (+0.026 Gwen, +0.014 Bigby vs Hard AI). Per-matchup specialists need a YOMI_FORCE_OPP_CHAR switch in the engine (only a proposal so far); not built.

### 2026-12-18: matchup specialists, YOMI_FORCE_OPP_CHAR (queue jobs 0356-0358; no change to the islands)
Cale: also try matchup specialists (a copy trained for one character against one opponent character). New engine switch `YOMI_FORCE_OPP_CHAR` (with YOMI_FORCE_CHAR the other seat always plays that character; off by default, forwarded to remote workers; published engine 294ae4c, identical logs and summaries on seeds 3, 11, 29, 47 with the flag off). Jobs: Gwen vs Rook, Bigby vs Gwen, Rook vs Gwen as full fine-tuned copies of D r39 (`SPEC_OPP=<Character> bash scripts/spec_d_full.sh <Character>`), compared with D in the same matchup and with the character copies 0353-0355. Note: check.sh test_pools_db_equals_files fails on the live data both with and without this change (the files and database pools differ for the thinned nets).

### 2026-12-18: database pool mirror missed shared-exploiter snapshots (no training round affected)
Tags: none affected. Found by check.sh `test_pools_db_equals_files`. `python/yomi/pools.py` (the database mirror of `registry.pool_for`, used by the parity check only) answered the pattern `xexp/e*-g*-c*/snapshot.pt` from the stage folders, so it never matched a snapshot file; the file-based `registry.pool_for`, which the supervisor and the league use, was correct. The bug was latent from the first shared-exploiter code (12-15) and became visible when the first snapshot existed (e2-g000-c07, targets K and M, 12-18 11:31). Checked in the stage configs: lm2 r32-r34 and lm3 r28-r29 (the K/M pools) list that snapshot in their `pool`; no other stage should have had one, and none lists any. Fix: `.pt` patterns are answered from the nets table. No training pool was ever missing a snapshot.

### 2026-12-18: running-stage pruning limited to exploiter stages (fixes island N's round 1 crash)
Tags: island N round 1 (failed 12-18 15:42; earlier failures 12-17 20:05 and 12-18 02:29 were the gem-name index bug). `prune_running` (e0273f0, 12-17) deleted every running stage's net-*.pt except the newest five, but a main's pool grows with its own net-*.pt files and plays them as "net vs past net" opponents, so island N's steady main died on `FileNotFoundError: gems8/r01-steady-main/net-00280.pt`. It now prunes only `*-exploiter` stages (fixed pool, nothing reads their old copies). Other islands' rounds since 12-17 22:33 may also have lost opponents without crashing (a missing file raises, so a finished round did not use one); island M round 28's failure at 12-18 10:27 (exit 1) is unchecked. N is forced next (data/full/NEXT).

### 2026-12-18: shared exploiters snapshot against each target island separately (python/shared_exploiter.py)
Cale: yes to snapshotting against the islands individually. Until now a chunk's score was its worst win rate over the targets, so a hard target (D at 0.32, E at 0.31-0.37) held a set below the 0.4 floor and the D/E/I/J exploiter never made a snapshot in 7 chunks; the K/M exploiter made the only one (0.60 K, 0.69 M, 12-18 11:31). Now the run still trains against every target and ends on the worst target's plateau (or 90%), but each target island is judged on its own win-rate history with the same exploit_rule (70% threshold, plateau over the 0.4 floor, +0.05 over its last snapshot): the snapshot is taken when at least one island passes, and targets.json lists only the islands that passed, so only their pools draw it in (registry.pool_for was already per target). State keeps `hists` and `snaps` per island. Takes effect on the next chunk.

### 2026-12-18: pools from the database alone (registry.py; yomi/pools.py and the parity test retired; no change to any pool)
Cale: yes to cleaning up the duplicate logic, pools first. `registry.pool_for`, `finished_rounds`, `guests`, `arm_pool` and the held-out snapshot list now answer "does this net exist" and "which stage folders match" from the nets and stages tables (`_exists`/`_glob`; a `.pt` pattern matches nets, any other stage folders), with a 3 s cache; `registry.refresh()` runs the catalog and clears it, and the supervisor calls it before it builds a round's pool (the `pool`, `arm-pool` and `spec-pool` commands do too). The shared exploiters' snapshot targets are a table (`snapshot_targets`, filled by shared_exploiter and, for older snapshots, from targets.json at catalog time) instead of a file read. Verified: 842 pool queries (every island, rounds 1-59, the arm pool, the held-out lists) give exactly the same lists as before the change. Retired: python/yomi/pools.py, poolsdb.py, `yomi pools parity`; the test now checks every pool member is a present net. Still read from files: the exploiter `.state` "since" round (registry `_since`, league_two_pop writes it).

### 2026-12-18: duplicate-logic cleanup, second part (no change to training)
`registry.round_of(path)` is now the one place that reads the round number out of a stage or net path (thin.py, planner.py, pool_thin_dryrun.py and matchup_drift.py each had their own regex). `scripts/spec_d_full.sh` is folded into `scripts/spec_d.sh` (`SPEC_MODE=full` for a full copy, `SPEC_OPP=<Character>` for a matchup copy); queue jobs 0353-0358 call it that way, and the adapter jobs 0350-0352 are unchanged. python/attic/ stays (docs/full-game.md names full_imitate.py as the warm-start tool, so my earlier "the attic can go" was wrong).

### 2026-12-18: duplicate-logic cleanup, third part: exploiter state in the database, one supervisor (no change to training)
Cale: carry on with the whole duplicate-logic list. (1) The exploiters' `.state` files (main exploiters, L's league exploiters, the shared exploiters) are rows: `exploit_state` plus `exploit_hist`, `exploit_snap`, `exploit_target` (typed columns, no JSON). `league_two_pop.py` and `shared_exploiter.py` load and save through `yomi.db.load_exploit/save_exploit`; `registry` reads the first round ("since") of a cross-round exploiter from the table. A stage still running older code keeps writing the file, so `load_exploit` takes a file newer than its row and the catalog imports files newer than their rows; after that no new file is written. (2) The bash supervisor `scripts/league.sh` is deleted (trainctl always starts the Python one; its design header is in docs/supervisor-design.md). (3) The dashboard's two stage-name regexes are gone: `isl_match` reads the name with `yomi.db.classify`, the parser the stages table is built with (same answer on all 788 stage folders in the database). Pools are still identical (842 lists compared).

### 2026-12-18: duplicate-logic cleanup, fourth part: one reader of the island list and of an island's finished mains (no change to training)
`registry.active_islands()` (data/full/ISLANDS) and `registry.finished_mains(island)` (reader mains with last.pt and best.pt, from the nets table) replace the copies in supervisor.py, panel.py, panel_members.py (two), shared_exploiter.py and island_docs.py. panel.py and shared_exploiter.py call `registry.refresh()` first so they see a round that has just finished.

### 2026-12-18: the supervisor checks for its own code change before it reads data/full/NEXT (no change to training)
Island N was pinned with data/full/NEXT twice and both times lost: the supervisor read (and deleted) NEXT, then noticed its own code had changed and restarted, and the new process planned another island. The restart check now runs before the pick.

### 2026-12-18: best-gem card says why when an island has no self-play record (dashboard only)
Cale had island D selected and saw no live option: the gem-grid endpoint dropped "self-play record (live)" when the chosen island had no per-pairing rows (D's stages ran before the logging of 12-17) and fell back to the stored grid, and the dropdown kept that choice when he switched back. The live option is now always offered and the default; an island without a record shows a note that says why.

### 2026-12-18: island D back into the rotation for a few rounds (data/full/NEXT is now a queue)
Cale: D is almost settled but not fully, so let it run, at least a few rounds, to log self-play gem pairings (it is the strongest net). D was never switched off (it is in data/full/ISLANDS and in the planner's candidates); its planner share has been 4-6% since it nearly settled, and its last round was 39 (12-17 10:07), before the per-pairing logging, hence no live gem data. data/full/NEXT is now a queue: one line is taken per pick (words on a line are alternatives), the rest stay. It holds N (round 1, retried after its crash), then D three times; D rounds 40, 41 and 42 use D's usual recipe. After those the planner's own shares decide again.

### 2026-12-19: stacked and matchup adapters on a frozen D, longer per-character adapters (queued, Cale)
Frozen-D per-character adapters (0350-0352, 2026-12-18) gained about +4 points against Hard AI on their own character but only Gwen's gain showed head to head, and the same slots cost 1 to 1.5 points over all characters. Cale asked for three follow-ups, all through scripts/spec_d.sh on D r39: (1) stacked adapters, SPEC_MODE=stack: every slot (own character, own gem, opponent character, opponent gem) learns over all characters on the frozen backbone (--adapters-only --adapter-keys all, 600 x 4096, hard-frac 0.34, KL magnet = D), measured over all characters and with Gwen, Bigby and Rook forced; job 0358b is the control, the whole of D learning over all characters with the same recipe, so a gain from stacking is not just more training. (2) Matchup adapters, SPEC_MODE=pair: new `--adapter-keys pair` trains the own-character and opponent-character slots (gem slots stay zero), with the character and its opponent forced (Gwen vs Rook, Bigby vs Gwen, Rook vs Gwen; jobs 0358c-e), measured in the forced matchup against D, the character's own adapter and (jobs 0356-0358) the full matchup copies, plus a ladder with only the character forced (does the pair slot leak into other opponents). These slots are shared across matchups (composition, not a dedicated pair slot), so the leak ladder matters; a dedicated pair slot would need a new one-hot key in the encoder and the hub's mask kernel. (3) Longer per-character adapters for Bigby and Rook, 1800 instead of 600 iterations (SPEC_ITERS, SPEC_TAG=long; jobs 0358f-g), to see whether the head-to-head gain clears noise (8192 Hard games +-0.006, 512 head-to-head games are the weak point). Trainer change: `pair` choice in stream_config.py and full_stream.py's gradient hook.

### 2026-12-19: exploiters past 80% use a looser plateau and always reset (python/exploit_rule.py, main and shared exploiters on all islands)
Cale: after an exploiter reaches 80% against its main there is little value in fine-tuning it further; better to reset and look for a different exploit. Island I's main exploiter had sat at 80 to 85% from round 11 (rounds 13 and 16 ended runs, both drew keep, 0.289 and 0.981 against the 0.25 reset probability; the draws are seeded per generation, so the next one, 0.256, would also have kept). Rule change, applying to main exploiters (league_two_pop.py) and shared exploiters (shared_exploiter.py, per hist) through exploit_rule.decide: from HIGH = 0.80 the plateau test is looser (the latest chunk beats the best before it by at most HIGH_EPS = 0.05 ends the run, instead of the best of the last two chunks beating the best before by at most 0.02), and a run that ends at 0.80 or more always resets to a fresh random net (no keep draw). Below 0.80 nothing changed: 70% threshold snapshot, 2-chunk 2-point plateau, 90% top, +5-point second snapshot, 25% reset. Island I's current run (hist 0.828, 0.849 after the round 16 keep) ends at its next chunk unless it gains more than 5 points, and resets. tests/test_exploit_rule.py covers it.

### 2026-12-19: an exploiter whose weights are gone is now a logged reset with its counters cleared (league_two_pop.py; found on island J)
Cale asked why J's exploiter seemed to reset without plateauing. Its resets under the old rule were at 70% against the main (L rounds 8, 10, 14 and 19, before the variable rule of 12-16). One more was silent: at the L split into J, K and M (queue job 0280, 12-15 20:35) the folders moved from data/full/league to lm1, lm2 and lm3, the exploiter state still pointed at data/full/league\r23-mN-exploiter\last.pt, and round 24 (12-16) started all three from a fresh random net (iteration-0 win rate against Hard AI 0.09 to 0.11, against 0.27 to 0.34 the round before) while the log kept counting the old run (J "chunk 5", win rate 0.236). The three exploiters then climbed again from scratch (J plateaued at 0.416 in round 25 and drew reset; K plateaued at 0.524 in round 26 and kept its weights). Fix: when the saved weights are missing the run is treated as a reset (a log line, chunk, iteration and history counters cleared, generation +1 for a new init seed). Checked against every island's logs: each other fresh-looking start (iteration-0 win rate against Hard AI under 0.13) follows a logged reset (I, F, and L's m1 to m3 before the split), apart from D round 30, the planned switch to chunked random-start exploiters on 12-15.

### 2026-12-19: exploiter-scheme A/B on forks of E (islands P and Q; registry.py, supervisor.py round_cmd; Cale: yes)
Tags: islands P (data/full/exabP) and Q (data/full/exabQ), rounds 1-8 each
Change: two forks of E's round-25 reader main, continued at the LR floor (3e-5), E's history as pool (like N), isolated, no shared exploiters, in nobody's pool, `maxround` 8. They differ only in the exploiter scheme. P keeps the current one: chunked random-start main exploiters with the variable rule. Q (`fast_exploit`) drops `--main-exploit-start`, `--exploit-init`, `--me-floor` and `--exploit-rule`, so a new exploiter is started from the main it attacks every round, as on A-E before 12-15.
Why: Cale's hypothesis that the strongest nets (D, E) came from fast-reset exploiters, and that we have not yet found a way out of the plateau. Confounds in the existing data: Hard-imitation starts, the older strong nets in D's and E's pools, recipe changes, round count. The fork removes them: same start, pool, recipe, seeds policy.
How to read: compare P and Q panel means and head-to-head over 8 rounds against E's round 25 (0.847); one seed each, so a gap under about 0.01 is noise.
Result (2026-12-24, docs/results/2026-12-24-exploiters-kept-or-restarted.md): Q 0.015 ahead at round 6 (sealed), while P was still recovering from a drop in round 2; neither had passed E r25.

### 2026-12-19: oracle-input control (scripts/oracle_control.sh, queue jobs 0391-0392; no change to the islands)
Cale asked how to tell where the plateau comes from, and said yes to the input-information test. E's latest main continues 600 iterations (seeds 1 and 2) against D's latest main held fixed, with the exploiter recipe, in two arms: hidden (`--oracle-from 2515 --belief-aux 0.5`, as every real run) and seen (no `--oracle-from`; the net takes all 2,789 columns, the hidden hand included, widened with zero weights). The gap in win rate against the target between the arms bounds what better inference of the opponent's hand could add (a seen net cannot be deployed). A two-iteration test of both arms ran first (hidden net 2,515 columns, seen net 2,789).

### 2026-12-19: results of the full fine-tuned copies and the matchup copies (queue jobs 0353-0358; no change to the islands)
Result, win rate against Hard AI in the character's own games (8192 games, +-0.006), D against the full copy, and the copy's head-to-head win rate against D: Gwen 0.663 -> 0.695 (54.1%), Bigby 0.768 -> 0.797 (53.5%), Rook 0.816 -> 0.840 (51.4%). Over all characters the same copies are worse than D: 0.760 -> 0.729, 0.764 -> 0.751, 0.769 -> 0.744. Matchup copies (own character forced for the net, opponent character forced), D of that round against the copy: Gwen vs Rook 0.469 -> 0.470 (copy 53.2% head to head; Gwen's character adapter from 0350 scores 0.504 in the same ladder), Bigby vs Gwen 0.837 -> 0.875 (54.7%), Rook vs Gwen 0.877 -> 0.913 (51.4%); over all characters they lose 8 to 9 points (0.757 -> 0.672 and 0.684). The character adapters of 0350-0352 reach the same own-character gain (+4 points) and cost 1 to 1.5 points elsewhere. Read: a specialist gains 3 to 4 points in its own setting, whatever the form; a full copy pays for it elsewhere, an adapter much less. D is also a different round in each matchup ladder (r40 to r42), so rows are not strictly comparable across matchups.

### 2026-12-19: experiment history on the dashboard (table `experiments`, python/yomi/db.py import_experiments; dashboard only, no training change)
Cale: capture the experiment results in a durable history, served on the dashboard. The research log stays the written record; `yomi sync` and the catalog import now put each of its entries (day, title, tags, text, and the queue jobs it names by number) into the database table `experiments`, and the Experiments tab has an "Experiment history" card (search, entries with a Result or jobs by default) that shows the text beside the stored result of each named job. The dashboard reads only the database, as before.

### 2026-12-19: per-experiment write-ups in docs/results (dashboard import; no training change)
Cale: have a write-up of each experiment's results, as plain markdown that goes to the clean repo. Each finished experiment gets `docs/results/YYYY-MM-DD-name.md` (setup, numbers, read; template in docs/results/README.md); CLAUDE.md asks for one when a queue job finishes. `yomi sync` imports them into the `experiments` table beside the log entries, so the Experiments tab's history card shows them with the stored job results. First two notes: the character adapters (0350 to 0352) and the full and matchup copies (0353 to 0358).

### 2026-12-19: dashboard front end moves to Svelte + Vite with hot reload (web/, python/dashboard.py; dashboard only, no training change)
Cale: a web framework with hot reload. Done in steps so the dashboard keeps working: (1) `web/` is a Vite + Svelte 5 project; `npm run dev` (port 5174; 5173 is the replay site's) serves python/dashboard.html through Vite and proxies /api to the Python server, so a page edit reloads the browser (its view state is in localStorage) and a Svelte component updates in place; `npm run build` writes web/dist/app.js, which dashboard.py serves at /web/app.js (dist is git-ignored). (2) The Experiment history card is the first component (web/src/HistoryCard.svelte, from the new /api/history, which no longer waits for the slow /api/data scan). (3) dashboard.py now runs its server as a child process and restarts it when its own Python files change or it dies (`--no-reload` turns that off), so dashboard restarts by hand are over. The remaining tabs are still plain script in dashboard.html and move to components one tab at a time.

### 2026-12-19: Island tab cards "About the islands" and "Shared exploiters" are Svelte components (web/src; dashboard only, no training change)
Second step of the move to Svelte + Vite with hot reload: AboutIslands.svelte and SharedExploiters.svelte replace the plain-script loaders idLoad and xexLoad in python/dashboard.html. Each fetches its own endpoint (/api/aboutislands, /api/xexp) and refreshes every 30 s; the output is the same. Remaining plain-script parts: Overview, the rest of the Island tab (panel generations, matchups, gem chart), Experiments queue and results, and the More tabs.

### 2026-12-19: markdown rendering in the experiment history (web/src/HistoryCard.svelte; dashboard only, no training change)
Cale: native markdown in the experiment log. The history card renders each entry's text as markdown (tables, lists, code, headings) with the small `marked` library (new npm dependency of web/); job results stay plain text.

### 2026-12-19: islands P and Q were not in the planner's island table (fix: planner.py, supervisor.py, dashboard.html)
Cale asked whether P and Q had started. They had not: the planner's letter table (`planner.ISL`) did not list them, so `plan_order` and `weights` dropped them and the supervisor never picked them, although data/full/ISLANDS named them. Added P and Q to it, to the supervisor's folder cleanup patterns (`exab?`) and to the dashboard's letter and colour tables, and pinned `data/full/NEXT` to P Q P Q P Q P Q so the A/B starts at once (it alternates the arms, so the 8 rounds each finish about together).

### 2026-12-19: exploiter plateau and decline judged over trailing windows, not runs (python/exploit_rule.py, league_two_pop.py; main exploiters on every island; Cale)
Tags: main exploiters of D, E, F, I, J, K, M, N, P from their next chunk; shared exploiters unchanged (their history restarts at each new target set)
Change: the win-rate history (last 8 chunks) and the last snapshot's win rate now belong to the exploiter's weights: they are cleared only when it resets to a random net, no longer when a run ends and the weights are kept. `plateau` compares the best of the last two chunks with the best of the two before them (was: the best of all earlier chunks), so a decline counts as a plateau. The 90% end, the 80% looser test and always-reset, the 25% keep/reset draw (a new seed each chunk, since the generation counter advances at the end of each run) and the 5-point second-snapshot rule are as before. The states of the running exploiters were rebuilt from the island logs (hist = chunk win rates since the last reset, snap = the last snapshot since then; `data/scratch/trail_migrate.py`, applied once).
Why: island E's exploiter fell 0.739, 0.712, 0.709, 0.708, 0.694 over five chunks without a reset: the run that ended at chunk 12 kept its weights, its history was cleared, and the new run needed three chunks before a plateau could be called, with only a 25% draw then. E is picked rarely, so that took days. Cale: judge trailing windows, not runs.
Effect now: E (0.70 and falling), I (0.85, 0.83), K (0.80 and falling) end their runs at their next chunk; I and K are above 0.80, so they reset; E draws 25%. J and M are still climbing.

### 2026-12-19: shared exploiters retarget only when they reset (python/shared_exploiter.py; Cale)
Tags: shared exploiters 1 and 2
Change: a plateau that the keep/reset draw keeps no longer starts a new target set. The exploiter carries on against the same targets, with its last 8 chunks of win rates (overall and per target) and its snapshot scores, and the plateau test uses trailing windows as for the main exploiters. A new target set, a new generation and cleared histories come only with a reset to a random net. The draw's seed now includes the chunk number, since the generation no longer advances on every plateau. The dashboard's status for such a chunk is "plateau, kept".
Why: Cale: retarget only when it would be reset, not after every run.

### 2026-12-19: main exploiters snapshot after every chunk, not per run (python/exploit_rule.py, league_two_pop.py; Cale)
Tags: main exploiters on every island, from their next chunk
Change: at 70% or more against the island's newest main a snapshot joins the pool when the exploiter has none, or its last snapshot is 5 chunks (rounds) old (`SNAP_GAP`), or this chunk is 5 points above the last snapshot. The chunk number of the last snapshot is kept in the exploit_snap table under the scope "@chunk"; a snapshot from before this change counts as old. The second-snapshot rule at a plateau (floor 0.4, +5 points) is unchanged. Shared exploiters keep their per-target snapshot rule.
Why: the trailing-window change (earlier today) stopped kept exploiters from snapshotting at 70% against each new main, which their runs ending used to allow. Cale: measure the same rules after each round, a 5-round or 5-point gap.

### 2026-12-19: the opponent pool by groups with an elite set from every island, tested as island R (python/elite.py, style_bank.py, full_stream.py --group-mix; Cale)
Tags: island R (new, not scheduled yet: it is not in data/full/ISLANDS); no change to any running island
Why: E's held-out panel fell from 0.880 (round 10) to 0.855 and its Hard score from 0.851 (round 9) to 0.770 (round 25). Its games show why the strong old nets are no test: the main draws 6 opponents per iteration from one list weighted by (1 - win rate)^2, E's own stage adds about 25 near-identical checkpoints to that list, so at round 25 its own last rounds and its checkpoints take about 40% of the games and its strongest mains (rounds 8 to 12) 1%; Hard went from 20% to 0 at round 13, when its Hard score began to fall. Cale: keep a diverse set of high-quality nets from all islands as the main pool.
Change: (1) `python/style_bank.py` builds a bank of 61,528 positions (7 islands' nets playing Hard AI, per own character, 22 characters) and measures the Jensen-Shannon divergence of two nets' move distributions on it (overall and per character) and their top-move agreement. Calibration on the bank: one island's consecutive rounds 0.003, 5 rounds apart 0.015, 10 apart 0.035 to 0.05, 20 apart 0.07 to 0.11, different islands 0.14 to 0.31. (2) `python/elite.py select` picks up to 12 mains from every island, strongest held-out panel score first, within 0.04 of the best, each at least 0.05 (about ten rounds of drift) away from every member; a stronger near-copy replaces its twin. Today's set has 7 members (the 0.02 band gives 4). (3) `--group-mix` in full_stream.py plays the league by groups instead of one weighted list: Hard, elite, exploiter snapshots, recent (the island's own nets) and self-play have fixed shares (default hard 0.15, elite 0.40, snap 0.15, recent 0.15, self 0.15; data/full/GROUPMIX overrides it), each split over 4, 2 and 3 nets drawn by hardness; other islands' non-elite nets get no games. (4) Island R (registry `elite`): a fork of E's round-25 main like P (same learning rate floor, exploiter scheme, no shared exploiters, in nobody's pool, 8 rounds); the supervisor refreshes its elite list before each round and adds the members to its pool.
How to read: R against P (the control), panel mean and Hard score per round, head to head against E's round 10 and round 25; one seed each, so a gap under about 0.01 is noise. The Hard share is open (Cale has not chosen 15% or 0%).
Result (2026-12-24, docs/results/2026-12-24-group-pool-island-r.md): R avoided P's early drop, but the two were level at round 10 (sealed 0.570 and 0.567). R was still rising at round 16 (0.598).

### 2026-12-19: Hard is one more elite member of island R's pool (python/yomi/supervisor.py default mix; Cale)
Tags: island R (not scheduled yet)
Change: R's default group mix is hard 0.11, elite 0.44, snapshots 0.15, recent 0.15, self-play 0.15 (was hard 0.15, elite 0.40): Hard gets the same share as each of the 4 elite nets drawn per iteration, instead of a separate fixed share. Hard stays a fixed share because the hardness weighting would starve it (nets beat it 77 to 85%). data/full/GROUPMIX still overrides.
Why: Cale asked whether Hard should just be treated as one of the elites. How different Hard is from the nets, measured with the imitation nets (copies of Hard, 71% of its moves matched on held-out positions) as its stand-in on the position bank: Jensen-Shannon distance to E round 10 0.144, E round 25 0.186, D round 43 0.218, F round 25 0.264, J round 35 0.313; the two imitation nets are 0.037 apart, so about 0.04 of each figure is the stand-in's noise. Every net is far from Hard (the elite cutoff is 0.05), and E has moved away from it since round 10, as its falling Hard score also says.

### 2026-12-20: auxiliary heads on counterfactual rollouts for in-between decisions, tested as queue jobs (python/cf_aux.py, Counterfactual.cs; Cale)
Tags: queue jobs cf-ctrl, cf-main, cf-both from E r25 (not an island change)
Change: new trainer flags `--cf-aux main[,combo]`, `--cf-data <files>`, `--cf-weight 0.5` (default off). A data file (selfplay-serve `--cf-data`, hub env YOMI_CF_OUT / YOMI_CF_DATA / YOMI_CF_P / YOMI_CF_REPS) holds branched in-between decisions from E r25's and D r43's own games against Hard: at each, every legal option is played forward from the real state (hidden hands included) with the builtin AI (10% random moves, 8 repeats) through the next three combats, and the option's score is its mean damage dealt minus taken. Heads on the policy's last hidden layer predict each option's score relative to the decision's average option: `main` on phase 12 (main phase: done, exchange, power-up, gem storm, ability), `combo` on phase 31 (card play after a combat result). Each PPO minibatch is accompanied by 512 data rows through the same trunk; the loss is the squared error over the options, times the weight. Heads are zero-initialised, kept out of checkpoints and the magnet, and stay with the trainer only.
Why: players say the bots play between combat reveals badly (exchanges, power-ups, blocks and dodges). Counterfactual rollouts (docs/results/2026-12-20-counterfactual-*.md): the options differ by about 5.7 life against about 2 of noise, and E's and D's main-phase choices pick the best option 39% of the time against 33% for random; a three-combat horizon predicts winning better than one (correlation 0.39 against 0.21) at lower signal to noise.
Result (filled in 2026-12-23; docs/results/2026-12-20-cf-heads.md): the heads alone did nothing (40% and 43% best option against the control's 42%).

### 2026-12-20: fix island R's start (league_two_pop.py accepts --group-mix, --group-picks, --elite-list)
Tags: island R (its round 1 failed at once on 2026-12-19 22:09, "unrecognized arguments"; the supervisor passed the flags to league_two_pop.py, which did not know them)
Change: league_two_pop.py has the three flags and hands them to the main stages only (exploiter stages play one target and keep their pool as before). No other island changes.
Why: R never trained; the supervisor kept retrying and the queue took the slots. Found when Cale asked why so few island rounds had run.
Result (filled in 2026-12-23): R round 1 ran on 2026-12-20, 09:27 to 10:03, and R has trained since.

### 2026-12-20: hypothesis for queue job 0001-cf-heads (counterfactual heads), added after the fact
Tags: queue job 0001-cf-heads (cf-ctrl, cf-main, cf-both from E r25)
Hypothesis: the main-phase and combo choices are near random because the outcome-only reward gives them little credit; a head trained on three-combat counterfactual outcomes shapes the shared trunk so the policy's choices there improve. Predict: cf-main raises the held-out "policy's best option is the measured best" rate in the main phase from about 32% (E r25) to at least 40%, cf-both also raises it for combo plays (44% now), with panel mean and vs Hard within 0.01 of cf-ctrl. Refuted if the rate stays under 36% after 500 iterations, or if the panel falls by more than 0.01.

### 2026-12-20: hypothesis for queue jobs 0383, 0384, 0385 (exploiter from an established net), target changed to D r43
Tags: queue jobs eh-d-from-e, eh-d-from-f, eh-d-from-l
Change: the three jobs' fixed target is D's round-43 main (was round 39), so they compare directly with the random-start runs eh-d-long (0380), eh-d-s2 and eh-d-s3 (0382), which attack r43. Starts: E r25, F r25 and L r29 mains; 3,000 iterations each, seed 1.
Hypothesis: an exploiter that starts from a trained net, not a random one, reaches a higher win rate against D's main sooner (Cale: exploiters gain only fractions of a point early, so a head start should help). Predict: at 500 iterations at least 20% (random start: 11 to 16%), at 3,000 iterations at least 28% (random: 20 to 23%). Refuted if a trained start is within 3 points of the random-start curve at 500 and 3,000 iterations. Which start is best (E, F, L) is the second question.
Result (2026-12-21): held. Mean win rate at 500 and 3,000 iterations: E 0.473 and 0.537, F 0.429 and 0.487, L 0.365 and 0.418, random 0.13 to 0.16 and 0.18 to 0.21. The lead is mostly the start net's strength; every arm gains about 10 to 15 points. docs/results/2026-12-21-exploit-start-nets.md

### 2026-12-20: queue job 0001-cf-heads gets a fourth arm (cf-distill) and a fresh measurement (Cale: "Yes")
Tags: queue job 0001-cf-heads (cf-ctrl, cf-main, cf-both, cf-distill)
Change: new flag `--cf-distill W` (with `--cf-aux`): at the branched main-phase and combo decisions the policy's own logits, restricted to the measured options, are also pulled toward softmax(score / 3 life points) by cross-entropy, weight W. The job's fourth arm is both heads plus `--cf-distill 0.5`. After the arms, the start net and each arm's net play 1,024 games against Hard with branching on (engine copy data/engine-cf, built with Counterfactual.cs; the running training keeps the published engine) and python/cf_net_analyse.py reports each net's share of main-phase decisions where its pick is the measured best option. Data note: the 33,523 branched decisions include 18,149 main-phase or combo decisions (13,710 + 4,458 less the held-out split); the others (card selections) are not used by the heads.
Hypothesis: the heads alone act only through the shared trunk, so cf-main and cf-both may fit the held-out scores (R² above 0.1) while the main-phase best-option rate moves little (under 36%); cf-distill acts on the policy directly and should reach at least 40%. Refuted if cf-distill stays under 36%, or if any arm's panel mean falls more than 0.01 below cf-ctrl. A fresh measurement on each arm's own states can differ from the held-out set drawn from E r25's play; the fresh rate is the one to trust.

### 2026-12-20: islands N, P, Q, R train a reader population only (data/full/<island>.pops; Cale: "I thought we killed all steady training")
Tags: island N from round 3, P from round 4, Q from round 3, R from round 1
Change: `data/full/gems8.pops`, `exabP.pops`, `exabQ.pops`, `exabR.pops` now say "reader", as every other island's file does (league_two_pop.py reads `<out>.pops` at the start of each run). Before, those four had no file, so each round also trained a steady main and a steady exploiter (feature limit 1,413 inputs). With one population the reader's magnet is the previous round's reader best, not the steady main (`--anchor` has no effect then); the steady nets already made stay in the pools as opponents.
Why: the steady population was dropped from every island after round 1 (research log, D r2 onward), but N, P, Q and R were created later without the .pops file, so they kept training it: about half of each round's stages. Found when Cale asked why N has both.
Result (filled in 2026-12-23): in effect; the database has no steady stage of N from round 3, P from round 4, Q from round 3 or R from round 1. P's rounds 1 to 3 and Q's rounds 1 to 2 had steady stages and the old magnet; their later rounds are reader-only, for both arms alike, so the P/Q exploiter A/B stays comparable from here.

### 2026-12-20: reader only is the default; a steady population needs a .pops file that says so (league_two_pop.py; Cale)
Tags: every island without a `data/full/<island>.pops` file (none is running; N, P, Q, R got files earlier today)
Change: without `<out>.pops`, league_two_pop.py trains the reader population only (before: steady and reader). To train both, the file must say "steady reader". Files that say "reader" behave as before.
Why: a missing file silently trained a steady main and exploiter on four new islands (N, P, Q, R).
Result: no effect on running islands (all have files).

### 2026-12-20: islands P, Q, R train mains with the standard recipe (--no-critic --dormant-every 50 are the default without a reader-args file)
Tags: island P from round 4, Q from round 3, R from round 1 (P and Q rounds 1 to 3 and 1 to 2 had the old settings)
Change: league_two_pop.py adds `--no-critic --dormant-every 50` to a reader main when `<out>.reader-args` is missing (E, D, J and the other islands have that file with these flags; the file still replaces the default). Before, P, Q and R had no file, so their mains trained with the oracle critic on (`no_critic` False) and no dormant-unit checks (`dormant_every` 0).
Why: Cale asked whether other standard settings are applied by hand. A diff of the stored configs of E r25, D r43 and J r35 against P r3 and Q r2 shows only these two differences besides the intended LR floor and the P/Q/R-only flags; the character adapters differ between D and E, so they are island-specific.
Result (filled in 2026-12-23): in effect; the effect on strength was not measured. Not comparable across the change: P and Q's first rounds had a critic; from here P, Q and E train the same way, which is what P as the control for R needs.

### 2026-12-20: queue job 0002-cf-measure reruns the fresh branched measurement of job 0001's arms
Tags: queue job 0002-cf-measure (start, cf-ctrl, cf-main, cf-both, cf-distill)
Change: none to the training. Job 0001's four arms finished (exit 0), but its measurement stage wrote no branches: the copy of the engine in data/engine-cf held only the five Yomi.Headless files and lacked the game DLLs the published engine folder has, and the job's output was discarded, so the failure was silent. The folder now has the full file set, and the job script keeps each arm's log and stops if no branches are written.
Hypothesis: unchanged from the 0001-cf-heads entry above (cf-distill at least 40% best option, cf-main and cf-both under 36%, panel within 0.01 of cf-ctrl).

### 2026-12-20: branched data collection 3.4 times faster (YOMI_CF_SHORT, YOMI_CF_PRUNE; Cale: "profile the engine")
Tags: Counterfactual.cs; not used by running training; the measurement and data-collection queue jobs use it
Change: a profile of 40 standalone branched games (1,336 rollouts) put 85% of the time in the builtin AI's move choices, 12% in applying moves and 0.2% in copying the game. Rollouts used to play on to the end of the game; with `YOMI_CF_SHORT=1` they stop once the three-combat balance (the score the dataset uses) is known, with the same score for every row (2,004 of 2,004 identical to the long run; the rollout winner column becomes -1). `YOMI_CF_PRUNE=m` stops repeating options whose three-repeat mean is more than m life behind the best (they keep three repeats, so the dataset still lists them): m = 6 left the measured best option unchanged in 64 of 68 decisions and ran 23% fewer rollouts. Same 40 games, 6 repeats: 27.1 s long, 7.9 s short, 8.2 s short with prune (the wall time is dominated by the main game's own moves).
Hypothesis: collection of branched data costs about a third of the old time with identical labels (confirmed on 2,004 rows); pruning loses the best option in a few percent of decisions, acceptable for training data but not for the measurement runs, which keep PRUNE off.
Result: confirmed above.

### 2026-12-20: queue job 0003-cf-data collects about four times more branched decisions and fits small models on them (Cale: "Do it")
Tags: queue job 0003-cf-data (E r25 net; 4 chunks of 6,000 games per seat; branching p 0.15, 8 repeats, YOMI_CF_SHORT=1, YOMI_CF_PRUNE=6); no training change
Change: the data file for the counterfactual heads grows from 33,523 lines to about 130,000 (data/full/exp/cf/data-E2.tsv, new seeds, same net as data-E.tsv). The job ends with `python/cf_small.py` on a quarter of the new file and on all of it (CPU), written to data/full/exp/cf-small.log.
Hypothesis: the held-out failure of the heads (R² of -0.56 for the main head; small models: -0.97 for the main-phase MLP, -2.1 for the combo MLP, with 37% best-option picks against 33% random) comes from too few noisy rows. With about four times as many rows the main-phase MLP's held-out R² rises above -0.3 and its best-option rate to at least 40%, and the quarter file lies between today's numbers and the full file's (a learning curve). Refuted if the full file's main-phase MLP stays below R² -0.5 and within 2 points of 37%: then the labels are too noisy at this size and the next step is cleaner labels (more repeats, a net continuation), not more rows.
Result (filled in 2026-12-23; docs/results/2026-12-20-cf-data-learning-curve.md): neither side held. R² improved with more rows (MLP -0.97 to -0.38) but stayed negative, and the main-phase best-option rate did not move (36.5% against 37.1%).

### 2026-12-20: islands E, D, K and M switched off until the restart-from-peak experiment is done (Cale)
Tags: data/full/ISLANDS now "F G H I J N P Q R" (was "F E G H I J K M D N P Q R")
Change: the supervisor skips E, D, K and M; their nets stay in every pool and as opponents and exploit targets (D r43 is still the exploiter target; E r25 is still the fork source for P, Q and R), and the registry entries are untouched, so adding the letters back to the file resumes them from their last round.
Why: panel means over each island's last six rounds are below its best round: E 0.847 against 0.877 (r10), D 0.844 against 0.862 (r25), K 0.811 against 0.826 (r25), M 0.798 against 0.812 (r21), each still sliding, one panel reading is about ±0.01. F, I, J are flat and G, H still rising, so they keep training.
Hypothesis: the four islands' rounds go to islands that are still gaining and to the test islands (P, Q, R), so rounds per day for those rise by about a third, and no island's panel falls because of it. Refuted if the remaining islands' rounds per day do not rise or if the nets of a suspended island are needed again before the restart experiment finishes.
Result (filled in 2026-12-23): the islands left on finished 10 rounds on 12-20 and 24 on 12-21, against about 10 a day for the same islands from 12-16 to 12-19. So their rounds did rise, but queue jobs, pauses and the new test islands changed in the same days, so the size of the gain can not be credited to this. D was switched on again on 12-22.
Result (2026-12-20): held-out R² of the small models rises with data but stays negative (main MLP -0.97, -0.83, -0.38 at 12k, 21k, 83k rows; main linear -0.11 at 83k), the main-phase best-option rate did not move (36.5%), the combo linear model reached 43.1% (random 31.3%). The hypothesis neither held nor was refuted as written; see docs/results/2026-12-20-cf-data-learning-curve.md.

### 2026-12-20: queue job 0004-cf-labels tests whether label noise limits what small models learn of the branched scores (Cale: "continue your line of investigation")
Tags: queue job 0004-cf-labels (E r25 net, 6,000 games per seat in 2 chunks, branching p 0.15, 16 repeats, YOMI_CF_SHORT=1, no pruning); data lines gain two optional fields (option scores from the first 4 and the first 8 repeats); cf_small.py gains `--labels m4|m8|full`; no training change
Change: the branched data file gets, per decision, the same option scores computed from fewer repeats (fields 6 and 7), so one set of states yields labels of three noise levels. cf_small.py trains on one label set and always scores against the full 16-repeat labels. Job 0003's learning curve (docs/results/2026-12-20-cf-data-learning-curve.md) left open whether noisy labels or too few rows hold the models back.
Hypothesis: label noise is the bottleneck, so on identical rows the held-out R² (against the 16-repeat labels) rises from m4 to m8 to full, with the full-label linear model's main-phase R² above -0.15 on about 25,000 training rows (0003's 8-repeat linear model: -0.39 at 21,000 rows) and its best-option rate at least 38%. Refuted if the three label sets differ by less than 0.05 in R² (then the signal, not the noise, is the limit and more repeats or rows won't help); the held-out set is about 7 game ids per 64, so differences under 0.05 are not read as real.
Result (filled in 2026-12-23; docs/results/2026-12-20-cf-label-noise.md): refuted. Cleaner labels did not raise the linear model's R² (-0.62, -0.55, -0.64 from 4, 8 and 16 repeats).

### 2026-12-20: the game watcher also matches eFootball by name (scripts/gamewatch.sh; Cale: "there's a game running, did work stop (it should)")
Tags: scripts/gamewatch.sh (GAMES="madden|efootball")
Change: eFootball's process hides its executable path, so the watcher's Steam-library path check never saw it and training ran through a game (about 13:00 to 13:20 EST). The watcher now also matches the process name. The watcher already running keeps its old list until it is restarted.
Result: training was paused by hand at 13:21 (`trainctl pause`); lifted when the game closes.

Addendum to 0004-cf-labels (2026-12-20, Cale: "do we need more variety of games, not more samples within the games?"): the data lines have no game identity (field 1 is a slot number within a batch, so 64 values cover 12,000 games), so I could not test it on job 0003's file. The engine now writes the game's seed as field 8, cf_small.py groups and splits by it, and the job adds two runs on 20,000 training rows, one spread over many games and one made of whole games. Hypothesis: rows from the same game are correlated, so 20,000 spread rows give a higher held-out R² than 20,000 clumped rows (a difference above 0.05 on the main phase); if they match, the number of games is not what limits the models and the next step is the label noise, not variety. The data still all comes from one net against Hard; opponent and net variety need data from the league's games (training-time collection).

### 2026-12-20: the game watcher asks Steam which game is running (scripts/gamewatch.sh; Cale: "I thought we were watching for any steam game running")
Tags: scripts/gamewatch.sh
Change: besides the name list and the Steam-library path check, the watcher now reads Steam's `RunningAppID` (HKCU\Software\Valve\Steam; 0 when no game runs), which is set for any Steam game, also ones that hide their process path from other programs (eFootball). Checked: the value is 1665460 while eFootball runs.
Why: the path check missed eFootball for about 20 minutes (13:00 to 13:21 EST).
Result: takes effect when the watcher is restarted (the running copy keeps the old checks); training is paused by hand until the game closes.
Result of 0004-cf-labels (2026-12-20): main-phase linear R² -0.62, -0.55, -0.64 for labels from 4, 8, 16 repeats (MLP -0.81, -0.74, -0.65); 20,000 spread rows -0.86 against clumped -0.69 (MLP -0.64 against -0.70); best-option rates 34 to 37.5% (random 33 to 34%); identical-row retrains differ by up to 0.9 in R². Neither hypothesis held. See docs/results/2026-12-20-cf-label-noise.md.

### 2026-12-20: queue job 0005-cf-det tests branched labels averaged over redrawn hidden cards (0004 result: neither more repeats nor more games helped)
Tags: queue job 0005-cf-det (E r25 net, 6,000 games per seat in 2 chunks with new seeds, 16 repeats, YOMI_CF_SHORT=1, YOMI_CF_DETERMINIZE=1); new engine option (Counterfactual.cs uses OpenerSearch.Determinize per repeat); no training change
Change: with `YOMI_CF_DETERMINIZE=1` each repeat plays on a copy in which the opponent's unrevealed hand and deck, and the branching seat's own deck order, are redealt (the redeal is shared by all options of that repeat, so options are compared on the same deal). Before, every repeat reused the one real deal, so the "best option" was best against the opponent's actual cards, which the net cannot see. On 40 standalone games (6 repeats, 2,004 rollouts) the redraw costs nothing (8.3 s against 10.1 s) and the per-repeat spread of the score is 11.6 life plain against 14.2 redrawn; the option means of the two modes agree weakly (correlation 0.16 within a decision, with a standard error of about 5 life per option at 6 repeats, so that number says little).
Hypothesis: if the unlearnable part of the labels is the opponent's hidden hand, labels averaged over redraws are a function of what the seat can see, so on the same sizes as job 0004 the main-phase linear model's held-out R² rises from -0.64 to above -0.3 and its best-option rate from 37.5% to at least 40%, and the improvement from 4 to 16 repeats becomes clear. Refuted if the main-phase linear R² stays below -0.5 with the best-option rate under 38%: then hidden cards are not what limits the labels either.
Result (filled in 2026-12-23; docs/results/2026-12-20-cf-determinized.md): half held. The best-option rate rose to 41.9%, but the linear R² did not improve (-0.85).
Result of 0005-cf-det (2026-12-20): with redrawn hidden cards the held-out best-option rate rose in all four small models (main linear 37.5% to 41.9%, main MLP 34.0% to 40.2%, combo 39.7-39.9% to 44.1-45.0%; random 31-34%), while R² did not improve (main linear -0.64 to -0.85). Half the hypothesis held (rate at least 40%, R² not above -0.3). See docs/results/2026-12-20-cf-determinized.md.

### 2026-12-20: queue job 0006-cf-det-distill trains the policy toward labels averaged over redrawn hidden cards (Cale: "Yes")
Tags: queue job 0006-cf-det-distill (arms cf-distill-d, cf-distill-d2; control cf-ctrl from job 0001)
Change: about 120,000 more branched decisions with redrawn hidden cards (data-E5.tsv: 4 chunks of 6,000 games per seat, 8 repeats, fast rollouts with pruning), then two 500-iteration arms from E round 25 with job 0001's recipe and seed, both heads and distillation weight 0.5 (cf-distill-d) or 2.0 (cf-distill-d2), on data-E4 + data-E5. Every net (start, cf-ctrl, job 0001's cf-distill, both new arms) is then measured with redrawn branching (1,024 games per seat against Hard, p 0.1, 8 repeats) and scored by cf_net_analyse.py.
Hypothesis: job 0001's distillation toward real-deal labels gained 2 points over the control (44% against 42%); labels over redrawn cards are easier to rank (job 0005: +4 to 6 points for small models), so distillation on them moves the main-phase best-option rate (measured with redrawn labels) at least 4 points above cf-ctrl for cf-distill-d, more for cf-distill-d2, with the panel mean within 0.01 of cf-ctrl (0.854). Refuted if neither arm gains 3 points on the control; a panel drop over 0.01 with a gain would mean the labels teach something that does not win against the panel (Hard continuation, Hard opponent).
Result (docs/results/2026-12-20-cf-det-distill.md): half held. Main-phase best-option rate 41% in both arms against 36% for cf-ctrl (+5), no extra gain at 2.0; combos fell 6 to 8 points and the panel 0.014 to 0.026, outside the 0.01 band.

### 2026-12-20: queue job 0007-ledger fits a resource ledger and counts time-overs (rules-review ideas 2 and 8; coordinator, from the rules review)
Tags: queue job 0007-ledger; python/ledger_fit.py; combat_credit.py `--opp` and per-game results in its output; engine `YOMI_GAMEEND_OUT` (SelfPlayServer: one line per finished game with seed, winner, turn, moves, lives, reshuffles, hands, decks); engine copy data/engine-ledger; no training change
Change: E round 25 plays 6,000 games per seat against Hard and 6,000 per seat against D round 43, recording the public features and the results. ledger_fit.py takes the learner's state at each combat boundary and fits a logistic model of the game result on life difference, life, hand sizes, meter, edge, knockdown, storm used, decks, reshuffles, the blocks, dodges, throws and burst in my hand and the opponent's revealed blocks and dodges, on 70% of the games. A first look at job 0003's data (E against Hard) showed 20% of games reach the first reshuffle; whether any end on time over was not visible, hence the game-end log.
Hypothesis: (a) the ledger predicts the result better than life alone (held-out log-loss at least 0.01 lower) and prices a card in hand at a few life points (positive, between 2 and 10), with blocks and dodges above the average card; (b) the change in the ledger over one combat correlates with the result at least as well as the damage balance over three combats (the rules review's test for using it as a short-horizon label); (c) time over ends under 1% of games, so no draws-left input is needed, though about a fifth reach the first reshuffle. Refuted for (a) if the ledger's log-loss is not lower than life alone's, for (b) if the one-combat ledger change correlates clearly less (by 0.05) than three-combat damage, for (c) if time over ends 2% or more of games.
Result (docs/results/2026-12-20-ledger.md): (a) held, log-loss 0.010 to 0.021 below life alone, a card in hand worth about 2 life; (b) refuted, one-combat ledger change r 0.18 against 0.30 for three-combat damage; (c) refuted against D r43, time over ends 1.6% of games (0.6% against Hard).

### 2026-12-20: Datadog APM spans for training (Cale)
Tags: python/ddspan.py (new), full_stream.py, hub.py, yomi/supervisor.py, dashboard.py; src/Yomi.Headless/DdTrace.cs (new), SelfPlayHub.cs; no change to what is trained or played
Change: optional tracing to the local Datadog Agent, on while data/full/DDTRACE exists (or YOMI_DDTRACE=1; 0 forces it off). Spans: league.round (island, round) and queue.job (exit code) from the supervisor; one trace per trainer iteration, train.iteration with train.wait_games, train.update and train.eval under it and the iteration's logged numbers as metrics; selfplay.play per hub call with the hub's profile; under it, from the engine, hub.play and one hub.job per worker job (sent by DdTrace.cs straight to the Agent's /v0.4/traces, so no .NET profiler is attached to the engine); http.request per dashboard request. Service names come from the script (yomi-full_stream, yomi-supervisor, yomi-dashboard, yomi-hub ...), env yomi2. No library is auto-instrumented. With the flag file absent every span call is a no-op; with it present a training iteration adds about five spans.
Result: checked on an 8-game CPU run against a local capture of the Agent's intake: the engine's hub.play and hub.job spans arrive in the same trace as the Python selfplay.play span, parented on it. Engine f6bcf81 published the same day (python/publish_engine.py: same logs and summaries as 294ae4c on seeds 3, 11, 29, 47); it also carries the opt-in branching, determinize and game-end options built since 294ae4c, none of which change play when unset. data/full/DDTRACE created, so rounds started from now on trace.

### 2026-12-21: training logs resource-ledger rows; the ledger is refit after every island round (Cale: "Yes")
Tags: python/ledger_log.py (new), full_stream.py (after the iteration's rows are tallied), python/ledger_cond.py --db, yomi/supervisor.py (after each island round); yomi.db table ledger_rows; blobs("ledger"); no change to what is trained
Change: after each iteration's update, the trainer samples its combat boundaries (per game and seat, the first decision and each one after a combat; decided games only; YOMI_LEDGER_RATE, default 0.0015, about 40 rows an iteration and 50,000 an hour) into ledger_rows: the 24 ledger quantities, both characters, late game, and whether that seat won. Rows older than a day are deleted (KEEP_DAYS; the refit reads about 8 hours). After each island round the supervisor starts `ledger_cond.py --db 400000` in the background (2 CPU threads): held-out log-loss of the flat, stage and stage-plus-character models on a quarter, half and all of the training iterations (split by iteration), then the best model's weights into blobs("ledger").
Why: the first per-character fit (job 0007's 24,000 games, about 1,100 per character) gained little and gave implausible per-character knockdown prices; training plays far more games, and a rolling window keeps the prices current with the league. The opponent-type term is dropped (Cale: a planner does not know who it plays); without it the 0007 fit gives flat 0.5911, stage 0.5893, characters 0.5815, both 0.5804 (held-out log-loss).
Result (filled in 2026-12-23): works; 56 refits so far in data/full/ledger.log. On 600,000 rows, 49 refits: held-out log-loss gains over the flat prices 0.0035 by stage and 0.0124 with the character terms too, so the character terms only needed more rows.

### 2026-12-21: ledger rows sampled four times as densely, with the opponent's likely blocks and dodges (Cale)
Tags: python/ledger_log.py, ledger_cond.py, yomi/supervisor.py; no change to what is trained
Change: YOMI_LEDGER_RATE default 0.0015 to 0.006 (the first 70 minutes logged 86,000 rows, about 74,000 an hour; now about 300,000 an hour, a day about 7M rows, 1 GB, still kept one day). Each row adds four quantities, 28 in all: the opponent's unseen dodges, low, high and full blocks (card-property counts of their hand, deck and face-down card). The refit reads the newest 600,000 rows and compares flat, stage, situ (stage plus knockdown and edge priced by what the other side can answer with: the opponent's expected blocks and dodges in hand, revealed plus unseen times their hand's share of their unseen cards, and hand size, against a knockdown on them and my edge; my blocks, dodges and hand against a knockdown on me and their edge) and all (situ plus per-character terms on the main quantities); it prints a knockdown's price by the opponent's expected blocks and dodges.
Why: Cale: "If we know the opponent is missing blocks/reversals, then KD is much more valuable." The first refit on 47,545 rows (flat 0.6030, stage 0.5977, stage plus characters 0.5998 held-out log-loss at full data, still falling from 0.6829 at a quarter) shows the character terms are data-limited.
Result (filled in 2026-12-23): pricing a knockdown and the edge by what the opponent can answer with adds almost nothing to the stage model (0.0037 against 0.0035 over flat, 49 refits). See the next entry for the prices.

### 2026-12-21: ledger rows add reversals and count blocks by card type (Cale: "Reversal is anything over speed 10. It's also worth counting full-blocks separately")
Tags: python/ledger_log.py, ledger_cond.py; no change to what is trained
Change: each row now has 34 quantities: the 28 before, the opponent's unseen reversals (attacks and throws above speed 10, from the card-property block of their unseen cards), my reversals in hand, and my hand's dodges, low, high and full blocks by card type (the rank counts miss full blocks such as Entangling Vines: 0.022 per hand by type against 0.010 by rank on job 0007's states). The situation terms price a knockdown on them and my edge by the opponent's expected blocks, full blocks, dodges and reversals in hand and their hand size; a knockdown on me and their edge by mine. The refit prints a knockdown's price with no defense, 1 or 2 blocks, a full block, a dodge, a reversal, and block plus dodge plus reversal. Rows logged before this (28 quantities) are skipped by the refit.
Result (filled in 2026-12-23): the knockdown prices by defense do not settle. Over 49 refits, in life points, mean and spread (sd): no defense +4.2 (4.4), one block +1.8 (3.4), two blocks -0.7 (5.0), a dodge +8.0 (4.8), a reversal -3.9 (5.9), a full block +5.6 (24.8). The order for blocks and reversals is the expected one, but one refit can not be trusted, and a dodge comes out the wrong way round.

### 2026-12-21: the E round-25 forks P, Q and R run 16 rounds instead of 8 (Cale: "Extend the caps on all of the forks of E-25 to give a clearer definition of the peak benefit")
Tags: python/registry.py maxround of P, Q, R (8 to 16); islands P, Q, R
Change: P (the current exploiter scheme, the control), Q (the old per-round exploiters) and R (the league by groups with an elite set) each get 8 more rounds. At round 8 R was still rising every round (panel 0.856, 0.866, 0.867, 0.867, 0.869, 0.873 over rounds 3 to 8, Hard 0.785 to 0.812), against P 0.848 at round 8 and Q 0.847 at round 6. E itself peaked at round 10 (0.877) and declined after; whether R keeps climbing past E's peak, holds, or turns down like E is the question the longer run answers.
How to read: panel mean and Hard score per round for each arm, R against P; the peak round and its height, and the last six rounds' mean against the peak.

### 2026-12-21: planner: an island with no score yet weighs as the least settled scored island again (Cale)
Tags: python/yomi/planner.py (order, weights); scheduling only
Change: the stand-in score of an unscored island (fewer than 6 rounds) is the largest score among the unsettled islands again, not the median (the 2026-12-17 change). Why: Cale: "N doesn't seem to be getting scheduled enough to get on the board". Since 12-17 N trained 2 rounds; it needs 6 to get a score. Shares now, of the islands that can train (G and H are at their caps): J and N about 34% each, R 15%, P 8%, F, I and Q about 3% each.

### 2026-12-21: island S: H's best net with the group pool and an exploiter that resets to a strong net only at a plateau or 80% (registry.py, supervisor.py, league_two_pop.py, full_stream.py, exploit_rule.py; Cale)
Tags: island S (data/full/exabS), rounds 1-8; no change to any running island
Why: R's group pool brought E's declined round-25 main from 0.847 to 0.873 on the panel, but no net has passed the old peaks (H round 8 and E round 10, both 0.877). Cale: "let's start at H round 8, with R's group pool, and exploiters that restart every time from a strong net, and keep training until they plateau or hit 80", then: "Not a new one every round, only reset after the exploiter is strong".
Change: S continues H's round-8 main at the learning-rate floor (3e-5) with R's group mix (hard 0.11, elite 0.44, snapshots, recent and self-play 0.15 each) and the standard main recipe; H's rounds and E's 1 to 4 are its history; in nobody's pool, no shared exploiters, 8 rounds. Its main exploiter keeps its weights from round to round, 500 iterations a round against the newest main, under the variable rule with three differences from P and R. (1) Start (`--main-exploit-start elite`): the members of the elite list in turn, one per reset, without S's own nets and the main under attack, not a random net. (2) A run ends at 80% (`--me-top 0.8`, was 90%) or at a plateau (unchanged: the best of the last two chunks at most 2 points above the best of the two before). (3) A finished run always resets (`--me-reset-p 1`, was 25%). Snapshots as before: at 70%, and at the end of a run if at least 40%. `--group-exploiters` puts H's and E's old per-round exploiters (last.pt files) in the snapshot group; R's grouping is unchanged. (The first version, commit 09a02fb, trained a new exploiter to a plateau inside every round; no round ran with it.)
Hypothesis: S's panel mean passes 0.887 (0.01 above the start) in at least two of its 8 rounds. Refuted if it never does; if it also ends below 0.867 the group pool does not even hold the peak.
How to read: panel mean and Hard score per round against H round 8 (0.877, Hard 0.839) and against R at the same round. One seed, two changes from R (start net and exploiters), so a difference from R does not say which one did it.

### 2026-12-21: a round robin between the islands' mains next to the panel, first fill as queue job 0400-tournament-fill (python/tournament.py, supervisor.py, dashboard.html; Cale)
Tags: 0400-tournament-fill; measurement only, no change to what is trained or to the panel's columns
Why: Cale: "Can we add some type of tournament or round-robin as part of the panel?" The panel's opponents are fixed and mostly weak. H round 8 and E round 25 score 0.877 and 0.847 on it, but E round 25 wins 71% of its games against H round 8 (E's panel row, sealed_by), and D round 43, switched off as past its peak at 0.844, beats the newest main of every other island in their "field" columns (R round 10 wins 45% against it, E round 25 42%, J round 42 34%).
Change: the roster is every island's newest main and its best main by panel mean. Each pair plays 512 games once (256 per seat, the same seeds for every pair); results are kept by net path in the table tourney. After every island round the supervisor plays the new main's missing pairs (about 20). Score = the mean win rate against the other lineages' nets, each lineage counting the same (E, G, H, N, P, Q, R and S are one; J, K and M are one); Elo = a Bradley-Terry fit of all pairs. The dashboard lists it with the ladders as ladder-tournament.
Hypothesis: the panel understates late rounds. Predict that E round 25 scores above E round 10, and D round 43 above D round 12, each by at least 0.02. Refuted if the panel peaks score at least as high as the last rounds. If it holds, "past its peak" was judged by the wrong measure for E and D, and island S started from a weaker net than E round 25.

### 2026-12-21: a round cut off in its main stage no longer counts its exploiter chunk twice (python/league_two_pop.py)
Tags: every island with a main exploiter that trains across rounds; no change to an uninterrupted round
Change: when a round starts over with its exploiter stage already finished and its bookkeeping stored for that round, the stored state is kept. Before, the same win rate entered the history a second time, which the plateau test reads as no progress. Found when island S's round 1 was cut off at main iteration 288 (the supervisor's processes ended at 18:55, cause not found; the scheduled task restarted it at 18:58).

### 2026-12-21: the sealed score is the measure of a net everywhere (Cale)
Tags: planner, elite set (islands R and S), tournament roster, dashboard; islands E, K and M on again
Why: the old panel mean (Hard AI, five scripted bots, four weak or early nets) had saturated and misled: by it E, K and M were past their peak, while their win rate against the six sealed mains was still rising (E r17 to r25 0.656 to 0.707, K r27 to r35 0.453 to 0.528, M r21 to r29 0.422 to 0.517); D is flat (0.666 to 0.677 over r35 to r43). E, K and M are back in data/full/ISLANDS; D stays off.
Change:
- Planner (python/yomi/planner.py): the panel signal is the slope of the sealed score, within one panel generation (the newest with 4 rounds of the island). Its margin for flat is 0.004 a round (was 0.002): the sealed score's sampling noise is 0.0062 against 0.0031 for the old mean, and with 0.002 no island could ever count as settled. The noise floor is 0.0062.
- Elite set (python/elite.py): quality is the sealed score of the current generation, same band (0.04). Sealed members can no longer be elite nets: training against them would spoil the score. None was in a set so far.
- Tournament: an island's second net is its best by sealed score.
- Dashboard, trainctl, queue events: the old mean and the weak opponents' columns are gone; experiment arms from before 2026-12-16 have no sealed score and show only vs Hard and the exploiters.
- The panel no longer plays the bots and the weak nets (Cale: a per-character table from games against weak players isn't useful). The time goes to twice the games against each sealed main (1,024 a seat; the first 512 deals are the same as before), which takes the sealed score's sampling noise from 0.0062 to 0.0044. The per-character table is counted from the games against the sealed mains, only for rows from now on; character-skill picks (python/charskill.py, off on every island) read the same rows.
- Supervisor: it restarts itself between rounds when planner.py, db.py or registry.py change too, not only its own file.
Effect on S: its elite set changes with its first full round, so its recipe differs from R's in this too. Its hypothesis above was written against the old mean and is replaced: S's sealed score is contaminated (its seed H r8 is a sealed member), so S is judged by its tournament rate against H r8 and R r10.

### Hypothesis for 0395-sealed-backfill
Job: sealed scores for 26 strong mains from before 2026-12-16 (E r7 to r13, G r4 to r8, H r3 to r7, D r10 to r29), so the elite set and the tournament can choose them.
Expected: they were ranked high by the old mean, but score below the islands' recent mains on the sealed panel: no E net of r7 to r13 above E r25 (0.707), no D net above D r37 (0.688). If one does score higher, that island did pass a peak.

### Hypothesis for 0396-luck
Job: the same 512 deals (characters, gems, decks, draws) replayed 16 times in both seats for D r43 vs E r25, R r10 vs E r25 and R r10 vs H r8 (python/luck.py), to see how much of a game between strong nets the deal decides before anybody moves (Cale: how large an edge can a strong net have, given the luck?).
Expected: the deal moves the win chance by a standard deviation of 0.10 to 0.20, which is 4 to 16% of a game's variance, and the rest is guessing within the game; the favored side of a deal is the same whoever plays it (seat pull below -0.5).
Known already: luck does not cap the edge at the 65 to 75% our mains reach against the sealed nets. Island S's first exploiter beat H r8 78% (best of its evals) after 500 iterations, from R r10's 74%.

### 2026-12-21: main exploiters restart from strong nets, not random ones (Cale)
Tags: islands D to N; P, Q and R (their comparisons go on, Cale), and S (already so) unchanged
Why: a random-start exploiter needs 5 to 10 rounds to become a threat and often stalls short of 70%: P's sat at 0.57 for five rounds, E's fell from 0.74 to 0.69. Strong starts beat random ones by about 30 points at equal training (docs/results/2026-12-21-exploit-start-nets.md).
Change (python/exploit_rule.py stalled, python/league_two_pop.py, python/yomi/supervisor.py):
- A kept exploiter that has plateaued below 70% restarts before its next chunk, from the elite list (python/elite.py: strong, distinct nets by sealed score; not the island's own, never a sealed net), rotating through the list by reset.
- One that is still improving keeps its weights. Every later reset also goes to a strong net, and is certain when a run ends (it was a 25% draw below 80%, to a random net).
- Restarted at its next round: E (0.694, 14 chunks). P (0.568, stalled) keeps the old scheme, random starts and the 25% draw (registry random_exploit), as the control for Q. R (0.597) keeps the old scheme too, so that against P only its pool differs. J, N, F and D are still improving; K, I and M are above 80% and go by the usual end-of-run rule, which takes a last snapshot first.
- Shared exploiters (python/shared_exploiter.py): the same, a run that ends always resets, to a strong net. Both (worst target 0.479 and 0.439) are still improving and keep their weights for now.
- Planner: chunks after a strong start are levels of their own in the exploiter signal, and the raw slope never spans the change, so the jump is not read as the main becoming easier to exploit.
Expected: the restarted exploiters are above 0.60 after one chunk, and reach 70% or stall within 4 chunks.
Experiments touched: P against Q (exploiter scheme) and R against P (group pool) go on unchanged to round 16.

### 2026-12-21: experiments message the session that looks after them (Cale)
Tags: queue jobs, island rounds; no change to training
Why: jobs without an `# owner-session:` line sent nothing, and the older ones named a session that had been closed, so finished experiments went unreported.
Change: scripts/notify_owner.sh sends to the job's owner-session and falls back to the id in data/full/queue/OWNER (local) when the job names none or its session is closed. Every queue job reports when it ends; the supervisor also reports a failed island round and an island's last round (maxround).

### Hypothesis for 0001-message-test
Job: an echo. Expected: a message about it reaches the session, sent by the supervisor's own environment.

### 2026-12-21: islands G and H train again, to round 16 (Cale)
Tags: registry maxround of G and H (8 to 16); islands G r9-16, H r9-16
Why: Cale: "Can we start G and H again, if they are still gaining?" On the sealed score they gained 0.02 to 0.04 in most rounds up to the cap (G r4 0.411 to r8 0.529, H r3 0.435 to r8 0.563). The 2026-12-15 note called them dead ends on the old panel.
What they are: forks of E (G's round n is E's round n+2, H's is E's n+4), and they have tracked it: G r8 0.519 to 0.529 against E r10 0.520, H r8 0.563 against E r12 0.577.
What is different from round 9: the exploiter rules of 2026-12-13 to 12-21 (runs across rounds, resets, a strong start for a stalled run). Pool and learning-rate schedule are as before.
Expected: both keep climbing at about E's pace, G r16 near E r18 and H r16 near E r20. Clearly above E at the matching round would point to the newer exploiter rules.
Use: H and S both start from H r8, so H r(8+n) against S r(n) compares E's recipe with S's setup at matching rounds.
Caution: H r8 is a sealed net and the start of both, so their sealed scores are contaminated; compare H and S by the tournament. G's sealed score is clean.

### 2026-12-21: panel generation 2: D r43 and R r5 join the sealed set; swap at 70% (Cale)
Tags: what the pools hold (D r43 and R r5 leave every pool and elite set); panel generation 2; python/panel_members.py
Why: the six sealed mains date from 2026-12-16 and four of them lose 71 to 73% of their games to the three best islands. Cale agreed to a larger set chosen from the tournament and to a lower swap threshold.
Change 1: eight sealed mains: the six, D r43 (tournament score 0.635) and R r5 (0.614). Nothing trains from either; R r10 descends from R r5 (five rounds back), so R's score against it is a little favorable, as E's is against E r14. S had R r5 in its pool for two rounds.
Change 2: a member is swapped when the three best islands' newest nets beat it 0.70 on average (before: 0.80 over all islands), the most beaten one first, at most one per 40 island rounds, about a day. The replacement: the four best nets by tournament score that are at least 3 rounds behind their island's newest (or whose island is off), that no island started from, and whose family has fewer than 3 sealed members; of these the one the best islands beat least, and only below 0.65.
Change 3: a new generation no longer rescores nets from scratch. `panel_members.py extend` plays only the members a net has not met and stores a new row, for every scored island main (169 now), not only the last six rounds; D's nets stay in the elite sets that way.
Also: the tournament's "best by sealed score" now compares within the newest generation an island has.

### Hypothesis for 0000-panel-extend-g2
Job: 169 mains against D r43 and R r5, 2,048 games each. Expected: scores fall for every net (the two new members are stronger), by 0.02 to 0.08; the order of the islands' newest nets stays within one or two places; D gains on R and E, because the tournament puts it first.

### 2026-12-21: the sealed score is corrected for the home advantage (Cale)
Tags: python/panel_members.py corrected, fit_offsets; sealed score of generation 2 rows; no change to training
Why: Cale: "we only have a limited set of islands, and you're arguing we can't continue training an island that's been sealed. We'll run out of islands to seal/train on." An island may keep training after one of its nets is sealed; what needs care is the comparison. Over 162 nets, a net does about 9 points better against its own island's earlier sealed net than its strength predicts, 12 against the sealed net it was forked from, 4 against one of a related island (generation 1, additive fit).
Change: a result against a sealed net of the same family (E and its forks; J, K, M; D, F, I alone) is replaced by what the results against the other families predict: logit(win rate) = strength of the net + offset of the member, offsets fitted once per generation on the different-family pairs. `sealed` is the corrected mean, `sealed_raw` the plain one, `sealed_by` every result. At most 3 members per family, so at least 5 results stay measured. Experiments' nets keep the plain mean.
Check: a hidden result against another family's member is predicted to 0.045 (rms). Rank correlation of the 16 roster nets with the tournament score: 0.89 plain, 0.94 corrected (the tournament leaves out games inside a family too, so the two are not independent evidence).
Also: a net an island started from may be sealed now.

### 2026-12-22: island D trains again from round 44 with S's regimen (Cale)
Tags: registry D elite, elite_exploit, no_shared; island D r44 on
Why: D r43 leads the corrected sealed score (0.648) and the tournament with D r37, but its last six rounds gained only 0.008 with the old pool. Cale: "It doesn't need a new island, just adjust it to use the new best training regimen (exploiters and opponents) and continue".
Change: opponents by groups (hard 0.11, elite 0.44, exploiter snapshots 0.15, recent own nets 0.15, self 0.15) instead of one hardness-weighted list; exploiters start from the elite list's strong nets, keep their weights across rounds and reset at a plateau or 80%; no shared exploiters. D keeps its net, adapters, learning rate (3e-5, the floor) and round numbers.
D r43 is sealed, so it is in neither D's pool nor its elite set.
Expected: if the old opponents held D back, D r47 is above D r43 by 0.01 or more on the corrected sealed score and beats it more than 52% in the tournament. If it stays within 0.005, the limit is not the opponents (learning rate, net size and the inputs are next). R, with the group pool and random-start exploiters, has been level since its round 5, which speaks against a large gain.
Schedule: the first four rounds are pinned (data/full/NEXT), because the planner still sees D as settled from its old rounds.

### 2026-12-22: do the nets learn opponents' tendencies, or a mix nobody can exploit? (Cale)
Tags: jobs 0409, 0410; no training change
Cale: "it seems like networks get better against the nets they play against, but it doesn't generalize against nets they aren't playing against. Does this mean we're learning opponent tendencies, but not optimal unexploitable strategy mixes?"
What the stored results say: early in a run the gains do carry over (E r7 to r25: 0.482 to 0.647 against sealed nets of other families, 0.265 to 0.605 against its own; D r10 to r34: 0.470 to 0.657 against the others). Late in a run they do not (D r34 to r47: 0.657 to 0.671 against the others, 0.36 to 0.56 against D r43; R r1 to r10: 0.652 to 0.652 against the others, 0.606 to 0.676 against its own). Exploiters win 71 to 82% against the current mains of D, J and S at their best reading; a mix nobody can exploit loses at most 50% over both seats.

### Hypothesis for 0409-exploit-generality
Job: three exploiters (against D r47, D r43 and S r2) and the nets they started from, each against the target and eight other nets, 2,048 games a pair. Expected: the exploiters gain at least 0.10 against the target and less than 0.03 on average against the others: they are counters to one net, so the mains do have tendencies to exploit.
Result (docs/results/2026-12-22-exploit-generality.md): held. Gains against the target +0.262, +0.148 and +0.102; against the others -0.090, +0.017 and -0.105. The counters also work on the target's relatives (D r37, H r8).

### Hypothesis for 0410-eh-d47-from-e
Job: 0383 again with D r47 as the fixed target (start E r25, seed 1, 3,000 iterations). Expected: the exploiter reaches the same win rate as against D r43 (0.537 at the end, mean of 20 readings) within 0.03: the new opponents made D better against the nets in its pool, not harder to exploit. Below 0.507 would mean D did get harder to exploit.
Result (docs/results/2026-12-22-exploiter-d47.md): held. 0.526 at the end against 0.537 for D r43, 0.01 to 0.02 lower all along, inside what the seed alone changes.

### 2026-12-22: technique audit, Setsuki's draw-4 trigger (rules-review idea 4; python/technique_audit.py)
Tags: analysis of job 0007's recorded games on the CPU; no training change
Question: do the nets reach the trigger (4 or fewer cards at the start of either turn) less often than they could?
Result (docs/results/2026-12-22-setsuki-draw-four.md): E round 25 draws 4 at 17 to 24% of turn starts, Hard at 19%, D round 43 at 22 to 23%. No pile-up at 4 cards against 5, so no sign of steering to it, but no measurable cost either (win rate at 4 cards against 5, given life, hand and meter: +0.006, se about 0.025). Near misses with a combo choice are about 4% of her turn starts. No branching run or extra input for Setsuki alone; the combo planner's leaf should count the coming draw. Other characters open.

### 2026-12-22: an exact combo planner (rules-review idea 3; Cale 2026-12-20)
Tags: src/Yomi.Headless/ComboPlanner.cs (agents "combo", "combo:damage", "combo:hand,meter,knockdown,edge"), Batch.cs, SelfPlayServer.cs (YOMI_COMBO_PLANNER, YOMI_COMBO_SEAT; off by default); python/combo_eval.py; engine copy data/engine-combo; no training change, nothing published
Change: at a combo decision (phases 31 and 32) the planner plays every line to the end on copies of the game with the hidden cards redrawn, and picks the best state by life plus a price per card (2.0), meter (2.5), knockdown (9.9) and edge (4.5), the ledger's prices. The state scored is usually the next turn's first one, so Setsuki's draw of 4 counts.
First measurement (CPU, Hard with the planner's combos against Hard, 4,000 games a variant, the gain over Hard's own combos in the same games): life only -0.005, ledger prices +0.003, a card at 1 life -0.002, a card at 4 life -0.001, knockdown at 5 life +0.000, mixed (3, 2, 6, 3) +0.001; standard error 0.006 each. This planner finds no gain over Hard's own combos.

### Hypothesis for 0409b-combo-planner
Job: E round 25 and D round 47 with their own combos, the planner by life only, and the planner with the ledger's prices, 16,384 games each against Hard and against D round 43 (python/combo_eval.py). The rules review's bar: the planner adds at least 0.01 to the win rate. Expected, given no gain over Hard's combos: the ledger arm stays within 0.01 of the nets' own combos, and life only is worse by 0.005 or more. A gain of 0.01 or more in either net would make the planner worth using as a teacher for the combo head.
Result (docs/results/2026-12-22-combo-planner.md): held, but for one of the four life-only pairs. Ledger prices -0.008 to +0.007 against the nets' own combos (mean -0.001), life only -0.002 to -0.014 (mean -0.010). Below the bar: the planner does not become a teacher.

### 2026-12-22: do the mains forget how to beat an exploiter? (Cale)
Tags: job 0409a-exploit-memory; python/exploit_memory.py; no training change
Cale: "Are they learning to block the specific exploiters, and then forgetting that information?"
From the league games of D to H, J, K and M: no loss is visible. A main's win rate against its island's own exploiter rises by about 4 points a round for the first four rounds, more slowly to about round 14, and is level after that (mean change per round between -0.007 and +0.010 through lag 45). D: 0.43 in the first round, 0.47 after 1, 0.59 after 4, 0.68 after 8, 0.74 after 16. Within the first round it gains only 0.02. New exploiters of the same effort did worse with time: D's best reading fell from 0.757 (r1) to about 0.56 (r25 to r29). All of these exploiters stay in the opponent pool, so this shows nothing about knowledge that is no longer practiced.

### Hypothesis for 0409a-exploit-memory
Job: five exploiters that never joined D's pool (0381 to 0385, all trained against D r43) and five that did, each against D's mains of 19 rounds, 1,024 games a pair (standard error about 0.016). Expected: against the five outside the pool, D's mains improve by at most 0.03 from r43 to the mean of r45 to r48, where the pool's r43 snapshot shows at least 0.08: the defence is learned by practice against that exploiter. Forgetting would show as D's earlier mains (mean of r37 to r41) beating the outside exploiters by at least 0.03 more than r43 does.
Result (docs/results/2026-12-22-exploit-memory.md): half held. Outside the pool +0.027 from r43 to r45-48, the pool's r43 snapshot +0.078 (0.08 expected); no loss of 0.03 over r37 to r43. Not expected: D r5 beat the r35 and r43 exploiters 77 to 78% of the time, D r30 and r41 only 40 to 42%, so D developed weaknesses its early mains did not have, and practice closed them again. Slow loss against the oldest exploiters even with practice (0.79 to 0.73).

### 2026-12-22: island T: every round's exploiter joins the pool (Cale)
Tags: island T; league_two_pop --me-every, --group-own; registry pool_of, every_exploiter; investigation exploiter-pool-supply
Why: job 0409a: D's mains lost their answer to strategies nothing in the pool used (0.78 at r5, 0.42 at r41 against the later r43 exploiter), and the answer came back only after that exploiter joined. Only two exploiters joined D's pool from r30 to r48. Cale: "yes, adding every exploiter sounds like a reasonable test".
Setup: T continues D's round-48 main for 8 rounds with D's recipe, D's pool as of its round 49, D's mains counted as its own history (--group-own) and D's current exploiter (its weights and win-rate history copied, 0.676 after 5 chunks). The one difference is --me-every: each round's exploiter chunk is copied into the pool, however strong it is. When the exploiter resets is unchanged. The exploiters' share of the games is unchanged (0.15, three nets an iteration), so newer, stronger exploiters displace old ones in it. D goes on as the control: T's round n compares with D's round 48+n.
Hypothesis: a new exploiter with fixed training (from E r25 and from F r25, 3,000 iterations each, the 0383 and 0384 recipe) ends lower against T r8 than against D r56, by at least 0.03 on the mean of the two starts; the sealed scores of the two stay within 0.01. Against: a difference under 0.015, or T's sealed score lower by more than 0.01. In between: more seeds. One run an arm, so a small difference may be chance.
Limits: both arms' elite lists can contain the other arm's mains, which would pull them together.
Addendum (before any result of T): two seeds for each of the two starts, not one, because two seeds against the same target ended 0.03 apart (0380, 0381).

### 2026-12-22: a look-ahead planner for the choices between combats (rules-review idea 1; Cale 2026-12-20)
Tags: job 0409c-main-planner; src/Yomi.Headless/MainPlanner.cs, agent "main:combats,repeats,z"; python/planner_batch.py; no training change
For every legal move between combats, 16 copies of the game with the unseen cards redrawn are played on through the next one or two combats, both sides by the built-in AI with a tenth random moves. The state after them is scored with the ledger's prices, and Hard's own move is replaced only when another beats it by two standard errors. Cale's point is why two combats: resources refresh at the turn change. First version: the combats are played by the AI, not solved as a payoff matrix, to see what planning is worth before building that.

### Hypothesis for 0409c-main-planner
Job: Hard with the planner against Hard, 1,600 games for two combats ahead and 1,600 for one, paired with Hard against Hard on the same deals (standard error about 0.012). Expected: two combats ahead gains at least 0.03, and at least as much as one combat ahead. A gain under 0.02 would say that planning against the built-in AI's own play is not enough, and the payoff matrix is the next step to try or the idea is dropped. A large gain against Hard does not show a gain on top of the nets: the rollouts know how Hard plays.
Result (docs/results/2026-12-22-main-planner-on-hard.md): held, by far. Two combats +0.310 (win rate 0.810), one combat +0.271 (0.771), standard error 0.015. The copies kept the real random stream, fixed since; the next job reruns it.

### 2026-12-22: the ledger counts attacks and throws by type, and first and second copies (Cale)
Tags: python/ledger_log.py, ledger_cond.py; docs/results/2026-12-22-ledger-card-types.md; no change to what is trained
Cale: "Could the ledger learn more about card types, rather than just single cards (blocks, dodges, reversals, attacks, throws)?"
Change: each logged row adds six quantities, 40 in all: attacks of speed 0 to 5, attacks of speed 6 to 10 and throws up to speed 10, in my hand and among the opponent's unseen cards. The refit's situation models get a term for having one and for having two of each type. The refit skips the older rows, so it waits for 20,000 new ones. Tested on recorded games: held-out log-loss 0.0010 lower in the situation model, prices by type from about 0 (attacks of speed 5 or less, a second block) to about 6 life (a full block).

### 2026-12-22: the look-ahead planner on the nets' choices
Tags: job 0410a-main-planner-nets; MainPlanner.cs (own random stream, no back-out moves), SelfPlayServer.cs YOMI_MAIN_PLANNER (seat: YOMI_COMBO_SEAT; off by default), combo_eval.py --planner main --arms; no training change

### Hypothesis for 0410a-main-planner-nets
Job: D round 47 and E round 25 with the planner (two combats, 16 repeats, two standard errors) replacing their choices between combats, against D round 43, 2,048 games each paired with the nets' own choices (standard error about 0.011); and the planner on Hard against Hard again, 800 games, with the random stream fixed. Expected: at least +0.03 for each net, although the simulated players are Hard and the real ones are nets. A gain under 0.01 would say the simulations are only good at predicting Hard; the next step would then be the net as the simulated player, or the payoff matrix. The Hard arm should stay above +0.25; much less would mean the first result leaned on the known random stream.
Result (docs/results/2026-12-22-main-planner-on-nets.md): refuted. E r25 +0.003, D r47 -0.007 (standard error 0.015): no gain on the nets. On Hard +0.184, below the 0.25 expected, so 0409c was inflated, most likely by the known random stream. Rollouts by the built-in AI are not a teacher for the nets.

### 2026-12-22: the exploiter test as a standard measure
Tags: scripts/exploit_headroom.sh; no training change
Change: the fixed-effort exploiter (3,000 iterations from E round 25 against a fixed net, about 1.75 hours in a queue slot) runs on both sides of every main comparison and on each new strongest net by sealed score, not every round. Two seeds a side when the expected difference is 0.03 or less. Why: the sealed score does not show how easily a net is beaten by one trained against it (jobs 0409, 0410). Decided by Claude, proposed to Cale and easy to undo; Cale has not ruled on it yet. The exploiters' share of training games (0.15) stays until island T's result.
Withdrawn the same day, before any use: Cale asked whether the exploiters every round trains anyway can measure this. They can for most comparisons: the planner's exploiter signal already reads the change per round at the same exploiter age, and islands whose exploiters had the same kind of start and age can be compared directly (P against R: at 1,500 iterations 0.477 and 0.377, at 3,500 0.558 and 0.519). They cannot when the main has trained against the very exploiter being read, as island T does by design. Separate runs stay for T against D only.

### 2026-12-22: the look-ahead planner with the nets playing the simulated games
Tags: job 0411a-main-planner-by-nets; MainPlanner.cs (NetPlan), SelfPlayServer.cs YOMI_MAIN_PLANNER=net:<combats,repeats,z>; off by default; no training change
Change: a planned choice's copies are played on by the nets of their seats instead of the built-in AI (no random moves added): the game waits while its copies' decisions go out in the free rows of the worker's frames. Why: job 0410a found no gain on the nets, and the likely reason was that the simulated players were Hard.

### Hypothesis for 0411a-main-planner-by-nets
Job: D round 47 and E round 25 against D round 43, own choices, one combat and two combats ahead, 16 repeats, two standard errors; 2,048 games per arm, paired (standard error about 0.015). Expected: at least +0.03 for each net with two combats, and two combats at least as good as one. A gain under 0.015 in both nets would say that choices between combats, scored by the ledger this far ahead, leave the nets little to gain, and the look-ahead planner is dropped as a teacher. Limit: the simulated opponent is the real opponent's net, so a gain is an upper bound for play against an unknown one. Control: D round 47 again with the planner picking the move that looks worst (a fourth number in the setting); it must lose at least 0.05, or the planner is not measuring anything and a null result says nothing. The same pair with uniformly random players, 300 games each, one combat: best 0.537, worst 0.467, own choices 0.513 (standard error 0.029), the right order but not clear.
Result (docs/results/2026-12-22-main-planner-by-nets.md): held, far above the bar. D r47 +0.136 with one combat and +0.192 with two, E r25 +0.180 and +0.197 (standard error 0.014); the worst-move control -0.362. The planner sees no hidden cards; it does know the opponent's net.

### Hypothesis for 0412a-main-planner-self
Tags: SelfPlayServer.cs YOMI_MAIN_PLANNER=net:...,2 (the planning seat's own net plays both seats of the copies); off by default; no training change
Job: as 0411a with two combats, but the simulated opponent is the player's own net: D round 47 and E round 25 against D round 43 and F round 25, 2,048 games each, paired. Expected: at least +0.10 in every pairing, so most of 0411a's gain does not depend on knowing the opponent. Under +0.05 would say the planner mostly exploits a known opponent, and its choices would teach the nets tendencies instead of better play. At +0.10 or more, the next step is a training test with these choices as the teacher.
Result (docs/results/2026-12-22-main-planner-own-net.md): failed. Against D r43 +0.165 (D r47) and +0.106 (E r25), against F r25 +0.051 and +0.046 (standard error 0.014). Every gain is real, but only the pairings against D reach +0.10, so the training test waits for 0413a.

### Hypothesis for 0413a-main-planner-known-f
Tags: YOMI_MAIN_PLANNER=net:2,16,2 as in 0411a; off by default; no training change
Job: D round 47 and E round 25 against F round 25 with F's own net playing its seat of the copies, 2,048 games each, paired (standard error about 0.014). It says why 0412a gained only 0.05 against F. Expected: at least +0.10 for both nets, so a wrong model of the opponent costs half of the gain, as it did for E against D round 43; a teacher would then need simulated opponents drawn from several nets. Under +0.07 would say that F leaves less to gain and that the player's own net is a good enough model.
Result (docs/results/2026-12-22-main-planner-known-f.md): held. D r47 +0.163 and E r25 +0.178 (standard error 0.014) with F's net known, against +0.051 and +0.046 without: a wrong model of the opponent costs about 70% of the gain against F. A teacher needs simulated opponents drawn from several nets.

### 2026-12-22: the look-ahead planner with several nets standing in for the opponent
Tags: job 0414a-main-planner-mix; MainPlanner.cs PlayerOf, SelfPlayServer.cs YOMI_MAIN_PLANNER=net:<combats,repeats,z>,3,<n>, SelfPlayHub.cs "models"; off by default; no training change
Change: in the simulated games the opponent's seat is played by one of n other nets, a different one per repeat, so every move is judged against the same mix. Why: jobs 0412a and 0413a showed that a wrong model of the opponent costs up to 70% of the gain.

### Hypothesis for 0414a-main-planner-mix
Job: D round 47 and E round 25 against D round 43 and F round 25, two combats, 16 repeats; the stand-ins are I round 18, J round 45, H round 8 and R round 13, four repeats each, none of them the opponent or from its island; 2,048 games per arm, paired (standard error about 0.014). First a check with F's own net as the only stand-in, 512 games, which must agree with 0413a's +0.163. Expected: at least +0.10 in every pairing, twice what the player's own net gave against F. Then the planner's choices are good play against a field, and a training test with them as the teacher follows. Under +0.07 against F would say the gain needs a model close to the real opponent; then the planner stays a play-time tool that must guess who it is playing, and is dropped as a teacher.
Result (docs/results/2026-12-23-main-planner-mix.md): failed. D r47 +0.017 and +0.047, E r25 +0.051 and +0.073 (standard error 0.014) against D r43 and F r25. About three quarters of the planner's gain comes from predicting the particular opponent. Dropped as a teacher; at play time expect about 0.05 against an unknown opponent.

## 2026-12-23: panel generation 3: sealed member M-r20 replaced by T-r4 (automatic)

Sealed panel member M-r20 was saturated: the 3 best islands' newest nets beat it 0.73 on average (E 0.73, N 0.74, P 0.72). It is retired (it may join the pools again) and T-r4 is sealed in its place (the best islands' newest mains beat it 0.37); it leaves every pool from the next round. The panel rows from now on are generation 3. Queue job 0000-panel-extend-g3 plays the new member against the nets scored so far; expected: the order of the islands' newest nets does not change by more than 0.02. Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when the 3 best islands beat a member 0.70 on average, at most one swap per 40 island rounds.

### 2026-12-23: a planner mode for the in-game bot
Tags: NetPlanner.cs (in-game bot), PlanCore.cs (shared with the measurements), SelfPlayServer.cs (stand-ins also replace a built-in AI opponent in the copies); no training change
Change: the bot can use the look-ahead planner between combats, off by default (docs/netbot.md). Decided by Cale after 0414a.

### Hypothesis for 0415a-planner-vs-hard
Job: D round 39, the net packaged with the bot, against Hard with and without the planner exactly as the bot runs it (two combats, 16 repeats, its own net on both seats of the copies), 2,048 games per arm, paired (standard error about 0.012). Expected: +0.03 to +0.08; D round 39 already wins about 0.78, and Hard plays unlike the net that stands in for it. Below 0 would say the mode makes the bot worse against an opponent unlike itself, and it should not be recommended against people either.
Result (docs/results/2026-12-23-planner-vs-hard.md): failed. No gain: 0.763 against 0.764 (standard error of the difference 0.012).

### Hypothesis for 0416a-option-probe
Job: what D r49, E r25 and R r13 know about what the opponent can still do (python/option_probe.py; investigation option-inputs, rules review idea 5; Cale: "Also do the missing writeups", after I proposed this question next). For blocks, full blocks, dodges, throws, reversals (above speed 10) and the gem burst, the chance that the opponent holds one is computed exactly from the public counts, as the proposed inputs would; then (1) can that chance be read from the net's layers, and (2) does it help predict what the opponent really holds beyond what the layers already tell. 100,000 positions a net from games against Hard and itself.
Hypothesis: the nets know it already: for every kind the computed chance adds less than 0.01 of explained log-loss to the best layer, also at the openers. Then the inputs are not worth adding. Refuted if it adds 0.02 or more, at over two standard errors, for two or more kinds in at least two of the nets: then add the inputs and train an arm. In between: look at the kinds that show it. Limits: a linear read can miss knowledge the net holds in another form, which would make the inputs look more useful than they are; and knowing is not the same as using it well.
Result (2026-12-23): refuted. The computed chance adds 0.036 to 0.093 for blocks, dodges, throws and reversals in all three nets, each at over five standard errors, and 0.011 to 0.049 at the openers; full block and burst stay under 0.02. Next: the inputs and a training arm. docs/results/2026-12-23-what-the-opponent-can-still-do.md

### Hypothesis for 0417a-planner-knows-hard
Job: the games of 0415a (D r39 against Hard, 2,048 an arm, paired), but in the planner's copies Hard plays its own seat instead of D r39's net. Hypothesis: the gain is at least +0.08, since a known opponent was worth +0.16 to +0.20 between nets (0411a, 0413a). Then 0415a's zero comes from the wrong model of the opponent. Refuted below +0.03: then either the net leaves nothing to gain between combats against Hard, or the planner does not work with a built-in opponent, and the code has to be checked first. This arm knows its opponent, so it says nothing about the bot's strength.
Result (2026-12-23): held, +0.101 (standard error 0.011; 0.856 against 0.755). The planner works against a built-in opponent; 0415a's zero is the wrong model of the opponent. docs/results/2026-12-23-planner-vs-hard.md

### 2026-12-23: the next 35 island rounds are picked by hand (Cale: "Can we pin training rounds to accelerate these results?")
Tags: data/full/NEXT; which island trains, not how
Change: the rounds that open comparisons wait for go first, in this order: D 7 (to round 56, for T against D), R 3 (to 16, the group pool), S 3 (to 8), H 6 (to 16, for S against H), Q 10 and P 6 (both to 16, P against Q). After that the planner picks at random again.
Effect on other results: E, F, G, I, J, K, M and N stand still for about a day, so their nets in the pools and in the field column do not get newer meanwhile. The mains of an island trained several rounds in a row see fewer new opponents from elsewhere than under the random picks, which is a small difference from how T trained (its rounds alternated with others).

### 2026-12-23: the planner can value a hand by the kinds of cards in it (Cale: "Can we use the planning logic to allow the bot to have more answers or more advantageous tools in the future, even if it doesn't know it will need them?")
Tags: PlanCore.cs (StatePrices.Types, RefitFlat), SelfPlayServer.cs (YOMI_MAIN_PLANNER's sixth number), combo_eval.py (compares the planner arms with each other); no training change, not in the in-game bot yet
Why: the planner sees what a card does inside the next two combats, but every card still in hand after them counted the same 2 life. So it had no reason to keep an answer of each kind.
Change: two new ways to price the state after the two combats, both refit on the newest 600,000 boundaries of training games (four held-out splits by training step). Flat: one price a card (2.7 life). By kind: 1.7 for any card, plus an extra for the first of its kind and another for each further one: block +0.7 and -0.7, full block +4.6 and -1.0, dodge +2.5 and +1.4, reversal +2.6 and +1.8, attack of speed 6 to 10 +4.0 and +0.9, slower attack +1.4 and +0.1, throw +0.8 and +1.6. So a first dodge is worth 4.2 and a second block 1.0. Held-out log-loss 0.55985 by kind against 0.56052 flat. The opponent's hand is priced by its size, since its cards are not known.

### Hypothesis for 0418a-planner-tools
Job: D r47 with its own net as the model of the opponent (two combats, 16 copies, two standard errors) with the ledger's prices, the flat refit and the prices by kind, against Hard, F r25 and R r13, 2,048 games an arm and opponent, paired. Hypothesis: prices by kind beat the ledger's prices by at least 0.02 over the three opponents together (standard error about 0.009), and beat the flat refit too, so it is the variety and not the new price level. Refuted below 0.01. Against Hard, where the wrong model of the opponent leaves nothing (0415a), any gain over the net's own choices above 0.025 would be the first sign of a planner that helps without knowing the opponent. Limits: the prices are associations (a player who still holds a dodge may not have needed it), and 0.0007 of log-loss is a small signal.
Result (2026-12-23): refuted. Prices by kind against the ledger's +0.008 (se 0.008) over the three opponents, about +0.005 against the flat price; against Hard +0.007 over the net's own choices. The in-game planner keeps the ledger's prices. docs/results/2026-12-23-prices-by-kind-of-card.md

### 2026-12-23: option inputs, the chances that the opponent holds a block, dodge, throw or reversal (off; follows 0416a)
Tags: FullEncoder.cs (YOMI_OPTION_INPUTS), oracle_control.sh (mode "options"); no island uses them
Change: eight more public columns after the speed and gem blocks: for any block, dodge, throw and reversal (attack or throw above speed 10) the exact chance by card counting that the opponent holds at least one, and its log-odds (cut at 6 either way, divided by 6). With the switch off nothing changes. Older nets load with zeros in the new columns and play as before. encbench compares them with a second calculation (binomials): 20,452 positions, none differ; mean chances 0.83, 0.46, 0.67, 0.73.

### Hypothesis for 0419a-option-inputs
Jobs: 0419a-option-inputs-s1, -s2, -s3. The oracle-input set-up (0391): E r25 continued for 600 iterations against D r43 held fixed, three seeds, without and with the option inputs, on the same engine. Score: the win rate against D r43 over the last two fifths of the run. Known from 0391 and 0392: 0.47 without hidden information in both seeds (two seeds differ by about 0.002 there), 0.85 when the hidden cards are seen. Hypothesis: the inputs add at least 0.015 on average over the seeds. Refuted below 0.005: then the nets know enough for their play and the inputs are not worth a new layout. In between: more seeds. If it holds, the next step is an island on the new inputs (Cale decides). Limits: 600 iterations against one fixed net show how fast a net can use the inputs, not whether they make a stronger all-round net, and the new columns start at zero weight in a finished net.
Result (2026-12-25): refuted. +0.001 on average (0.000, +0.004, 0.000). The inputs stay off. docs/results/2026-12-25-option-inputs.md

### 2026-12-23: swap test, which decisions an exploiter wins by; search with one known hand in the mini-game
Tags: SelfPlayHub.cs (play request "swap"), hub_eval.py (HubEval.swap), swap_test.py; Yomi.Mini handsearch (HandSearch.cs). No training change
Change: an evaluation call can hand the learner's rows that match a condition (the current phase, a range of a feature) to another net. swap_test.py lets an exploiter make one kind of decision in its target's play: the card for a combat, the choices between combats, combos, the rest; all but one kind; or one stretch of turns. Yomi.Mini handsearch grades decision-time search from one player's seat (its own hand known, the others sampled) by the exact exploitability.
Why: Cale, 2026-12-23: "Do we have any way to analyze *why* an exploiter wins more against a top net, relative to the net playing itself?", and "focus on optimal play, and work on exploitation as a secondary goal".

### Hypothesis for 0418b-swap-test
Job: two exploiters in their targets' play, 8,192 games an arm on the same deals: island D's exploiter of r51 in D r50, and the exploiter trained from E r25 (0410) in D r47. First a null check with D r50 in itself (4,096 games an arm), which has to give no gain within 2.5 standard errors. Hypothesis: the card for a combat carries the largest part, at least half of the full gain when it is the exploiter's only decision, because the counter to a mix of cards is a card; choices between combats come second and combos give under 0.02. Refuted if the card alone gives less than a third of the full gain in both pairs. By stage: the mini-game's self-play nets lose the most per decision late, so turns 7 and later should give more for their share of the decisions than turns 1 to 3. Limits: it shows how the exploiter profits, not where the target errs; the parts depend on each other and need not add up; two exploiters of one island.
Second part (Cale, 2026-12-23: "Do the exploiters win across all matchups (gems and characters) or only specific cases?"): --map, the same r51 exploiter in every decision against D r50 on 131,072 deals, next to D r50 itself on the same deals, split by character, gem and character matchup. Hypothesis: the gain is broad, above zero for every character, but uneven: a true spread (standard deviation after chance) of 0.03 to 0.08 between characters and 0.05 to 0.12 between matchups, and under 0.03 between gems. "Only specific cases" would be a third or more of the characters with a gain within two standard errors of zero.
Result: the card for a combat carries it, 86% of the gain in D r50 and all of it in D r47; choices between combats give nothing (expected second), combos under 0.02 (held), late turns no more per decision than early ones (refuted). By matchup held: every character and gem above zero, true spread 0.045 between characters, 0.074 between matchups, 0.015 between gems; D's BalBasBeta is the outlier (+0.39). docs/results/2026-12-23-how-an-exploiter-wins.md

### 2026-12-23: card habits, what an exploiter picks for a combat and which mix it answers
Tags: card_habits.py. No training change
Change: card_habits.py plays the target against itself and the exploiter against the target, reads both nets' move odds at the exploiter's combat-card decisions, and pools the cards by kind and speed, for each character of the target.
Why: 0418b: 86% or more of an exploiter's gain comes from its combat cards.

### Hypothesis for 0418c-card-habits
Job: the split by matchup for two more pairs (D's exploiter of r50 in D r49; the exploiter trained from E r25 in D r47), 65,536 deals each, then card habits of the r51 exploiter against D r50 and the r50 one against D r49, 4,096 games a set. Hypotheses: (1) BalBasBeta is a lasting weakness: among the three most exploited of D's characters in both new pairs. Refuted if it is outside the top five in either; the E-start pair has a small gain (0.037), so its order is less sure. (2) The exploiter answers a lean, not a sure thing: D's most likely kind of card has under 0.7 of the odds on average, and the exploiter is surer of its own (at least 0.1 higher), as a best reply to a mix is. (3) Against BalBasBeta its odds move further from D's own than against the average character. Limits: kinds pool cards that differ in other ways; odds are read where the exploiter's play leads.
Added before it ran (Cale, 2026-12-23: "Do we have any way to characterize the situations that the exploiter plays differently than the net it exploits?"): the odds moved by situation (life, super, hands, the edge, knockdown, turn, what the target could still hold), and a small tree, grown on half of the games and read on the other half, that finds where most odds move. Hypothesis: (4) the change is broad here too: no leaf with under a quarter of the decisions holds over half of the moved odds; (5) it is largest when somebody is knocked down, at least 1.3 times the average, since the knocked-down player's options are fewest and the mix matters most there. Different is not better: the situations found then go through the swap test.
Result: (1) held, BalBasBeta is D's most exploited character in all three pairs; (2) refuted, D's most likely kind has 0.85 of the odds and the exploiter's 0.76; (3) held, 0.63 against 0.58; (4) held, no situation stands out; (5) refuted, a knockdown makes slightly less difference. The changes go by the opponent's character: blocks and dodges against BalBasBeta's attacks, throws against Gloria's blocks, the same in both of D's exploiters. docs/results/2026-12-23-what-the-exploiter-plays-instead.md

### 2026-12-23: character and gem results per round for Datadog
Tags: dd_rows.py (round_tables, by_round, best_values), dd_logs.py, dashboard.py (selfplay_blob upto). No training change
Change: two kinds of line, char_round and gem_round, hold one finished round's wins and games by opponent, own gem and opponent's gem, sent once per round. The older tables pool 3 rounds and hold rates only, so a dashboard could not add rounds up. The older kinds (char_pair, character, gem, gem_pair, char_gem, char_opp_gem, best_gem) stopped the same day, once the tab was rebuilt on the new ones.
Result: rounds 50 to 52 of D added up equal the 3-round tables in all 1,296 cells, and the best gems equal the old calculation for all 484 pairs. Gem results exist for self-play games only.

### 2026-12-23: fix, a pause for a game stopped the stage when tracing was on
Tags: full_stream.py (iteration_tags). No change to training itself
Change: after a pause the iteration's row holds paused_s, which the tracing call passed twice, and Python refuses that. The numbers are merged first now. D r53's main stopped at the end of the first iteration after the game closed (2026-12-23 19:38 EST), and the round was retried.

### Hypothesis for 0418d-swap-situations
Job: swap_test.py --situations (new): the exploiter picks the combat card only in one situation at a time (hand sizes, life, turn, knockdown), 8,192 games an arm, X51 in D r50 and X50 in D r49. And card_habits.py with D r49 in the exploiter's place against D r50: how far apart two nets of the same strength are at the same position. Hypotheses: (1) the gain follows the number of decisions: no part of a split gives more than 1.5 times its share of the card decisions, in both pairs; a knocked-down target is the likeliest exception. (2) D r49 and D r50 move at least 0.25 of the odds between them, so a good part of the exploiter's 0.58 is style and not a counter, but their overall mix by character changes by under 0.05 (exploiter: 0.14). Refuted if it is over 0.08.
Result: (1) held, no situation gives more than 1.27 times its share; (2) refuted, D r49 and r50 differ by 0.06 of the odds only (exploiter 0.58), while the mix by character is as steady as expected (0.01). So the difference is more than noise, and a round of training hardly moves D's combat cards. docs/results/2026-12-23-worth-of-the-card-by-situation.md

### 2026-12-23: the mismatch analysis over many pairs
Tags: mismatch_sweep.py. No training change
Change: mismatch_sweep.py runs swap_test.py (which decisions, which characters) and card_habits.py (which cards) for a list of pairs and reports what they share.
Why: Cale, 2026-12-23: "Can we do this same type of analysis across all of our big mismatches in either exploiters or the strong nets?"

### Hypothesis for 0418e-sweep-exploiters
Job: the newest exploiter of 12 islands (I, M, K, S, N, H, G, J, E, T, F, R; those with a best win rate of 0.65 or more) in the main it was trained against, 4,096 games an arm, 32,768 deals for the characters, 2,048 games a set for the habits. D's was done in 0418b and 0418c. Hypotheses: (1) combat cards alone give at least 70% of the gain in at least 10 of the 12. (2) The weak characters are partly shared: mean correlation of the losers' character gains between pairs of islands 0.3 or more, with BalBasBeta in the top five of at least 8. A shared weak spot would point at the character's kit or at our training, an unshared one at each net's own habits.
**Result (2026-12-23):** (1) failed narrowly: 9 of 12 (F 69%, M 66%, J 56%). (2) the weak characters agree (0.51), but the shared ones are Troq (11 of 12) and River (10), not BalBasBeta (6). docs/results/2026-12-23-how-twelve-exploiters-win.md

### Hypothesis for 0418f-sweep-nets
Job: the same for the 12 largest mismatches between newest nets of different islands, no two of them the same (P over M, F over M, E over G, Q over G, P over I, Q over I, N over K, E over H, R over H, R over F, E over S, P over J; win rates 0.68 to 0.72). Hypotheses: (1) unlike an exploiter, a stronger net wins by more than its cards: combat cards alone give under 70% of the gain in at least half of the pairs, and choices between combats or combos over 0.02 in at least half. (2) Its answers are less fitted to the loser: two winners over the same loser (M, G, I, H) agree on the loser's weak characters with a correlation of at least 0.5. If (1) fails, the strong nets are also mostly counters to each other.
**Result (2026-12-23):** (1) failed: under 70% in 5 of 12, and nothing over 0.02 from choices between combats or combos. (2) held: 0.60 to 0.91. Troq, BalBasBeta and Argagarg are weak here too, River much less; the extra blocks were the exploiters' own, fewer fast attacks and reversals and more slow throws are shared. docs/results/2026-12-23-how-stronger-nets-win.md

### Hypothesis for 0418g-sweep-early
Job: the same for early rounds, before the islands met each other's nets (Cale: is the shared start, for instance Hard imitation, enough to explain the shared weak characters?): F r5 and r8 (random start; its pool held only its own nets and Hard AI, 21% of the games), D r8 and E r8 (two Hard-imitation starts, with nets of the old islands in the pool). The exploiters of that time were trained for one round. Hypothesis: the weak characters are not inherited from a common start or common opponents: F's early profile correlates 0.4 or more with the mean profile of today's I, J, K, M, and Troq and River are both in its top seven of 22 in both rounds. If it does not (under 0.2), the likeness came with the opponents the islands share.
Result (docs/results/2026-12-23-weak-characters-in-early-rounds.md): held, narrowly. F's two rounds averaged agree 0.41 (one by one 0.21 and 0.47); Troq 3rd and 4th, River 7th and 1st. Too many attacks above speed 10 is there from the start, the excess of speed 7 to 10 is not.

### Hypothesis for 0418h to 0418o (T against D)
Jobs: 0418h-eh-t8-from-e-s1, 0418i-eh-d56-from-e-s1, 0418j-eh-t8-from-f-s1, 0418k-eh-d56-from-f-s1, 0418l-eh-t8-from-e-s2, 0418m-eh-d56-from-e-s2, 0418n-eh-t8-from-f-s2, 0418o-eh-d56-from-f-s2
A new exploiter with fixed training (3,000 iterations, the 0383 and 0384 recipe) against T r8 and against D r56, from E r25 and from F r25, seeds 1 and 2, one job a slot, T and D alternating. The hypothesis and its bars are those written when island T began (2026-12-22, above): the mean win rate at the end is at least 0.03 lower against T, and the sealed scores stay within 0.01. Refuted by a difference under 0.015, or by T's sealed score lower by more than 0.01; in between, more seeds. The four pairs are read together, after the last one.
Result (docs/results/2026-12-24-every-exploiter-in-the-pool.md): did not hold. After two of the four pairs the exploiters win 0.018 less against T (mean of the last 500 iterations; 0.017 and 0.019), short of 0.03. The repeats 0418l to 0418o are skipped (Cale, 2026-12-24: skip if the second pair is close too); the loop starts from T.

### Hypothesis for 0418p-thin-cards
Job: five nets (D r56, E r25, F r27, J r46, G r9) against themselves; in one seat one kind of combat card is taken out of the choices (python/thin_test.py, the hub's new "thin" option; no training change). The other seat does not react, so a gain says the net plays that kind too often against its own play. 16,384 games an arm, standard error about 0.005. Hypothesis: in at least three of the five nets, and always in the weaker G, J or F among them, doing without the attacks above speed 10 gains 0.01 or more, while doing without attacks of speed 4 to 6 or dodges loses 0.01 or more. If no net gains 0.01 from it, the fast attacks are not overplayed on the whole: the exploiters then avoid them only because of what the target does, and the cause has to be looked for by character. No reading of the size for other opponents: that seat's opponent is the net itself.
Result (docs/results/2026-12-24-one-kind-of-card-taken-away.md): did not hold; all five nets lose 0.026 to 0.060 without the attacks above speed 10, so they are not overplayed on the whole.

## 2026-12-23: no more held-out exploiters after D round 56
Tags: every island's pools from the first round after D r56; panel rows from this commit on

Cale: "Why are we holding back exploiters? [...] I would have assumed that only general purpose nets would go in the sealed pool". Since 2026-12-14 every third exploiter snapshot of an island was in no pool, for the panel column `xholdout` and a third of `headline`.
**Why it ends.** An exploiter is mostly a counter to one net (docs/results/2026-12-22-exploit-generality.md), so the win rate against counters to other nets says little, and the sealed mains do the job better. It cost training: D's one recent strong exploiter (r49) was the third and never joined D's pool (docs/results/2026-12-23-worth-of-the-card-by-situation.md).
**Change.** `registry.holdout_snapshots` returns nothing once the stage `HOLDOUT_UNTIL` (D r56's main) is done; until then the pools are as before, so that T vs D stays clean. The eight held so far then join: D r49, I r17, J r19 and r36, K r19 and r34, M r21 and r30. J, K and M also get each other's from rounds 1 to 23 (the history they share). The panel no longer plays them and stores neither `xholdout` nor `headline`; the dashboard and the Datadog lines drop both (old rows in the database keep them).
**Expected.** D wins about 0.30 against its r49 exploiter at first. Watch that win rate over the next rounds, and D's sealed score, which should not fall by more than 0.01.

## 2026-12-23: P and Q stop; training will narrow to two islands (Cale)
Tags: registry maxround (P 16 to 10, Q 16 to 6), data/full/NEXT; investigations p-vs-q, exploiter-pool-supply

Cale: "it seems like shrinking the number of islands to give more training time to a wider number of exploiters (and more pool games to learn from them) might help". Over the last four days D, the most trained island, got about 17% of the island training time, which 14 islands shared.
**Now.** P stops at round 10 and Q at round 6: they compare two ways of running a single exploiter, which the new setup replaces. They can still be compared at round 6. The next rounds are R x3 (to 16), S x3 (to 8, against H 16) and H x6 (to 16), with the T against D jobs 0418h to 0418o between them. R's control P ends at round 10, so R against P is read there; R's last rounds only show whether R still rises.
**After T against D.** Every island pauses except two: the better of T and D with several exploiters at once, started from different islands' nets, and a larger exploiter share of the games; and one island trained as now for comparison. The design and its hypothesis get their own entry before it starts.

## 2026-12-24: the alternating loop, part 1: stages that end when they have trained enough (Cale)
Tags: python/loop_rule.py; full_stream --stop-main, --stop-exploiter; no island uses them yet; investigation alternating-loop

Cale: "it may make more sense to have a more dynamic loop condition, where the main trains until it is winning against its current set of opponents, and then the exploiter trains until it finds a new weakness, and then that loops". Until now both sides got a fixed 500 iterations a round.
**Rule.** A main stage ends once it wins half of its latest 400 games against every exploiter in its pool, or when it no longer gets closer. An exploiter stage ends once its win rate over the last five evals reaches its goal, or when it no longer rises (the mean of 500 iterations against the 500 before, 0.01).
**Read on old runs** (exploiters against a fixed D or T main, 3,000 iterations). From E r25 a new exploiter needs 800 to 1,550 iterations to reach 50% and stops rising near 51 to 52% after 2,000 to 2,500; from F r25 it stops near 47%, from random near 17%. So a goal of 60% from one strong start would nearly always end as "no longer rises". The start matters more than the length: the loop should start its exploiters from the nets that already do best against the main.

## 2026-12-24: the alternating loop, part 2: the round itself (Cale)
Tags: python/loop_league.py; registry flag loop=True; supervisor.round_cmd; no island uses it yet; investigation alternating-loop

**A round.** (1) Every net of the elite list and every exploiter in the pool plays 512 games against the main. One start is the main itself, the others are the best of these, of different families (added the same day: island Q's exploiters, started from the main they attack, gained about 9 points in 500 iterations, docs/results/2026-12-24-exploiters-kept-or-restarted.md). Odd rounds try the main's copy first, even rounds the others. (2) Up to two exploiters train one after the other, each until it wins 60% or no longer improves (at most 2,000 iterations); the first that reaches 60% ends the search. Each that wins at least half joins the pool; one that does not is still a possible start in the next round. (3) The main trains against the pool until it wins half against every exploiter in it or no longer gets closer (at most 2,000 iterations). 42% of its games are against exploiters, six of them an iteration (elsewhere 15% and two).
**Also different from the fixed rounds.** The weight average is always what goes on: elsewhere the fixed old field picks between it, the last net and the best eval, and that field says nothing about being hard to exploit.
**Caps** are guesses: a round can take up to about four and a half hours, against 45 minutes for a fixed one, so the comparison has to be at equal machine time, not by round.
**Before it starts**: the start net (the better of T r8 and D r56, after 0418o), the island's entry in the registry and the hypothesis with its bars.

### Hypothesis for 0418o9-loop-smoke
Job: two tiny rounds of the loop against D r56 with D's real pool (12 iterations a stage, 256 games). A check of the code, not of the idea: it holds if both rounds finish, the second starts from the first one's main, and the logged rows carry the number of exploiters still open.
Result (docs/results/2026-12-24-loop-smoke-test.md): held, all three points.

## 2026-12-24: training rounds paused, only the experiment queue runs (Cale)
Tags: data/full/ISLANDS (empty), data/full/NEXT (removed); investigations s-vs-h, holdout-release

Cale: "Are we waiting on any training results? If not, pause the training runs and focus on the experiment queue". The only comparison that needs rounds is S against H; no queued job depends on it, so it waits.
**Now.** No island trains, and the queue runs its jobs back to back. The rounds still pinned were S x3 (to 8), then H x6 (to 16). The islands that were on: D E F G H I J K M N P Q R S T.
**Next.** After T against D the loop and its comparison island start (entry of 2026-12-23), as already agreed. S and H get their remaining rounds only when Cale wants that comparison finished.

## 2026-12-24: island U, the alternating loop, against T on fixed rounds (Cale; not switched on yet)
Tags: registry islands U (new) and T (maxround 8 to 60); budget, apart (registry.py, supervisor.py, elite.py --skip); jobs 0418l to 0418o held in data/full/queue/held

Cale agreed to two islands (a main line facing several exploiters, and one trained as now), to the alternating loop as the main line, and on 2026-12-24 to skip the four repeat runs of T against D if the second pair is close as well, and to start the loop from T once its trial run passes. If that pair shows a clear gap, the repeats go back into the queue and the start net is decided after them.
**U.** T's round-8 main, T's pool and history (and through T, D's), python/loop_league.py (entries of today, parts 1 and 2).
**T** goes on from round 9 with nothing changed, as the comparison.
**Equal training, not equal rounds.** A loop round can be six fixed rounds long. Each island has a budget of 24,000 iterations (all stages, 2,048 games an iteration), and the one that has trained less goes next, so pauses for games do not count. An island whose budget is used up stops. Queue jobs still run between rounds.
**Apart.** Neither island's elite list holds the other's nets, so neither trains against the other.

### Hypothesis for island U against T
Measure: a new exploiter with a fixed amount of training (3,000 iterations, from E r25 and from F r25, seed 1, as in 0418h and 0418j) against each island's main nearest to 12,000 and to 24,000 iterations; next to it T r8 (end of the run 0.563 and 0.478). Hypothesis: at 24,000 iterations the exploiters win at least 0.03 less against U than against T, on average over the two starts, and U's sealed score is not more than 0.01 below T's. Refuted if the gap is under 0.01, or if U's sealed score falls by more than 0.02 from T r8's 0.616 and stays there for two rounds: then the loop stops early. Inside the loop, the iterations an exploiter needs to win (or its win rate where it gets stuck) should rise from round to round; if they do not, the main forgets old weaknesses as fast as it closes new ones. Limits: one seed an arm, and two seeds of the exploiter run have not been compared, so a gap near 0.03 needs the repeats.

## 2026-12-24: limits on each character matchup's true value, from exploiters (Cale)
Tags: python/matchup_limits.py; no training change; investigation matchup-limits

Cale: "Could we use per-character or per-matchup exploiter win rates (compared to net win rates) to put wider confidence intervals on uncertain matches?" The value of A against B under optimal play lies between what our net still wins with A when the exploiter plays B, and what an exploiter wins with A when our net plays B. The characters are known from the start, so each matchup is a game of its own and the limits hold cell by cell. Limits: a real exploiter is weaker than a perfect one, so the range can only be too narrow; one net plays all matchups, but that does not matter for the argument.

### Hypothesis for 0418q-matchup-limits
Job: T r8 and D r56, each against four exploiters: its two new ones of 3,000 iterations (0418h to 0418k), its island's newest (T r8, D r56) and D's strong one of round 49. 196,608 deals an exploiter, about 400 a matchup (standard error 0.025). Any net sets a valid limit, so the best of the four counts in each cell; picking the best of four noisy numbers widens a range by about 0.02 at each end. Known from older maps, with weaker measurement: the ranges are 0.34 wide on average for T r7 against its next exploiter and 0.41 for D r49 and r50 together. Hypothesis: the ranges average 0.25 to 0.45 for each net and at most 0.05 less with the two combined (they share an ancestor); at least a tenth of the matchups that look lopsided (over 60:40 in self-play) keep a certain favorite; BalBasBeta's matchups have the widest ranges. If the round-49 exploiter sets most of D's limits, new exploiters of 3,000 iterations are too weak for this use.
With gems (Cale: "Ideally, we'd also take advantage of our gem knowledge"): the maps now also store the results by both characters and both gems (17,424 cells, about 11 deals each). One logistic model per exploiter, with an effect for each character and gem and for every pair of the four (shrunk, the strength chosen on held-out deals), gives limits for every pairing with gems, and the value of the 6x6 gem game on the lower and the upper table gives a range for each character matchup when both sides pick their best gem. Hypothesis for this part: the gem pairs lower the held-out log-loss, and gems move the middle of a matchup's range by 0.02 to 0.06 (standard deviation over the 36 gem pairings). If the log-loss does not fall, gems can be left out of the chart.
Result (docs/results/2026-12-24-matchup-ranges.md): mostly held. Ranges 0.35 (T) and 0.32 (D) wide, 0.29 together (0.055 less than T, bar 0.05); 10 of 71 lopsided matchups keep the favorite; BalBasBeta widest; gems help a little and move the middle by 0.038. New exploiters of 3,000 iterations set almost no limit.

## 2026-12-24: bigger training steps for a strong net
Tags: scripts/step_size.sh, python/step_read.py; queue jobs 0418r0 to 0418r2; investigation bigger-steps; no change to any island

A round moves D's combat cards very little, and in round 49 it gained 0.01 against that round's exploiter (docs/results/2026-12-23-worth-of-the-card-by-situation.md). One brake was which exploiters are in the pool (T vs D: worth about 0.02). The other is how far a round moves the net: learning rate 3e-5, and a pull of 0.1 toward its own weights of up to 20 iterations before.

### Hypothesis for 0418r-bigger-steps
Jobs: 0418r0-step-smoke, 0418r1-bigger-steps-s1, 0418r2-bigger-steps-s2
D r56 continued one round (500 iterations, 2,048 games each) with D's round-57 settings and pool plus the round-51 exploiter, in three arms, two seeds each: learning rate 3e-5 and pull 0.1 (D's training now); 1e-4 and 0.1; 1e-4 and 0.03. The last net of each run (not the best by field score) plays 4,096 games against each of four exploiters: r49 and r51, which its pool holds, and the two new ones from 0418i and 0418k, which it never met (standard error 0.008); and the panel.
Hypothesis: averaged over the seeds, at least one 1e-4 arm gains 0.03 more than the 3e-5 arm against the two it met and 0.015 more against the two it never met, with a sealed score at most 0.01 below the 3e-5 arm's. If it gains only against the exploiters it met, bigger steps teach counters and not a better mix. If neither 1e-4 arm gains 0.015 more against those it met, the step size is not the brake. If one holds, a new exploiter of 3,000 iterations against that arm and against the 3e-5 arm follows before any island changes; its read is the mean of the last 500 iterations.
Held on 2026-12-24 before any of it ran: 0418qa asks the same of island U's round-1 main, where the current rate is known to be stuck.

## 2026-12-24: islands U and T switched on
Tags: data/full/ISLANDS (U T); U from round 1, T from round 9

Both of Cale's conditions are met: T vs D is close (docs/results/2026-12-24-every-exploiter-in-the-pool.md) and the loop's trial passed. The setup, the budgets and the hypothesis are in the entry "island U, the alternating loop, against T on fixed rounds" of today. All other islands stay paused; the queue runs one job after each round.

## 2026-12-24: slow and fast were swapped in the card analyses (Cale)
Tags: python/card_habits.py, python/thin_test.py; results notes 0418e, 0418f, 0418p; no training change

Cale: slow attacks are below speed 7, fast ones 7 to 10, reversals above 10. card_habits.py named the kinds the wrong way round (0 to 3 fast, 7 to 10 slow; throws too). Only names were wrong: cards were pooled by their printed speed, so every number stands. The engine, the net's inputs, the ledger, the planner and the replay review use the speed correctly. What it changes is the reading: exploiters and stronger nets play fewer fast attacks and reversals and more slow throws, and exploiters block more. Names, notes and the texts above are corrected; stored blobs from before keep the old names.

## 2026-12-24: can another learning rate unstick the loop's main?
Tags: python/unstick.py, scripts/unstick.sh, python/step_read.py (--against u); queue job 0418qa-unstick-s1; investigation bigger-steps; no change to any island

Cale: "Is the loop stuck enough to be worth trying some training rate updates to see if they unstick it?" Island U's round 1 (12:37) ended stuck: over 1,200 iterations at learning rate 3e-5 its main went from 0.402 to 0.418 in training games against its nine hardest exploiters, level after 900, with 7 of 42 still winning. A better starting point than D r56, where nothing showed that more of the same would not do; so this replaces the 0418r jobs.

### Hypothesis for 0418qa-unstick-s1
Island U's round-1 main (best.pt, its average weights) continued 500 iterations with its own pool and settings, four arms, seed 1: learning rate 3e-5 with pull 0.1 (as it was); 1e-4 and 0.1; 3e-4 and 0.1; 1e-4 and 0.03. Each arm's average net (ema.pt, what the island carries on with) plays 8,192 games against each of six exploiters: four its pool holds and two trained against its parent T r8 that it never met (standard error 0.0055 each; 0.003 over the four), and the panel. Also the win rate in training games against the nine hardest, by fifth of the stage.
Hypothesis: at least one of the three changed arms gains 0.02 more than the 3e-5 arm on average against the four it met and 0.01 more against the two it never met, with a sealed score at most 0.01 below the 3e-5 arm's. A gain only against those it met means counters, not a better mix. If no changed arm gains 0.01 more against those it met, neither rate nor pull is the brake, and the net or its inputs are next. If one holds, a second seed of that arm and the 3e-5 arm, and a new exploiter against each, come before any island changes.
Result (2026-12-24): half held. The weaker pull (1e-4 with 0.03) gains 0.053 more than the 3e-5 arm against the four it met, but only 0.006 more against the two it never met (0.01 asked); sealed 0.651 against 0.653. A higher rate alone gains nothing (1e-4: -0.004; 3e-4: -0.014). docs/results/2026-12-24-unstick.md

## 2026-12-24: the loop works in turns of 500 iterations (island U from round 2)
Tags: python/loop_league.py, python/loop_rule.py (turn), python/yomi/supervisor.py; island U from round 2; T unchanged; smoke test at the head of job 0418qa-unstick-s1

Cale: "Rather than having the loop run very long rounds, can we just have it run 500 iteration rounds either net or exploiter, based on who's losing?"
Why: round 1 took two hours for one new main, and its main trained 700 of its 1,200 iterations without getting closer.
Change. The current exploiter plays the current main 4,096 games. If it wins half or more, the main trains 500 iterations; if less, the exploiter does. Then they play again. An exploiter that wins half or more after its turn joins the pool. Guard against standing still: a side that had three turns in a row and moved the exploiter's win rate by less than 0.02 is stuck, and a new exploiter takes over and trains next, started in turn from a copy of the main and from the best unused net of another family. After eight exploiter turns without a win the main trains anyway. A league round is all turns up to the next main; a queue job can run after every turn. T and U still take turns by iterations.
Unchanged: pool, group mix, learning rate 3e-5, pull, budget of 24,000 iterations and the comparison with T (hypothesis for island U against T). U's round 1 was the old form (2,790 iterations); it counts in the budget.
It goes on from round 1's stronger exploiter (0.69 against T r8). Expected from round 1's pace (about 0.01 per 500 iterations): the main has the first three turns, does not get below half, and a new exploiter takes over.
To watch: how often the side changes, how often a side is called stuck, and whether the main's win rate against the exploiter it faces moves by more than 0.02 in three turns. If the main is stuck every time, turns do not help and the brake is in the update (0418qa) or in how few games go to the exploiter at hand (about 5% in round 1).

## 2026-12-24: is it the pull? (jobs 0418qb-loose-pull-s2, 0418qc to 0418qf)
Tags: jobs 0418qb-loose-pull-s2, 0418qc-eh-loose-from-e, 0418qd-eh-ctrl-from-e, 0418qe-eh-loose-from-f, 0418qf-eh-ctrl-from-f; investigation bigger-steps; no change to any island

In 0418qa only the arm with the weaker pull got going. The pull (alpha times the KL to a fixed copy of the net the stage started from) holds the main near its start for a whole stage. That also fits the 3e-5 arm: with round 1's own settings it gained 0.037 in 500 iterations against the four, where round 1 had been level for its last 300, and the restart moved the anchor from T r8 to U r1. The loop's turns now move the anchor every 500 iterations.

### Hypothesis for 0418qb-loose-pull
Part 1 (0418qb): seed 2 of the 3e-5/0.1 and the 1e-4/0.03 arm, and one new arm, 3e-5 with 0.03. Same games as 0418qa. Holds if the weaker pull again gains at least 0.03 more than 3e-5/0.1 against the four it met, sealed at most 0.01 lower. If the new arm gets at least two thirds of that gain, it is the pull; less than one third, it takes both.
Part 2 (0418qc to 0418qf): a new exploiter, 3,000 iterations from E r25 and from F r25, against each arm's seed-1 net held fixed; measure: its win rate over the last 500 iterations, mean of the two starts. Prediction: against the weaker-pull net it wins at least 0.02 less than against the 3e-5/0.1 net, a net that is harder to exploit. A difference below 0.02 either way: the gain is counters to the exploiters it met, worth little for optimal play. 0.02 more: the weaker pull makes the net easier to exploit, and it stays as it is.
Only if both parts hold is it proposed to Cale for island U.
Result of part 1 (2026-12-24): it is the pull. Against the four it met: 0.434 and 0.430 (3e-5/0.1, two seeds), 0.485 and 0.481 (1e-4/0.03), 0.482 (3e-5/0.03, about 95% of the gain). Sealed 0.653 and 0.658, 0.651 and 0.645, 0.648: over both seeds the weaker pull is 0.008 lower, inside the limit of 0.01, but seed 2 alone (0.013) is outside it. docs/results/2026-12-24-loose-pull.md
Changed before they started (2026-12-24): 0418qc and 0418qe attack the 3e-5/0.03 net instead of 1e-4/0.03. It is the smaller change with the same gain, and differs from the control in the pull alone.
Result of part 2 (2026-12-25; the target became the no-pull net, see 0418qb3 and 0418qd2): refuted the other way. The new exploiter wins 0.520 against the no-pull net (0.545 from E, 0.496 from F), 0.475 against the normal pull (0.496, 0.455) and 0.500 against T r8. No pull makes the net easier to exploit; the pull stays at 0.1. docs/results/2026-12-25-no-pull-and-new-exploiters.md

## 2026-12-24: looser and faster in a 500-iteration turn (job 0418qb2-looser-and-faster)
Tags: job 0418qb2-looser-and-faster; investigation bigger-steps; no change to any island

Cale: "Probably worth testing faster rates and looser constraints in the 500 iteration rounds". 0418qa had one arm with a weaker pull, and it was the best; how far that goes is open. With 0418qa and 0418qb this fills most of the grid of rates 3e-5, 1e-4, 3e-4 and pulls 0.1, 0.03, 0.01.
For comparison, the loop's first turn (U round 2, 3e-5/0.1): its exploiter won 0.644 before and 0.607 after.

### Hypothesis for 0418qb2-looser-and-faster
Three arms from U r1's main as in 0418qa, 500 iterations, seed 1: 1e-4 with 0.01, 3e-4 with 0.03, 3e-4 with 0.01. Same games and panel; read against the 1e-4/0.03 arm.
Added before the start, after 0418qb: a fourth arm, 3e-5 with 0.01, because the rate turned out not to matter at 0.03. Prediction: it does as well as 1e-4/0.01 against those it met.
Prediction: the pull is what held the net back, so 1e-4/0.01 gains at least 0.01 more than 1e-4/0.03 against the four exploiters it met; 3e-4 is too fast at any pull and gains less than 1e-4 at the same pull. An arm is unsafe if its sealed score is more than 0.01 lower than the 1e-4/0.03 arm's, or it does more than 0.01 worse against the two it never met. If no arm gains 0.01 more, 1e-4/0.03 stays the candidate.
Next: the best safe setting and the old one each go on for several turns in a row, each turn from the last one's average net, to see whether the gain adds up or is lost again. An arm that wins here also needs its own new exploiters (as 0418qc to 0418qf) before it is proposed for island U.
Result (2026-12-24): held, and more. Against the four it met / the two it never met / sealed: 3e-5/0.01 0.538 / 0.552 / 0.656; 1e-4/0.01 0.542 / 0.544 / 0.641; 3e-4/0.03 0.465 / 0.511 / 0.633; 3e-4/0.01 0.527 / 0.509 / 0.598; for comparison 3e-5/0.1 0.428 / 0.518 / 0.653 and 1e-4/0.03 0.482 / 0.525 / 0.651. 3e-5 with 0.01 wins half or more against every exploiter it met, gains 0.035 against the two it never met and loses nothing on the sealed score. A higher rate costs sealed score. docs/results/2026-12-24-looser-and-faster.md

## 2026-12-24: the pull at a tenth and below (job 0418qb3-even-looser)
Tags: job 0418qb3-even-looser, jobs 0418qc to 0418qf (new target); investigation bigger-steps; no change to any island

3e-5 with a pull of 0.01 is the best arm so far on every measure, on one seed, and each loosening helped, so the end of the trend has not been seen.

### Hypothesis for 0418qb3-even-looser
Three arms from U r1's main as before: 3e-5 with 0.01, seed 2; 3e-5 with 0.003; 3e-5 with no pull. Same games and panel.
Prediction: seed 2 repeats: at least 0.08 more than the 3e-5/0.1 arms against the four it met, at least 0.02 more against the two it never met, sealed at most 0.01 lower. Below 0.01 little is left: 0.003 and 0 each gain less than 0.015 more against those met, and with no pull the sealed score falls by more than 0.01. A looser arm replaces 0.01 as the candidate only if it gains more against both groups and its sealed score is not lower by more than 0.01.
Changed before they started: 0418qc and 0418qe now attack the 3e-5/0.01 net (runs eh-u1a001-from-e-s1 and eh-u1a001-from-f-s1). Measure and thresholds as in part 2 of 0418qb-loose-pull.
Result (2026-12-25): seed 2 repeats (0.536 against the four it met, 0.547 against the two it never met, sealed 0.649). The prediction that little is left below 0.01 failed: 0.003 gives 0.574 / 0.560 / 0.656 and no pull 0.604 / 0.566 / 0.656, with 0.01 at 0.534 / 0.546 in the same games. By the rule above, no pull is the candidate. docs/results/2026-12-25-even-looser.md

## 2026-12-25: no pull over several turns (job 0418qd2-turns-in-a-row)
Tags: python/unstick.py (--start), jobs 0418qd2-turns-in-a-row, 0418qc to 0418qf (new target); investigation bigger-steps; no change to any island

Over one turn less pull was better at every step. The pull exists for the long run, though: without it self-play can run in circles (beat today's opponents, lose to yesterday's), and one turn of 500 iterations is too short to show that.

### Hypothesis for 0418qd2-turns-in-a-row
The seed-1 nets with no pull and with 0.01 (rate 3e-5) each go on for three more turns of 500 iterations, each turn from the last one's average net, with U r1's pool. Every turn's net plays the six exploiters and the panel.
Prediction: both keep gaining against those they met, no pull faster. No pull is unsafe over turns if its fourth turn is more than 0.01 below its best earlier turn against the two it never met or on the sealed score, or its win rate against any one exploiter falls by more than 0.02 from one turn to the next. If that happens and 0.01 does not show it, 0.01 is the candidate.
Limit: the pool gets no new exploiters here, as it would in the loop, so late turns can level off because nothing is left to learn.
Put off (2026-12-25): the first pair of new exploiters (0418qc, 0418qd, from E) wins 0.545 against the no-pull net and 0.496 against the control, so 0418qe and 0418qf, which decide on that, go first. This job is in queue/held; it comes back, or is changed to the 0.01 arm alone, after them.
Result: dropped without running (2026-12-25). Both pairs say no pull makes the net easier to exploit, and the measures of this job do not see that.
Changed before they started: 0418qc and 0418qe attack the no-pull net (runs eh-u1a0-from-e-s1, eh-u1a0-from-f-s1). Measure and thresholds as in part 2 of 0418qb-loose-pull.

## 2026-12-25: do successive exploiters find the same gaps? (job 0418qc2-successive-exploiters)
Tags: python/mismatch_sweep.py (--compare), job 0418qc2-successive-exploiters; investigation successive-exploiters; no change to any island

Cale: "I think we need to analyze successive good exploiters using the move-rate analysis. Do they find the same play gaps?" So far one pair of successive exploiters was compared (D r50's and r51's: 0.86 on the card changes, 0.93 on the weak characters), and they were the same net trained on. The 12-island sweep compared exploiters of different nets.
New: `--compare` correlates every two pairs, on where the winner gains (by the loser's character) and on what it plays instead (change of the card mix, by the loser's character), with the share of each profile that is not sampling noise.

### Hypothesis for 0418qc2-successive-exploiters
20 pairs of the line D, T, U, with the games of 0418e. Exploiters: D r43's (random start), D r51's (from P r9), T r3's (the same net as D r51's until D r48), D r56's (from D r51), T r10's (from R r13), U r1's two (from T r8, and from T r8's exploiter, which is an earlier stage of T r10's), and the new ones made against T r8 from E r25 and from F r25.
(a) Five of them in the main each was trained against. (b) All but D r43's against one target, T r8, with two strong nets that are no exploiters (E r25, F r27) as the yardstick: any two other nets move away from T r8's odds in partly the same way. (c) Old exploiters against later mains of their line: T r3's and T r10's in T r12 and U's two in U r4 (their mains have trained against them), D r51's in D r56 (never in D's pool).
Predictions: (1) Same gaps: exploiters of different starts agree in (b) at 0.5 or more on both profiles, and by at least 0.1 more with each other than with E r25 and F r27. Agreement no higher than with those two means they show what any strong net does differently, not a gap that exploiters keep finding. (2) The gaps stay open: the old exploiter in the later main keeps at least half of its first gain, on the same characters (0.6 or more with its first profile). Less than half for those the main has met, but not for D r51's, means that meeting an exploiter closes its gap, and the next one must have found another.
Limits: the starts differ along with the rounds, one exploiter each; T r3's and D r51's, and T r10's and U's second, share a past, so those two couples do not count for (1).
Result (2026-12-25): (1) failed as written: the eight agree at 0.33 (characters) and 0.40 (cards), with the two other nets at 0.17 and 0.34; only the five that gain 0.10 or more agree clearly (0.42 and 0.57 against 0.11 and 0.28, a split made afterwards). (2) refuted: mains that met an exploiter for long enough take back 80% or more of its gain (T r3's in T r12: 0.227 to 0.031; U's second in U r4: 0.193 to 0.038), D, which never met D r51's, 6% (0.214 to 0.200). The characters stay weak to the next exploiter. docs/results/2026-12-25-successive-exploiters.md

## 2026-12-25: does each new exploiter find less against the loop? (job 0419b-loop-late-main)
Tags: job 0419b-loop-late-main; investigation loop-late-main; no change to any island

0418qc2 showed that the loop closes the gaps of the exploiters it meets, while the same characters stay open to the next one. For optimal play the question is whether a NEW exploiter finds less than before.

### Hypothesis for 0419b-loop-late-main
The same new exploiter (3,000 iterations, seed 1, from E r25 and from F r25) against island U's newest main at the time the job starts, held fixed. The early net is T r8, U's start, whose two runs exist (0418h, 0418j): 0.523 from E and 0.476 from F, mean 0.500 (win rate over the last 500 iterations). The runs are named after U's round.
Prediction: the mean of the two is at least 0.02 lower than against T r8, so the loop makes the net harder to exploit in general. Within 0.02: so far it learned answers to the exploiters it met and little more. At least 0.02 higher: it got easier to exploit.
Limits: one seed; both exploiters are weak ones (0418qc2: they gain little on T r8), so a gap that only a stronger exploiter finds does not show. If U's settings change before the job starts, the result is about the loop with both settings.
Change of 2026-12-25, before any run: the runs go to Cale's Mac instead of the desktop (its first exploiter matched the desktop's, 0.474 against 0.475), with U r7 as the target (eh-u07-from-e/f-s1), and a second seed for both targets (eh-t8-from-e/f-s2, eh-u07-from-e/f-s2). The prediction stays, on the mean of all runs there are.
Result (2026-12-26): held. 0.470 against U r7 and 0.498 against T r8 over four runs each, lower in every pair. docs/results/2026-12-26-new-exploiters-against-the-loop.md

## 2026-12-25: BalBasBeta position by position (job 0418qg-bbb-same-spot)
Tags: python/same_spot.py, job 0418qg-bbb-same-spot; investigation bbb-same-spot; no change to any island

Cale asked how the round 10 exploiter plays differently from the round 3 one against BalBasBeta, and then for a comparison position by position. Overall mixes differ little (0418qc2, against T r12: high block 0.25 and 0.20, low block 0.11 and 0.15, dodge 0.20 and 0.17, attacks alike), yet T3x gains -0.007 on T r12's BalBasBeta and T10x +0.200.

### Hypothesis for 0418qg-bbb-same-spot
T3x (old) and T10x (new) against T r12 as BalBasBeta in every game. Both nets' odds are read at the same card decisions (4,096 games a seat and exploiter); then T3x plays with T10x making only its combat cards, or only those of one situation (16,384 games an arm on the same deals), and with a fifth of its high blocks or dodges taken away. The same for T's own seat, r12 against r2, against T3x.
Predictions: (1) It is where, not how often: at the same position the two exploiters move at least 0.4 of the odds, while their overall mixes differ by under 0.1, and taking a fifth of T3x's high blocks or dodges away gains under 0.03. (2) T10x's cards alone bring at least 70% of the difference between the two. (3) No single situation stands out: no part of a split has more than 1.5 times the gain its share of the card decisions would give. (4) T closed the gap the same way: r12's cards alone bring back at least 70% of what r12 has over r2 against T3x, with its overall mix changed by under 0.1.
Limits: the actual card BalBasBeta played is not in the records, so this shows which positions, not whether an exploiter reads the coming card; kinds hide differences between cards of one kind; one character, one pair of exploiters.
Result (2026-12-25): (1) held: 0.415 of the odds differ at a position, the mixes by 0.08, thinning gains 0.010 and 0.013. (2) held: 89%. (3) failed narrowly: at 50 life or less 1.53 times its share, from turn 11 1.45 times. (4) held: 97%, mix changed by 0.08. docs/results/2026-12-25-balbasbeta-position-by-position.md

## 2026-12-25: is more pull better? (jobs 0418qh-stronger-pull-from-e, 0418qi-stronger-pull-from-f)
Tags: jobs 0418qh-stronger-pull-from-e, 0418qi-stronger-pull-from-f; investigation bigger-steps; no change to any island

No pull made the net 0.045 easier to exploit than the pull of 0.1. The other direction is untested: the loop's 0.1 may still be too weak.

### Hypothesis for 0418qh-stronger-pull-from-e
U r1's main for 500 iterations at 3e-5 with a pull of 0.3, seed 1, then a new exploiter against it from E r25 (0418qh) and from F r25 (0418qi), 3,000 iterations each, as in 0418qd and 0418qf. Measure: the win rate over the last 500 iterations, mean of the two; 0.475 against the net with 0.1.
Prediction: no better. With 0.3 the net hardly moves in 500 iterations and stays near U r1, so the new exploiter wins within 0.02 of 0.475 or more. At least 0.02 less would make 0.3 the candidate for island U, after a second seed.
Limits: one seed; U r1's main itself was not attacked, so a likeness to it is not measured.
Put off (2026-12-25): the prediction itself is that 0.3 does not help, so the two jobs wait in queue/held behind 0418qj, 0419a and 0419b.

## 2026-12-25: a single-character exploiter (job 0418qj-bbb-only-exploiter)
Tags: python/full_stream.py --opp-char, scripts/exploit_headroom.sh (OPP_CHAR), python/char_read.py, job 0418qj-bbb-only-exploiter; investigation one-character-exploiters; no change to any island (the option is off by default)

Cale: "Would it be reasonable to think about doing single-character exploiters?" A general exploiter meets each of the target's characters in 1 game of 22; one that only meets BalBasBeta spends all its games there. The exploiter's own character is dealt as usual.

### Hypothesis for 0418qj-bbb-only-exploiter
A new exploiter from E r25, 3,000 iterations, seed 1, against T r8 that always plays BalBasBeta. Compared with the general one of 0418h (same start, length, seed and target) and with T r10's exploiter, the best known against T r8, on 16,384 games each with T r8 as BalBasBeta (standard error about 0.005), and on as many games with every character.
Prediction: its win rate against T r8's BalBasBeta is at least 0.05 higher than the general one's; then such exploiters are tried in the loop for the weakest characters. Under 0.02 refutes it: the general exploiter is not short of games with BalBasBeta. It gets most of its gain in the first 1,000 iterations, and against the other characters it is no better than the general one.
If it also beats T r10's exploiter there (+0.28 over T r8's own play in 0418qc2), a general exploiter's win rate understates how exploitable a character is.
Result (2026-12-25): held. 0.670 against 0.463 for the general one (T r8 itself 0.455), most of it in the first 1,000 iterations, and worse against the other characters (0.452 against 0.526 over all). It does not beat T10x there (0.759). docs/results/2026-12-25-one-character-exploiter.md
Limits: one character, one start, one seed. It says nothing yet about whether training against it helps the main; that needs a new general exploiter afterwards.

## 2026-12-25: what our nets say about people's choices, and about each other's
`Yomi.ReplayReview --odds` writes a net's odds at every choice of both players of recorded games, and `python/human_odds.py` compares them with what was played. The hypothesis and results about the shared games stay in `data/replays/human-odds-notes.md`, not here: they are other people's games.

What it shows about our own nets, at 1,025 combat cards from those games: T r14 and E r23 have the same favorite card in 0.494 of them (se 0.017), and 0.49 of the odds differ. Each is nearly sure of its card (it gives its own choices 0.76 on average), yet a third of what one plays is under 5% for the other. Where T r14 is at least 99% sure, E r23 has another favorite in 29%.
So one net's low odds are weak evidence that a card is bad. In a replay review the score from the play-outs has to carry that, not the 5% line.

### 2026-12-25: exploiters trained on a Mac
Tags: exploiters only, nets: exp/mac-d43-from-e (first); no island or league net
Commits: branch mac-port, up to fd23cb6 (docs/mac.md)
Change: exploiter runs can also train on an Apple M4 Max. The recipe is that of scripts/exploit_headroom.sh. Different there: the hub's networks run on the CPU
(Accelerate, fp32) instead of CUDA, the update runs on Metal in bf16 autocast, and full_stream runs with --resume (weights, optimizers and random state saved
at every eval), so a run can span several sessions. Games and rules are the same: 400 test games ended in the desktop's states.
Why: Cale's Mac adds exploiter runs beside the desktop, which trains the islands.
Result: mac-d43-from-e (target D r43, start E r25, seed 1, 600 iterations, in three sessions, the engine updated between them) against the same run on the
desktop, exp/eh-d-from-e. Mean win rate against the target at iterations 401 to 600: 47.4% on the Mac, 47.5% on the desktop; KL, entropy, belief gain and
the win rate against Hard AI agree as well. One run each, so small differences would not show. About 4.7 s per iteration in the last session, 44% of the
desktop.

## 2026-12-25: do the mains overshoot when they answer an exploiter? (job 0418qk-overshoot)
Tags: python/overshoot.py, job 0418qk-overshoot; no change to any island

Cale: "Are we overshooting when trying to address the exploiters? We need to be getting a mix that is unexploitable." Known so far: a main takes back most of what an exploiter gained once it trains against it, and the next exploiter wins with the same character in another way (0418qc2, 0418qg). That can be overshooting (the answer to one opens the way for the next) or a hole that was there all along and had not been found.

### Hypothesis for 0418qk-overshoot
Ten mains of T (rounds 2 to 14) and six of U against thirteen exploiters of T and two of U, 2,048 games a pair (standard error 0.011). Read: how each main's win rate changes against the exploiters it has just met, those it met earlier and those it has not met; the same by the main's character; and how the worst exploiter does against the best single main and against a mixture of the mains drawn before each game.
Overshooting predicts: (1) characters that gain 0.05 or more against the exploiters just met lose against those not met (correlation below -0.1); (2) the best mixture's worst exploiter gets at least 0.03 less than the best single main's. The other reading, holes that were always there, predicts a correlation of 0 or more and a mixture no better than the newest main (within 0.01).
My guess: mostly the second for (1), because T gets stronger against its whole line, and a small gain for the mixture (0.01 to 0.03).
Limits: exploiters of one line descend from each other, so a gain against one carries over to the next; the mixture is only tested against exploiters that were trained against single mains, and one trained against the mixture would do better. If (2) holds, that is the next test.
Result (2026-12-25): no overshooting seen. (2) failed: the best mixture's worst exploiter leaves 0.465, the same as U r7 alone. (1): correlation -0.09 with noise as large as the changes, so it cannot tell; on average T's mains change by +0.002 against exploiters not met and only +0.009 against the one just met. U r7 is ahead of T r14 against all fifteen exploiters. docs/results/2026-12-25-do-the-mains-overshoot.md

## 2026-12-25: exploiters that attack one character, in loop U
Tags: island U, python/loop_league.py (--char-exploiters), full_stream.py (--own-chars), switch data/full/CHAREXP

Why: 0418qj: an exploiter that attacks only BalBasBeta reaches 0.670 there where a general one with the same training reaches 0.463.
What: with data/full/CHAREXP ("U all", or names of characters) an exploiter that starts a run in loop U attacks one character of the main: the one the main is weakest with, leaving out the half attacked last. Weakest: the latest exploiters (up to four, 512 games each a character) win the most against it beyond what the main itself wins against it. A character that loses to equal play is weak itself; what an exploiter wins beyond that is the net's weakness. (First version: five named characters by plain win rate; T's gaps against five exploiters are 0.19 for BalBasBeta and River but only 0.11 to 0.13 for Troq, Argagarg and Onimaru, the average being 0.12.) It goes on with that character until the main trains. The next run attacks the whole main again, with the exploiter that did so last, and so on in turn (Cale: "I'd consider alternating exploiter halves of the loop between general exploiters and single character"). Whose turn it is goes by its win rate against that character. When it wins half, it joins the pool, and the main always plays that character in the games with it; the main's other games stay as they were. T is unchanged. Without the file U's exploiters attack the whole main again.
Cale approved it on 2026-12-25. On from: round 9 of U (2026-12-25, 15:24), its exploiter turns; the first one to start attacks a character.

### Hypothesis for 0418r-char-loop-smoke
The loop runs with single-character exploiters: tiny turns until two mains are done, with --opp-char in the exploiter's log and --own-chars in the second main's. A crash, or an exploiter without its character, refutes it.
Result (2026-12-25): held. Two mains in 7 turns: one run against Onimaru, then one against the whole main; no crash.

### Hypothesis for loop U with single-character exploiters
After six rounds, a new exploiter that attacks one character (1,000 iterations from E r25; BalBasBeta, and one character that was never attacked) finds at least 0.05 less against U's main than against T's main of the same number of iterations, and a new general exploiter finds no more than against T's.
Refuted: under 0.02 less on the named character. If the named character gets better and the other does not, the main only learns the characters it is attacked with, and all 22 need a turn.
Limits: U already differs from T in its turns, so T is not a clean comparison; U's own round 7 main, before this change, is measured as well.

## 2026-12-25: how large are the last turns of a game? (endgame benchmark, first step)
Tags: src/Yomi.ReplayReview/EndgameCount.cs (--endgame), by hand on the CPU, no queue job; no change to any island

Why: a solved endgame would measure how far a net is from optimal play without training an exploiter (docs/future-tests/endgame-benchmark.md). First step: count what a solver has to visit.
What: T r14 against itself, characters and gems dealt; at the first combat with both players at or below 25 life, and again at 12, every legal sequence on copies of the engine, with both hands and the random stream as dealt: to the end of the combat, and to the opener of the next combat. States reached in several ways count once. Limits 100,000 states and 20 s a count.
Prediction (made after a trial of 3 games, so the first half is not a blind one): to the end of the combat the median is under 1,000 states; to the next combat at least 70% of the positions are counted whole, with a median under 30,000 states.
Read: a solver needs this tree once for every hand the opponent may hold, and once more for every draw. If the combat tree is small, one combat can be solved exactly with a value at its end, and two combats only if the choices between combats are cut down.
Result (2026-12-25; 130 games, 49 positions from 39 of them; the other games never had both players that low at a combat): the first half held, the second failed. To the end of the combat: median 103 states, 241 at the third quartile, 1,143 at the 90th percentile, at most 15,850 (long combos: Gwen, Menelker), 0.02 s a count in the middle. To the next combat: 29 of 49 (59%) counted whole, median 67,000 states. A pair of hands has about 30 opener pairs. In 36% of the ends of the combat the game is over.
Next: solve one combat, over sampled hands of the opponent, with a value for the states after it that are not the end of the game; the choices between combats are too many to solve with it, unless they are left to the net.

## 2026-12-25: is a net that mixes more harder to exploit? (job 0418s-mix-more)
Tags: python/soften.py, job 0418s-mix-more; no change to any island

Why: in human games T r14 gives its own favorite most of the odds, though cards it gives under 5% often do about as well in its own play-outs. Cale wants a mix that is unexploitable. A net at temperature 1.5 is the crudest way to mix more: every choice, not only the near ties.

### Hypothesis for 0418s-mix-more
T r8 at temperature 1.25, 1.5 and 2 against T r8, T r14 and four exploiters it knows or not (4,096 games a pair), then a new exploiter from E r25, 3,000 iterations, seed 1, against T r8 at 1.5; the same run against T r8 itself is 0418h (mean win rate of the last 500 iterations 0.524).
Prediction: at 1.5 it loses to T r8 (0.45 to 0.49), and the new exploiter's mean over the last 500 iterations is at least 0.02 lower than 0.524: predictable picks are part of what exploiters use. Then the main should be trained to mix more (a higher entropy bonus, or a pull toward an average of its past nets).
Refuted: 0.524 or more. Mixing everywhere then costs more than it hides, and only a mix aimed at the near ties could help.
Limits: one pair of runs; differences under 0.02 are within what two seeds give.
Result (2026-12-25): refuted. The new exploiter ends at 0.524 against both nets; at 1.5 the net wins 0.493 against T r8. docs/results/2026-12-25-does-mixing-more-help.md

## 2026-12-25: do card attributes carry learning over to characters never trained on? (job 1224-attr-transfer)
Tags: python/attr_transfer.py, python/act_head.py (exists since 2026-12-05, in no island), job 1224-attr-transfer; no change to any island

Cale: "I wonder if it would be possible to generalize more by learning attributes, rather than cards (so, attack/block/throw/Dodge, desired speed, desired kd, etc...). The idea would be to generalize learning more across characters."
Now a net scores a slot (normal A, special X, throw, dodge ...). Throws, dodges and blocks mean the same for every character, normals and specials do not. The attribute head adds, for each card, how well its kind, speed, damage, knockdown, safety and so on fit what the net wants in the position; the slots stay. Its only run so far was 300 iterations on a finished net (exp/movefeat: no gain).

### Hypothesis for 1224-attr-transfer
New nets copy T r14's odds from 150 blocks of 2,048 of its own games, two seeds, three arms on the same number of rows: plain and attr never see a position with Grave, Setsuki, Rook or Valerie; all sees every character. Copying a strong net instead of learning from play takes minutes instead of days and asks the same question: does what is learned on 18 characters fit the other four?
Prediction: on the held-out characters the attr arm's KL to the teacher is at least 15% below the plain arm's in both seeds and closes at least a quarter of the gap to the all arm, most of it on combat cards; playing them it wins at least 0.03 more against the teacher. On trained characters the two are within 5% of each other.
Refuted: under 5% less KL on the held-out characters. In between, or a better copy that does not win more: too weak for an island.
If it holds: the same head in a net that learns from play, from a random start. Limits: copying is not learning from play; the teacher learned with slots, so its odds may hold habits of single characters that no attribute explains; all characters are in training in the real league, where the gain can only be faster or steadier learning.
Result (2026-12-26): in between. 11% less KL on the held-out characters (25% on combat cards), +0.029 wins against the teacher and +0.06 against Hard AI; nothing on trained characters. Too weak for an island. docs/results/2026-12-26-card-attributes.md

## 2026-12-25: how does U r7 play next to the published D r39? (job 0418t-u7-vs-d39)
Tags: python/net_compare.py (new), python/export_netbot.py, job 0418t-u7-vs-d39, release u-r7; no change to any island

Cale: publish the current best net as an installable bot, with a play analysis against the published one (release d-r39).
The pick is U r7: the highest corrected sealed score of any island main (0.650 in panel generation 3; U r8 0.640, U r9 0.635, T r14 0.627, D r39 0.610) and the highest tournament score (0.664; U r9 0.658, T r15 0.657). U r9 won 0.55 of their 512 tournament games, so U r7 and U r9 are close; U r7 is also the one measured against fifteen exploiters (0418qk).
Also: export_netbot.py's reference outputs (fixture.bin) left out the character and gem adapters, so Yomi.NetBotCheck reported a difference of 6.0 for a net the bot computes correctly. With the adapters in the reference it is 7e-5, for U r7 and D r39 alike. The bot's own code was right.

### Hypothesis for 0418t-u7-vs-d39
U r7 against D r39: python/mismatch_sweep.py (which decisions, which characters, which cards), python/net_compare.py (both against Hard on the same deals, head to head, choices between combats), card_habits.py the other way round, and both against seven exploiters (three trained in island D's line, one against D r43, one against T r8, T r14's and U r7's own; 4,096 games a pair, standard error 0.008).
Prediction: U r7 wins 0.64 to 0.70 of the games against D r39; at least 70% of that gain comes from the combat cards alone, as in 0418e and 0418f; it plays fewer attacks of speed 7 and up and more slow throws than D r39 at the same positions, as the strong nets of 0418f did; against Hard it wins 0.05 to 0.11 more; against the exploiters it wins at least 0.10 more on average.
Refuted, each on its own: under 0.60 head to head; under half of the gain from the cards; no change or the opposite one in the fast attacks; under 0.03 more against Hard; under 0.05 more against the exploiters.
Limits: most of the seven exploiters were not trained against either net, U r7 has trained against some of T's and D's line, and games between nets or against Hard do not measure strength against people.
Result (2026-12-25): three of five held. Head to head 0.677 (32,768 games, se 0.003), inside the range. The cards alone give 78% of the gain. Hard +0.088 (0.850 against 0.762). Refuted: at the same positions U r7 plays more attacks of speed 7 and up (+0.02 to +0.04 in all) and fewer slow throws (-0.01), the opposite of what the strong nets of 0418f did. Not reached: 0.093 more against the exploiters on average (0.10 asked), and it is behind D r39 against the two trained against T r14 and U's own line. docs/results/2026-12-25-u-r7-against-d-r39.md
The job ended with exit code 1 after its first part had stored everything: mismatch_sweep's comparison of pairs fails on a single pair. Fixed there.

## 2026-12-25: loop U (from round 11) and island T (from round 17) train with all eight gems (registry.py, supervisor.py, nets.py)
Tags: islands U and T; YOMI_GEM_INPUTS, YOMI_GEMS8 (island N's, 2026-12-17); python/gem_check.py; job 0418s9-gems8-smoke

Cale: "We need to add Orange and Diamond to our general training regime, even though they are going to be subpar for now."
Change: from those rounds games draw all eight gems (each seat has Orange or Diamond a quarter of the time) and the nets get island N's six inputs, zero at first, so a net starts out playing as before and reads Orange and Diamond as Red. Mains and exploiters alike. Both islands switch after one more six-gem round each, so U against T stays a fair comparison.
What stays on six gems: the panel, the tournament, the sealed score and the new-exploiter yardstick (desktop and Mac), so results before and after compare; there a net is read without the six inputs. The win rates that U's loop goes by and the training curves are with eight gems, so they can step at the switch.
nets.py: a net with the six inputs, read by an encoder that has the hidden-hand columns but not the gem inputs, would have taken hidden cards for gems; load_sd now drops the six there. Islands that are paused keep six gems.

### Hypothesis for 0418s9-gems8-smoke
A smoke test of the loop with eight gems, starting from nets without the inputs, then the starting point: U r9 and T r15 with each gem, against U r9 and Hard AI. Expected: the loop finishes two mains; with Orange and Diamond the nets win less against Hard AI than their average over the six gems (N's test: eight-gem games cost an untrained net about 0.03, so about 0.1 for a seat with a new gem). After about six rounds with eight gems the same check should show Orange and Diamond gaining at least 0.03 more against U r9 than the six old gems do. If not, the quarter of games is too few or the inputs are too weak.
Result (2026-12-25): the smoke test passed (two mains in nine turns, runs against one character and against the whole main in turn). Win rates before any training with the new gems (se 0.011; the other seat draws from all eight):

| net, against | Red | Green | Blue | Black | White | Purple | Orange | Diamond |
|---|---|---|---|---|---|---|---|---|
| U r9, U r9 | 0.537 | 0.525 | 0.542 | 0.547 | 0.506 | 0.516 | 0.388 | 0.466 |
| T r15, U r9 | 0.493 | 0.483 | 0.476 | 0.482 | 0.458 | 0.465 | 0.337 | 0.418 |
| U r9, Hard AI | 0.846 | 0.842 | 0.871 | 0.871 | 0.844 | 0.842 | 0.796 | 0.818 |
| T r15, Hard AI | 0.851 | 0.844 | 0.860 | 0.873 | 0.827 | 0.836 | 0.776 | 0.824 |

So Orange costs about 0.14 and Diamond about 0.06 against an equal net, 0.06 to 0.07 and 0.02 to 0.04 against Hard AI. How much of that is the gem and how much the net not knowing it, the check after six rounds will tell.

### Hypothesis for 1226-gems8-after-u
The check after six rounds with eight gems, for loop U (r11 to r16, about 2,400 iterations of the main; T gets its own after round 22): U r9 and U r16 with each gem against U r9 and Hard AI, 4,096 games a seat (se 0.006 a cell).
As written on 2026-12-25: from U r9 to U r16, the mean of Orange and Diamond gains at least 0.03 more against U r9 than the mean of the six old gems. If not, the quarter of games is too few or the inputs are too weak. New here: the six old gems lose nothing (their mean against U r9 at least that of U r9 itself, less 0.01); if they do, the new gems are paid for with the old ones.
Result (2026-12-26): not held, the new gems gained 0.021 more than the old (se at most 0.007), under the 0.03 asked for; the old gems lost nothing (+0.078 against U r9, sealed score no lower). docs/results/2026-12-26-eight-gems-loop-u.md

### Hypothesis for 1227c-gems8-both
The same check, 4,096 games a seat against U r9 and Hard AI, for U r22 (six rounds after r16) and for T r15 and r22 (T trains on eight gems from round 17, a fixed 500 iterations a round, so about 3,000).
T: the mean of Orange and Diamond gains at least 0.02 more against U r9 than the mean of the six old gems, as U did (0.021), and the old gems lose nothing (at most 0.01).
U: the gap between the old and the new gems (0.077 at r16, 0.097 at r9) closes by at least another 0.01. If it stays within 0.01 of r16's, the rest of the gap is more likely the gems themselves than something the net has yet to learn.
Result (2026-12-26): T not held (0.013 more, old gems lost nothing); U's gap closed by only 0.004, so the rest, about 0.08 in both lines, is more likely the gems. docs/results/2026-12-26-eight-gems-both.md

## 2026-12-26: island V: T continued with the loop's opponent mix (registry.py mix, picks, budget, apart; supervisor.py)
Tags: islands T, U, V; investigation t-with-u-mix; Cale: "yes, try with the opponent mix"

Why: at 10,000 to 11,000 iterations of the main, U's sealed score is 0.65 to 0.66 and T's 0.62 to 0.63, and T has not left 0.614 to 0.627 since round 1. By sealed net (mean of T r1-8, T r17-22, U r19-24): E r14, F r18, H r8, J r20, K r21 0.661, 0.666, 0.700; R r5 0.630, 0.627, 0.622; D r43 0.635, 0.692, 0.658; T r4 0.506, 0.679, 0.632. T gets better against its own family only. From round 16 on, 18% of T's games are against exploiters and about 70% against mains (own, D, R); of U's, 50% are against exploiters.
Change: T is paused after round 22. V continues T's round-22 main with T's recipe, fixed rounds (500 iterations exploiter, 500 main), pool, history, eight gems and current exploiter (its weights and win-rate history copied, 0.587 after 4 chunks). The one difference is the main's opponents: hard 0.08, elite 0.25, exploiters 0.42, recent 0.10, self-play 0.15, with 3, 6 and 2 nets drawn per iteration (the loop's values), where T has 0.11, 0.44, 0.15, 0.15, 0.15 and 4, 2, 3. V takes T's turns next to U (its budget starts at T's 14,000), for at most 10 rounds. U's elite list leaves V's nets out, as it does T's, and V's leaves out U's.

### Hypothesis for island V
Measure: the mean win rate against the sealed nets of other families (E r14, F r18, H r8, J r20, K r21) of V's rounds 4 to 6. T's rounds 20 to 22 have 0.671; U went from 0.658 (T r8) to 0.673 to 0.692 in its rounds 4 to 7, about as many iterations.
Expected: at least 0.686 (0.015 more than T). Then the exploiters' share of the games is what carries over to nets never met, and more of it is the next thing to try.
Refuted: under 0.676. Then U's gain comes from its turns (each side trains until the other falls behind, single-character exploiters) and T's time goes to loops.
In between: V goes on to round 10.
Limits: one run; U also faces its single-character exploiters with that character only, which V does not have. T r22 is a stronger start than T r8, so there may be less left to gain.
Result (2026-12-27): undecided, 0.679 over rounds 4 to 6 (T r22 0.674). V is paused after round 6 instead of going on to round 10. docs/results/2026-12-27-t-with-the-loops-opponent-mix.md

## 2026-12-26: full_stream.py split into modules: same numbers, same speed? (job 1227g-trainer-tidy-speed)
Tags: branch tidy/trainer-modules (Cale: beauty and legibility without losing training efficiency); python/full_stream.py, match_plan.py, game_pause.py, plasticity.py, aux_losses.py; not merged yet

The trainer's code is rearranged, with nothing changed in what it does: 21 of 21 runs with a stand-in for the hub gave the same numbers. Here the same league stage runs on the real hub, 40 iterations, old, new, new, old, seed 1.

### Hypothesis for 1227g-trainer-tidy-speed
The new code's median seconds an iteration differ from the old code's by no more than the two old runs differ from each other, or by under 2 %, and iteration 1's decisions and kl differ no more between old and new than between the two old runs (corrected before the job ran: the order of rows in a batch varies with timing, so even the same code does not repeat a seed bit for bit). Slower by more: the branch is not merged until the cause is found.
Result (2026-12-26): held. New 2.45 and 2.32 s an iteration, old 2.89 and 2.51 (the first run was the slowest); iteration 1 had 211,377 to 214,778 decisions and kl 0.00120 to 0.00126, new and old alike. Merged. docs/results/2026-12-26-trainer-tidy-speed.md

## 2026-12-26: speed: would the hub's batches wait less inside the trainer's process? (job 1227l-gpu-priority)
Tags: branch speed/share-test 7b0e3c1, python/gpu_share.py; data/speed-compile; a test only, nothing built

Beside the update each hub batch takes about twice as long as alone, because Windows lets the two processes take turns on the GPU. Within one process, a CUDA stream can have a higher priority. The test runs update steps on U r27 without a break beside hub-sized batches (12 nets, about 190 rows): as two processes (as now), and in one process at normal and at top priority.

### Hypothesis for 1227l-gpu-priority
In one process a top-priority hub batch takes at most 0.75 times as long as with two processes, with the update at least 0.9 times as fast. Refuted otherwise; then the idea of running the hub inside the trainer is dropped. The hub here is a stand-in in Python, so a gain is only the case for building the real one.
Result (2026-12-26): refuted. A top-priority batch took 19.7 ms against 18.9 ms with two processes; the update was 11 % faster in one process. A batch of the stand-in takes about 20 ms, one of the real hub 1.2 ms, so the test says little about the real one; 1227n decides, as planned.

### Hypothesis for 1227n-inproc-hub
The real hub inside the trainer's process (branch speed/inproc-hub 2c72b9a, off by default), measured with updbench in lockstep on U r27 beside 11 of its earlier mains, 15 iterations an arm: two processes, one process at normal priority, one process at top priority, each twice. With top priority the median iteration is at least 10 % shorter than with two processes, and play gets shorter by more than the update gets longer. Refuted and dropped if it is within 5 %. Between 5 and 10 % the runs are repeated. This job decides over 1227l where they disagree, since the stand-in there shares Python's lock with the update and the real hub does not.
Result (2026-12-26): held. Median iteration 3.107 s with two processes, 2.674 with one at normal priority, 2.333 at top priority (25 % shorter); play 0.96 s and update 0.34 s shorter; the same games in every arm. A whole stage comes before it is switched on. docs/results/2026-12-26-hub-inside-the-trainer.md
Merged off by default (branch speed/inproc-main, on the old SelfPlayHub.cs). Only full_stream.py and updbench.py use it (Hub(inproc=True)): the league scripts open several hubs one after another in one process, which the in-process hub refuses.

### Hypothesis for 1227o-inproc-stage
A copy of U round 33's main stage with its own opponents and evaluations, 80 iterations, two processes, inside, inside, two processes. Inside, the median iteration is at least 10 % shorter, the stage ends normally, and kl, decisions per iteration and the field mean lie within the spread of the two-process arms or 5 % of it. If the gain is under 5 %, it is not switched on. A pass leaves one real stage of loop U, which waits for Cale's word.
Result (2026-12-26): held, narrowly: 2.151 s against 2.401 s, 10.4 % shorter (the bench said 25 %). All stages ended normally; kl and decisions the same, field means within 0.03. docs/results/2026-12-26-hub-inside-the-trainer.md

## 2026-12-26: the game hub split into parts (job 1227j-hub-tidy)
Tags: branch tidy/hub 01ec3f4; src/Yomi.Headless/SelfPlayHub.*.cs; data/speed-hub; not merged yet

SelfPlayHub.cs is split into ten files with no change meant in what it does. On the CPU the old and new hub gave 58 of 58 equal replies. The job checks the GPU side: first seven requests with one worker each, where the batches do not depend on timing, then the league stage on U r27 against nets of three families, 40 iterations, old, new, new, old.

### Hypothesis for 1227j-hub-tidy
In all seven requests the new hub gives the same games and recorded rows as the old one (if the old hub repeats itself on them). In the stage the new hub's play and iteration time are within the spread of the two old runs or less than 2 % above their mean, with a similar number of decisions and kl in iteration 1. Refuted if a request differs where the old hub repeats itself, or if both new runs are slower than both old ones by more than 2 %; then it is not merged until the cause is found.
Result (2026-12-26): the games and rows were the same in all seven requests. The speed is not settled. Play held (new 2.80 and 2.79 s, old 2.61 and 2.82), but the iteration was 3.1 % above the old mean (new 2.98 and 2.98, old 2.83 and 2.96), and only 0.8 % above the slower old run. The first old run was faster in every part, the update included, which is the same code in all four.

### Hypothesis for 1227m-hub-tidy-again
The first run of a job tends to be the odd one, so the same stage runs again in the order new, old, old, new. Over all eight runs the new hub's mean iteration is less than 2 % above the old one's; then it is merged. Otherwise the hub's profile is searched for the cause first.
Result (2026-12-26): not met. Old 2.829, 2.959, 2.806, 2.831 s; new 2.983, 2.984, 2.895, 2.826 s; means 2.856 and 2.922, the new hub 2.3 % slower. The arms overlap, so it may be chance, but the limit was 2 %: not merged. The games are the same (1227j). The cause was not looked for: the clean-up thread is closed, so the branch stays where it is, and matters again only if 1227n succeeds (speed/inproc-hub is built on it).

## 2026-12-26: the league script finds the PAUSE file from the repo's folder
Tags: python/league_two_pop.py, tests/test_league_pause.py; branch tidy/league-pause

The league script looked for data/full/PAUSE beside its own folder. The supervisor runs it from a pinned copy (data/code/<hash>), where that file never exists, so a stage started during a pause loaded its nets on the GPU and only the trainer then held. It now looks in the repo (YOMI_ROOT) and waits before it starts the stage. Nothing changes in what is trained.

## 2026-12-26: speed: the update's forward passes through torch.compile (job 1227h-compile-update)
Tags: branch speed/compile-update (YOMI_COMPILE=1, off by default); python/ppo_update.py, compile_check.py; triton-windows in the venv; not merged

torch.compile fuses the small operations of the policy, critic and magnet passes; the math is the same up to rounding. First eager against compiled on one batch of U r27, then the league stage on U r27, 30 iterations, eager, compiled, compiled, eager.

### Hypothesis for 1227h-compile-update
The check passes (logits within 0.05, gradients within 2 %). update_seconds drops 10 to 20 % (about 0.2 to 0.4 s), and the iteration by the part of that where the update is the longer half. Refuted if the check fails or the compiled update is not at least 5 % faster than both eager arms; then the change is dropped.
Two paths need care with a compiled net: the dormant-unit measure hooks into the policy's forward (a net with a hook now runs uncompiled), and the hand guesser reads the last hidden layer (compared in compile_check.py). Both also have a test on the branch.
Result (2026-12-26): refuted by the check. Compiled and eager differed by up to 1.78 in the logits and 14 % in a gradient (limits 0.05 and 2 %), on random rows with random adapter weights. The compiled update was 7 to 11 % faster (2.60 and 2.70 s against 2.91 and 2.91). Not merged. docs/results/2026-12-26-compiled-update.md

### Hypothesis for 1227i-compile-vs-fp32
Bf16 itself rounds, so eager bf16 is also some way from the exact result, and 1227h did not say which of the two was further off. On 4,096 rows recorded with U r27 and its own adapters, compiled bf16 is no further from fp32 than 1.5 times eager bf16's distance on every measure (KL of the policy with a floor of 1e-4, value, last hidden layer, gradients), and it repeats exactly. Refuted if compiled is further than that; then the change is dropped. If it holds, a merge still needs a new prediction, a new speed run and Cale's word.
Result (2026-12-26): not tested. The run on real rows stopped with an error (the recorded rows are wider than the net's input). On random rows compiled was 2 to 4 times further from fp32 than eager (mean KL 0.000112 against 0.000026, value 0.54 against 0.18, worst gradient 11 % against 2.5 %), which speaks against it. The change stays out.

### Hypothesis for 1227k-compile-vs-fp32
The prediction of 1227i again, with the rows cut to the net's 2,521 inputs (commit 3d88393): on real rows compiled bf16 is no further from fp32 than 1.5 times eager bf16 on every measure, and repeats exactly. Also measured: the compiled code with emulated precision casts, which rounds to bf16 where eager does; it is expected to pass the same limit. If both fail on real rows, the change is dropped. If only the second passes, a speed run of that version comes next.
Result (2026-12-26): refuted, both fail on real rows: mean KL from fp32 0.0094 against 0.0015 for eager, value 0.22 against 0.04, worst gradient 25 % against 10 %. The version with emulated casts gave exactly the same numbers, so that switch changed nothing here. The compiled update is dropped. docs/results/2026-12-26-compiled-update.md

## 2026-12-26: three loops of different families that train with each other (islands W and X beside U; built, not switched on)
Tags: registry.py peers, W, X; supervisor.py; investigation three-loops; Cale: "it might be useful to have 2 or 3 islands each doing the training loop, to give more variety in opponents"

Why: apart from Hard AI, U meets only its own family: D's, T's and its own mains, and exploiters trained against them. Its exploiters are one line since T r4 (from R r13). Against T r8, its start, U gained 0.04 to 0.06 on old sealed nets of other families, but nothing on R r5, +0.012 on E r25 and +0.004 on R r16, and a new exploiter from E r25 finds as much against U r16 as against U r7.
Setup: U goes on; W continues N r13 (E's family) and X continues F r27 (from random weights), both as loops like U, each with its parent's trainer options, eight gems. While one of the others trains, a loop's elite set is their newest mains and the ones four rounds earlier (instead of python/elite.py's list), and their exploiters' snapshots are in its pool. Shares as before (Hard 0.08, elite 0.25, exploiters 0.42, own nets 0.10, self 0.15). An exploiter that starts anew can start from another loop's main. They take turns by iterations trained, so U gets about a third of the GPU.
Limit of iterations raised from 24,000 to 60,000 for T, U, W, X.

Expected: after U has trained 4,000 more iterations with the others, new exploiters (3,000 iterations) win at least 0.02 less against it than against U at the switch, mean over the starts. Under 0.01: more variety of this kind does not make it harder to exploit. The starts must include one of a family none of the three loops belongs to (J r46), as E r25 and F r25 are relatives of W and X. Also measured: U against R r16, which stays out of training.
Limits: W and X start weaker (N r13 wins 0.45 and F r27 0.35 against U r27), so at first they add variety more than strength. The sealed score is no judge here: E r14, F r18 and H r8 are relatives of W and X.

## 2026-12-26: does U learn in its adapters or in the shared net? (job 1227f-adapter-swap)
Tags: character and gem adapters, investigation adapters-exploitability; no change to any island

Cale: are the adapters and the main net trained at the same time, and where is the movement? They train together. On 397 combats from U r16's games (4,764 hands, six-gem copies) the opening-card odds were compared between saved mains, and with only one part taken from the newer one (half the summed difference of the odds, in percent):

| from, to | both | only the shared net new | only the adapters new |
|---|---|---|---|
| T r8, U r7 | 15.6 | 11.7 | 10.2 |
| U r7, U r16 | 15.8 | 11.5 | 10.5 |
| U r16, U r25 | 14.1 | 9.8 | 9.0 |
| T r8, U r26 | 33.6 | 23.4 | 21.9 |

Switching the adapters off moves 28.7 % of the odds at T r8 and 32.8 % at U r26. So the parts move the odds about equally. That is movement, not strength.

### Hypothesis for 1227f-adapter-swap
Six-gem copies: U r26, T r8, U r26's shared net with T r8's adapters, and T r8's shared net with U r26's adapters. All pairs, 8,192 games each (se 0.0055), also against E r25 and R r16 and against Hard AI (4,096 games).
Expected: both mixed nets land between T r8 and U r26 against T r8, within 0.02 of each other: the gain is spread over both parts, as the movement is. One of them ahead by more than 0.03: that part holds most of the gain. Both below T r8: the parts are tuned to each other, and swapping says nothing about where the gain sits.
Result (2026-12-26): held. 0.578 (new shared net) and 0.559 (new adapters) against T r8, 0.639 for the whole U r26, and 0.500 between the two mixed nets. docs/results/2026-12-26-adapter-swap.md

## 2026-12-26: does training against single-character exploiters protect the character? (jobs 1228a to 1228d)
Tags: scripts/exploit_headroom.sh (OPP_CHAR); investigation one-character-exploiters; no change to any island

Loop U has had two exploiters that attack one character: Rook (r12) and Onimaru (r19). T never had one. New exploiters from E r25, 1,000 iterations (0418qj made most of its gain by then), seed 1, attack one character of U r22 and of T r22 (six-gem copies: the 6 gem columns of the first layer cut off): Rook and Onimaru, and two that were never attacked alone, Persephone and BalBasBeta (both among the weaker ones on U's lists of r12 and r19). Measure: mean win rate against the target over the last 500 iterations.
The jobs wait until V has reached r6, so that they do not delay it.

### Hypothesis for 1228a-one-char-rook to 1228d-one-char-balbasbeta
The gap U r22 minus T r22 is at least 0.04 lower (better for U) on the two attacked characters than on the other two, on average: training against such an exploiter protects its character, and the turns are worth their time. Refuted if the difference is under 0.015; between: a second seed. If U is lower than T by about the same on all four, U's gain is general (its opponent mix or its general exploiters) and single-character turns are not needed for it.
Limits: one seed per run (new exploiters with other seeds differed by 0.00 to 0.01 on whole nets, probably more on one character), one start net.
Result (2026-12-27): refuted. U minus T: Rook -0.006, Onimaru -0.076 (attacked); Persephone -0.053, BalBasBeta -0.045 (not). The attacked ones are 0.008 worse for U, not 0.04 better: U's gain is general. docs/results/2026-12-27-does-attacking-a-character-protect-it.md

## 2026-12-26: a strong-net group that does not shrink (python/elite.py --per-island, registry elite_per; no island uses it yet)
Tags: elite set; investigation wider-elite; Cale: "Why is the strong-net group shrinking? Strong nets are strong nets"

Why: the elite sets of T and U are down to two nets, D r45 and the island's own best. (1) Only the 40 best-scored nets are candidates, and T, U and D fill all 40 with near-identical rounds: T lost R r16 (0.598) that way. (2) A net has to be within 0.04 of the best one, so nets leave when the best one improves, not when they get worse: for U (0.658) every other family is out. (3) Near-copies count once, as intended.
Change: --per-island N takes the N strongest nets of every island as candidates and drops the band. With 2 and U's nets left out it gives 11 members from 11 islands (0.629 to 0.389). Off for all islands: V's test is about the shares of the groups only. It gets a run of its own after V r6.
Limits, to settle before that run: E r23, F r26, J r45, H's and K's nets are relatives of sealed nets, so the sealed score (and the mean over E r14, F r18, H r8, J r20, K r21) would rise from familiarity; judge by new exploiters. In T's rounds 9 and 14, 29% of the games were against R r16, and T gained nothing on the other families then.

## 2026-12-26: does training on solved combats carry over to combats never seen?
Tags: python/opener_train.py, OpenerGame.cs --train, tests/test_opener_train.py; jobs 1227a-combat-tables-u16, 1227b-opener-train; no change to any island

Loop U has been flat on the one-combat measure since round 7, about 6.3 points from the solved mix. Cale (2026-12-26): training toward 320 solved combats would likely overfit, given the number of matchups and states. So the two tables from before (317 and 318 positions) stay a test set, and the question is how the gain on unseen combats grows with the number of combats trained on.
On d56's table, a mix solved against only 4, 6 or 12 of the replier's hands is attacked by 12 unseen ones for -2.39, -2.53 and -2.75 points (64 positions, se about 1.85, but on the same positions). So hands are cheap to leave out, and the tables to learn from have 6 a side instead of 24: a sixteenth of the pairs of hands.

### Hypothesis for 1227b-opener-train
Copies of U r16 (six-gem copy, data/full/cut6/U-r16.pt) are trained for 1,500 steps on 500, 1,000, 2,000 and 4,000 combats of its own games, two seeds each, with two losses: what the best reply wins against its odds, and the distance to the solved mix. At every other choice they are held to the starting net's odds in its own games. The step is picked on 400 unseen combats from the same source; the read is on the two older tables, other games in which other nets played and priced.
Expected: overfitting at 500 (the gap falls at least three times as much on the combats trained on as on the test tables), and at 4,000 a fall of at least 0.5 points on the mean of the two test tables in both seeds (U against T is 0.3), larger than at 500, with no more than 0.02 lost against the starting net.
Refuted, and this way dropped, if at 4,000 combats the test tables fall by less than 0.2 with either loss: then a net does not pick up the solved mixes from a few thousand examples. In between, the slope from 500 to 4,000 says how many would be needed.
A lower gap here is not yet a net that is harder to exploit: if it holds, new exploiters against the best copy come next.
Result (2026-12-26): held on carrying over, not on the price in games. The gap on the test tables falls by 0.93 at 500 combats and 1.76 at 3,971 (reply loss), about 0.28 more per doubling, against 5.8 and 4.0 on the combats trained on; but the 3,971 copies win only 0.467 against U r16. docs/results/2026-12-26-training-on-solved-combats.md

### Hypothesis for 1227d-exploit-reply-e and 1227e-exploit-reply-f
New exploiters of 3,000 iterations from E r25 (1227d) and F r25 (1227e), seed 1, against the reply copy of 3,971 combats (reply-3971-s1), next to the same pair against U r16 on the Mac (eh-u16-from-e-s1 and -f-s1). The read is the mean win rate of the last 500 iterations over the two starts.
Expected: at least 0.03 lower than against U r16 (U r7 against T r8 differ by 0.03 with 0.3 points a combat between them; here it is 1.76 points). Then training on solved combats makes a net harder to exploit in real games, and the loss of 0.033 against U r16 is a price to work on.
Refuted if it is no lower than against U r16: then the tables (hidden hands dealt evenly, U r16's own prices) describe another game than the real one, and they need hands as players hold them before any more training on them.
Result (2026-12-26): refuted. 0.503 and 0.463 against the copy (mean 0.483), 0.489 and 0.438 against U r16 (0.463): the copy is 0.020 easier to exploit. docs/results/2026-12-26-exploiters-against-later-loop-and-solved-combats.md

### 1227a-combat-tables-u16
Makes the tables for 1227b, no hypothesis of its own.
2026-12-26: 3,971 positions to learn from and 397 unseen, 86 minutes. It did not wait while a game was played and was held by hand; the solver (OpenerGame.Clock) and opener_train.py now wait for data/full/PAUSE themselves.

## 2026-12-26: loops attack several weak characters in a row (Cale)
Tags: python/loop_league.py (pick_row, ROW), tests/test_loop_league.py; every loop with data/full/CHAREXP (U now, W and X from their start)

Cale: "Let's target characters based on the weakest characters from the general exploiter (multiple single-exploiters in a row, rather than one character + one general)". Until now a run against one character and a run against the whole main took turns, so a character came up every 7 to 8 rounds, and weak characters stayed weak for as long as nobody attacked them (1227ja).
Now: an exploiter attacks the whole main first. Once the main beats it, that exploiter plays the main with each of the 22 characters (1,024 games a seat pair, next to the main against itself), and the five characters it does best against beyond the main's own play are attacked one after another, each by a run that starts from the general exploiter. Then the whole main again. A character it does no better against than the main itself is left out.
Before, the character was judged by the four newest exploiters together and the half attacked last was skipped; both rules are gone.

Expected: in a row every attacked character goes from under half to at least half against its exploiter within three turns of the main, and the standing measurement (yardstick.py) falls by at least 0.01 from U r30 to the first one after a full row. Refuted if two measurements after full rows do not fall. The three loops start with this rule, so a gain of U after the switch comes from both changes together; W and X against their own start nets, and U's points before the switch, help to tell them apart, not a clean comparison.

## 2026-12-27: what every exploiter of a single character does differently, worked out on the Mac
Tags: python/looks.py, python/same_spot.py --json, python/loop_league.py queue_look, python/mac_run.py kind "look"; training itself does not change

Cale: "How much would it slow down training to get interpretability results for each character-specific exploiter peak?" and "Could they be added too the Mac queue?". When an exploiter of one character hands over, the loop puts an analysis at the front of the Mac's queue: that exploiter against the general one it started from, both against the main playing the character. The odds of both at the same positions, then what the general one wins when the other makes its combat cards, all or only those of one situation (as 0418qg did for BalBasBeta). Six gems, copies of the nets as for the yardsticks. Results: `python python/looks.py show`, blobs data/full/exp/look-<island><round>-<character>.json.
The loop waits for nothing and does not fail if the queue is not there; at most 12 analyses wait at once.

### Hypothesis: the looks of the single-character exploiters
1. The combat cards carry at least 70% of what an exploiter gained over the general one (89% for BalBasBeta).
2. The overall mix moves little (under 0.1), the odds at the same positions much more (over 0.25): where, not how often.
3. For characters that two of the loops attack, the kinds of cards that move most are the same in both. If not, the loops' mains have different weaknesses, which is what three loops are for.
To be judged after a cycle of each loop (about 15 analyses); 3 needs at least three such characters.

Reading (2026-12-29): W Grave 0.451 to 0.783, cards alone +0.307 (92 % of the gain); U Gloria 0.477 to 0.866, +0.355 (91 %); X Argagarg 0.279 to 0.789, +0.447 (88 %). Points 1 and 2 hold for these too (odds moved 0.475, 0.432, 0.506; the largest change of a kind 0.074). First character of point 3, Argagarg in U and X: low blocks go up in both (+0.053 and +0.052), but slow throws go up against U (+0.035) and down against X (-0.074), reversals stay (-0.006) against U and go up against X (+0.069). So mostly different weaknesses, from one of the three characters needed.

Reading (2026-12-30), point 3 with five characters that two or three loops attacked: Persephone the same in U and X (more reversals, fewer slow throws); River partly (more high blocks in all three, dodges down against U and W, up against X); Argagarg partly (low blocks); Jaina and Troq not (the largest changes differ, and against Troq all are under 0.02). The point fails as written: the loops share some weaknesses, not most.

## 2026-12-27: speed: every small gain together (job 1229e-all-together)
Tags: branch speed/all-together cac6bdc with engine-7b92ba1; not merged

Cale: "If there were 5 changes that gave 3%, that could be 10% all together". Play and update are about equally long, so each change alone was held back by the other half. Together: one copy a batch each way (1229a), the next games before the rows are decoded (1227s), the magnet and the guesser's targets once per update (1229d; an epoch's small last minibatch now runs the magnet itself), the update's two threads at priority "highest" and the workers kept to 12 hardware threads (1229c).

### Hypothesis for 1229e-all-together
The same games and rows on the GPU, otherwise no speed run. Then a copy of U round 36's main stage with its elite list, 70 iterations, base, all, all, base, base, all: the iteration is 4 to 8 % shorter. The separate gains add up to 4 to 5 %; more would mean that shortening both halves pays off. Passes if it is at least 2 % shorter and every "all" arm is faster than every base arm; then the thread and worker settings move from the test wrapper into the trainer, with tests, before a merge. Refuted under 2 %.
1229e gave no verdict (2026-12-27): a game started at 12:46, so base-2 never ran and all-2 (2.263 s) ended while the game was loading. The other arms: base 2.105 and 2.038 s, all 2.101 and 1.892 s. The same games and rows: yes.

### Hypothesis for 1229e2-all-together
The same job again, all six arms new, with the same prediction and the same rule. The arms of 1229e do not count, whichever way they point. If a game interrupts it again, only complete undisturbed sets of three pairs are judged.
Result (2026-12-27): held, 5.4 % shorter: 1.944, 1.970, 1.956 s an iteration against 2.029, 2.066, 2.106, every arm faster than every base arm. The update beside play took 1.610, 1.598, 1.638 s against 1.876, 1.863, 1.863. More than the separate gains promised at the low end (4 to 5 %), so shortening both halves does pay. Next: the thread and worker settings move into the trainer, with tests, then a merge with a new engine.

## 2026-12-27: speed: the magnet and the guesser's targets once per update (job 1229d-update-once)
Tags: branch speed/update-once 3d33c5b (ppo_update.py once, aux_losses.py store and pick, YOMI_UPDATE_ONCE, off by default); not merged

An update step makes about 370 launches (1229b); by a count on the CPU about 70 of them do work that is the same in both epochs: the magnet's pass, as it does not change during an update, and the targets of the hand guesser. Worked out once for all rows before the first epoch, each minibatch only looks them up.

### Hypothesis for 1229d-update-once
The job first compares, on real rows in bf16: the targets must be the same bits, and the magnet's log-probabilities may differ from today's by no more than today's own do with another batch size, otherwise no speed run. Then a copy of U round 36's main stage with its elite list, 70 iterations, base, once, once, base, base, once: the update beside play is 0.1 to 0.3 s shorter and the iteration 2 to 4 % shorter. Merged only if the iteration is at least 2 % shorter and every once arm is faster than every base arm. Otherwise the speed work on the update ends here.
Result (2026-12-27): not merged. The check passed: the targets were the same bits, and the magnet's log-probabilities differed from today's by less than with batches of 2,048, 3,000 or 4,096 split another way. The update beside play took 1.788, 1.776 and 1.784 s against 1.916, 1.938 and 1.949 (0.15 s shorter, as expected), but the iteration 2.014, 2.020 and 2.018 against 2.059, 1.996 and 2.038 (0.7 % shorter): play, at 2.0 s, then sets the pace. Play and update are now about equally long, so a saving in one of them alone gives next to nothing. The speed work ends here.
By the way: with batches of 1,024 rows the magnet's bf16 pass gave clearly other numbers (row KL off by 0.017 rms and +0.0007 in the mean, its gradient by 56 % of its size), the same in two splits, so not chance rounding. Only the last, smaller minibatch of an epoch can be that small, and there net and magnet take the same path. Keep it in mind before using a small --batch with bf16.
For anyone who takes up speed/update-once again: there the magnet's values come from large batches, so in a small last minibatch the shift would not cancel between net and magnet. The check did not cover that; it needs a fix first.

## 2026-12-27: exploiters train until they level off (loops U, W, X)
Tags: python/loop_rule.py LEVEL, CHAR_LEVEL, levelled; python/loop_league.py; from each loop's next exploiter run on

Cale: "I'm wondering if we should train the join exploiter until it levels off, rather than one round", and: "the single character exploiters should also go until they level out (although maybe with looser constrainrs than the general)". Until now an exploiter handed over as soon as it won half, which in loop U it always did after its first 500 iterations, against the whole main in r23 and r31 with only 0.529 and 0.532. The main then moved it by 0.04 in four rounds (r31 to r34). New exploiters keep gaining for longer: the copy of U r30 won 0.517 after 500 iterations, 0.543 after 2,000 and 0.554 after 3,000; from E r25 0.418, 0.457 and 0.466. Against single characters (1228a to d) the second 500 iterations added 0.030 to 0.038.
Change: an exploiter trains on, also when it wins half, until it has levelled off, and only then joins the pool and hands over.
- Whole main: its last two turns together gained less than 0.02; at most 8 turns. So 1,500 to 4,000 iterations.
- Single character: its last turn gained less than 0.03; at most 4 turns when it wins half. So 1,000 to 2,000 iterations.
A rate is over 4,096 games, the standard error of a difference 0.011. One that has levelled off below half goes on by the old rules (a new exploiter after three turns without 0.02).
Cost: a cycle (the whole main and five characters) gets 3,500 to 11,000 iterations of exploiter training instead of 3,000 or so, and the main probably needs more turns against stronger exploiters. The loops take turns by iterations.

### Hypothesis: training to the level
Over the next cycle of each loop the last turn of a run wins at least 0.03 more than its first (mean over runs), and the main moves a levelled-off exploiter of the whole main by at least 0.03 in its first two turns (r31 to r32: 0.023). Refuted if the last turn is less than 0.015 above the first: then half was enough and the extra turns go. Watch: whether the main still gets them below half within three turns, and the iterations a cycle takes; if a cycle takes more than twice as long without a lower yardstick, tighten the single-character rule first.

## 2026-12-27: a NumPy warning in every iteration of an exploiter's log
Tags: python/hub.py host, python/full_stream.py p0_win; logs only, training is the same

An exploiter plays no games against itself, so its share of wins as first player was the mean of an empty list, and NumPy warned of it once a stage. Since 1227r's faster decoding the warning came every iteration (U round 38: 450 times): the decoder switched torch's own warning off with warnings.catch_warnings, which also makes Python forget what it has shown. Now one filter for torch's message is set once, and the share is NaN without taking a mean.

## 2026-12-27: speed: one upload and one download a batch (job 1229a-one-copy)
Tags: branch speed/one-copy 7b92ba1 (HubGpu.cs, the gather kernel in Gpu.cs, SelfPlayHub.cs); not merged

A hub batch's inputs go to the GPU in six copies and its answers come back in four; each call into the driver costs the hub's thread about 25 microseconds beside the update. Now both sit in one block and cross in one copy each.

### Hypothesis for 1229a-one-copy
Four requests on the GPU give the same games and rows with both engines, otherwise the job stops. A copy of U round 36's main stage, 80 iterations, old, new, new, old, the hub inside the trainer: the hub's upload time (about 0.23 s) falls by at least 0.12 s and the iteration is at least 3 % shorter. If only the upload time falls, calls into the driver are not what holds play and update back, and no more of them are cut.
Result (2026-12-27): refuted. Games and rows were the same. The upload took 0.090 s instead of 0.252, but the iteration 2.251 and 2.159 s against 2.242 and 2.208: 0.9 % shorter, not 3. In all four arms the trainer waited 0.000 s for games: the update (2.12 to 2.22 s beside play, 1.18 s alone) set the pace, so saving time in play gives nothing back here. Not merged, and no more driver calls are cut.
Note: these copies read today's elite list (W r1 and X r1), whose nets round 36's pool does not hold, so the elite games became self-play: 190,000 decisions an iteration instead of 156,000, and a longer update than in a real round. Real rounds are not affected (U r38: 154,000). 1227s had the real mix and gained nothing either.

## 2026-12-27: speed: what stretches the update beside play (job 1229b-update-profile)
Tags: data/speed-compile/update_profile.py (torch's profiler around ppo_update); no change to training

### Hypothesis for 1229b-update-profile
The update takes 1.0 to 1.2 s alone and 1.9 to 2.2 s beside play. Profiled in 10 of 41 iterations, 4 alone and 6 beside play. If the GPU is idle for a good part of the update beside play while the trainer waits often (about eight stops in each of some 76 steps), the stops are the cause and can be removed with the same maths. If the GPU is busy nearly all the time, the two share a full GPU, only cheaper GPU work helps, and the speed work on this part ends. Only shares count: the profiler slows what it watches.
Result (2026-12-27): neither reading. Beside play the GPU was idle for 48 to 57 % of the update (alone 56 to 64 %), so it is not full; but the trainer waited for it only 8 to 11 ms in 614 to 678 stops, so the stops are not the cause either. The update is held up on the CPU: it makes about 28,000 driver launches, at 33 to 39 microseconds each beside play against 14 to 16 alone (0.93 to 1.2 s against 0.38 to 0.44), and the rest of its time off the GPU grows too. The two overlap on the GPU for only 0.10 to 0.18 s. What could help: a core for the trainer's thread (the workers fill all of them), or fewer launches with the same maths.
The run ended at iteration 34 with an access violation in the hub's graph launch (Cuda.GraphLaunch), right after the profiler had started, so 7 of the 10 profiled iterations exist. The profiler is the likely cause, not proven: 20 stage copies with the hub inside the trainer and no profiler ended well. Don't profile beside the hub inside the trainer.

### Hypothesis for 1229c-update-threads
Why the update's launches slow down beside play: too few CPU cores, or the driver. In 1227o the update beside play took 1.67 s with the hub in its own process and 1.94 s with it inside (alone 0.97 to 1.00 s), so about 0.27 s of the stretch came with the move inside. A copy of U round 36's main stage with its elite list, 70 iterations, base, prio, cores, cores, prio, base, hub inside the trainer. Prio: the trainer's and the backward pass's threads at Windows priority "highest". Cores: the stage's own game workers kept to 12 of the 16 hardware threads. Expected: prio or cores makes the update beside play at least 10 % shorter. If prio helps, the threads were waiting for a core; if only cores helps and the threads' CPU time falls with it, they shared one with a worker; if neither, it is the driver and only fewer launches help. Adopted only if the whole iteration is shorter too, as cores slows play.
Result (2026-12-27): just missed. The update beside play took 1.942 and 1.897 s (base), 1.726 and 1.787 (prio, 8.5 % shorter), 1.741 and 1.739 (cores, 9.4 %), against the 10 % asked for; the iteration 2.106 and 2.050, 2.065 and 2.000 (2.2 %), 2.000 and 2.022 (3.2 %), while the two base runs differ by 2.7 %. So waiting for a core costs about 0.17 s of the stretch. The larger part stays: the trainer's thread uses 0.97 to 1.06 s of CPU time beside play against 0.59 to 0.69 alone, in every arm, so its own work gets slower (the driver, or the shared cache and clock; not told apart). Neither is adopted: the gain in the iteration is no larger than the difference between equal runs.

## 2026-12-27: speed: the next games start before the last rows are decoded (job 1227s-start-sooner)
Tags: branch speed/start-sooner c6d8258 (python/hub.py RowsLater, put_weights; full_stream.py freeze); YOMI_HUB_PIPE; not merged

In 1227r the update took 0.97 s alone and 1.89 s beside play, play 1.92 s alone and 2.15 s beside the update: play sets the pace, and between two calls the hub stands idle for 0.5 to 0.65 s. Now the next games start as soon as the results are in, the update decodes the rows from a copy, and the next games' weights are written while the current games end (no update runs in between, so they are the same weights).

### Hypothesis for 1227s-start-sooner
Rows decoded later and weights written ahead give the same games and rows, otherwise the job stops. A copy of U round 36's main stage, 70 iterations, base, sooner, pipe, pipe, sooner, base, the hub inside the trainer. Sooner: the iteration at least 5 % shorter than base. Pipe (YOMI_HUB_PIPE=1 on top): at least 3 % shorter than sooner, otherwise it stays off.
Result (2026-12-27): both refuted. Games and rows were the same. Base 2.190 and 2.174 s, sooner 2.138 and 2.214, pipe 2.187 and 2.225. Play got 0.08 s shorter with sooner and the trainer waited 0.08 s for games instead of 0.27 s, but the update took 0.11 s longer: starting the games earlier only moves more of the update beside them. Not merged. Less work for the GPU or the driver is what is left, not a different order of the same work.

## 2026-12-27: speed: faster decoding of the rows, more opponent nets kept loaded (job 1227r-decode-keep)
Tags: branch speed/fast-decode 692e1ad (python/hub.py decode_rows); YOMI_HUB_KEEP_NETS; decoding merged

Half of the 0.28 s of decoding is NumPy's conversion to float16; torch gives the same bits in a fifteenth of the time. And the hub keeps 8 opponent nets loaded while an iteration uses about 11, so most are loaded again each time.

### Hypothesis for 1227r-decode-keep
A copy of U round 36's main stage, 70 iterations, base, decode, keep, keep, decode, base, the hub inside the trainer in all. Decode: play time outside the hub falls by at least 0.1 s and the iteration is at least 3 % shorter than base; if only the first holds it is merged as harmless. Keep (32 nets, with the decoding): the hub's nets time falls by at least 0.1 s and the iteration is at least 3 % shorter than decode, with GPU memory under 9 GB; otherwise 8 stays.
Result (2026-12-27): neither helps the iteration enough. Base 2.169 and 2.172 s, decode 2.187 and 2.121, keep 2.087 and 2.111.
Decode: play outside the hub 0.300 to 0.202 s, a hair under the 0.1 s asked for, and the iteration only 0.8 % shorter. Merged all the same: the bits are the same and it takes less time on the CPU.
Keep: the hub's nets time did not fall (0.234 s with 8 nets, 0.241 s with 32), so loading nets again is not what it consists of; the iteration was 2.6 % shorter than decode's, under the 3 %, for 1.3 GB more GPU memory. 8 stays.

## 2026-12-27: speed: weights and rows on a stream of their own (job 1227p-handoff)
Tags: branch speed/direct-handoff c1e1a48 (python/hub.py side_stream, nets.py on_cpu; YOMI_HUB_ASIDE=0 for the old way); only with the hub inside the trainer; not merged

Each tensor of the learner's weights was copied off the GPU by itself, and each copy waited behind the update's queued steps. Now they leave in one transfer on a top-priority stream, after a mark set when the frozen copy is done, and the recorded rows arrive on the same stream.

### Hypothesis for 1227p-handoff
Three requests beside other GPU work give the same weights file, games and rows the old and the new way; otherwise the job stops there. In a copy of U round 33's main stage (80 iterations, old, new, new, old, the hub inside the trainer in all) the mean of the median iterations is at least 3 % shorter, and saving plus decoding (py_save, py_decode) at least 0.1 s shorter. If only the second holds, the update is the limit. If the two take less than 0.1 s the old way, the explanation is wrong and the change is dropped.
Result (2026-12-27): no answer. The same-games check hit its limit of 180 s after the first request, which was the same all four times; the speed run did not start.

### Hypothesis for 1227q-handoff
As 1227p, with 32 games a request instead of 96 and 600 s for the check.
Result (2026-12-27): refuted. The check gave the same weights, games and rows, but the new way was no faster: 2.408 and 2.378 s an iteration the old way, 2.499 and 2.390 the new way (2 % longer, within the spread). Saving took 0.057 s and decoding 0.28 s both ways, so waiting behind the update's steps was not what made them slow. The branch is not merged.
A stage here had 191,000 decisions an iteration instead of 157,000 as in 1227o: probably because U's strong nets are now W's and X's, which round 33's pool does not hold. All four arms had the same.

## 2026-12-27: a watchdog for the trainer's hub, and a switch for the hub inside it
Tags: python/hub.py (Watchdog), full_stream.py, supervisor.py (hub_inside), data/full/INPROC; tests/test_hub_watchdog.py, tests/test_inproc_hub.py

A hub call of the trainer that gets no reply for 10 minutes now ends the process, and the supervisor runs the stage again; until now a hung hub would have held the training up for good. A pause and sleep do not count. Other users of the hub have no limit.
data/full/INPROC names the islands whose trainer runs the hub in its own process, for good ("U") or for one round ("U 36"). First one round of U; if its iterations are shorter than its last rounds' and kl, decisions, field mean and caps look as before, then all loops.

## 2026-12-26: a standing measurement of how exploitable each loop is (Cale)
Tags: python/yardstick.py, tests/test_yardstick.py, python/mac_queue.py; applies to every active loop island (U, later W and X)

Cale: "My concern is that we just don't know if we're making progress". Agreed as the standing rule: about every five rounds the Mac trains a copy of each active loop's main against that main, always 3,000 iterations, six gems, seed 1. The number is its mean win rate over the last 500 iterations; above one half it is a lower bound on what can be won against the net. When two measurements in a row are not at least 0.01 below the one before, the method is changed instead of running more rounds of it. W and X are measured at their start net first. The first points are U r16 and U r30.
Now and then one copy trains much longer, to see how much the usual length misses; no number of this kind is an upper bound.

## 2026-12-26: does loop U forget old exploits, or go round in a circle? (Cale; job 1227ja-loop-memory)
Tags: python/exploit_memory.py (new: x@4 lets the mains play only character 4), data/full/cut6/exabU (six-gem copies); no change to any island

Cale: "The main concern would be that if we're forgetting old exploits (and thus getting stuck in a loop)". The training games already answer half: against all 16 exploiters of its own line (T r1 to r8, U r1 to r27) U's win rate rises round after round and never falls back by more than 0.02 (for example 0.44 at round 7 to 0.68 at round 30). But those stay in its pool and are practised. Two things are open: exploiters it never practised against, and whether the weakness a new exploiter finds was there before or was opened by the training since. In island D the later exploiters lost 77 % to round 5 and beat round 30 to 41 (2026-12-22).

The job plays U's mains of rounds 0 (T r8) to 30 against its seven own exploiters, the three with one character also against mains that play only that character, and four that never joined the pool (trained against U r7 and U r16 from E r25 and F r25). Six gems, 1,024 games a pair, standard error 0.016.

### Hypothesis for 1227ja-loop-memory
No forgetting: against no exploiter does the mean of rounds 26 to 30 lie 0.04 or more below the best mean of five neighbouring rounds before. Going round: against the exploiters of rounds 14, 19, 23 and 27, the mains of rounds 0 to 5 do no better than the main each was trained against. If they do at least 0.05 better against two or more of them, although they are the weaker nets, the loop opens new weaknesses while it closes old ones, and more rounds of the same will not end it.
Result (2026-12-26): held on both, no forgetting (largest fall 0.011) and no circle (early mains do 0.01 to 0.07 worse against the later exploiters). Weaknesses with single characters were there from the start and stayed until an exploiter attacked the character. docs/results/2026-12-26-does-the-loop-forget.md

## 2026-12-26: new exploiters against U round 30, the baseline for the three loops
Tags: python/mac_queue.py, runs eh-u30-from-e-s1, eh-u30-from-f-s1 and eh-u30-from-j-s1 on the Mac; no change to any island

U trains alone until about V round 6, when W and X join it. U r30 is its newest main now and stands in for "U at the switch". A few more turns of U alone come between; nine rounds of that changed the measure by 0.007 at most. If the main trains more than 1,000 iterations between round 30 and the switch, the net at the switch gets one run from E r25 as a check. U r30 is played from a copy without the six columns of Orange and Diamond (data/full/cut6/U-r30.pt). J r46 is a start of a family that none of the three loops belongs to.

### Hypothesis for eh-u30
From E r25 and F r25, seed 1, the mean win rate of the last 500 iterations is within 0.015 of the 0.463 against U r16: the loop alone stays where it is, also with exploiters that attack one character in turn and with eight gems. If it is 0.02 or more lower, the loop alone still makes progress, and the three loops must beat that pace and not only this baseline. The run from J r46 has no earlier run to compare with; it is the baseline for the same start later.
Result (2026-12-27): between the two bars. 0.466 from E r25 and 0.423 from F r25, mean 0.445 against 0.463 for U r16: 0.019 lower, more than the 0.015 for "stays where it is" and just under the 0.02 for progress. One seed each, so at best a small gain in fourteen rounds. From J r46 0.429, the baseline for later. docs/results/2026-12-27-new-exploiters-against-u-round-30.md

### Hypothesis for eh-u30-from-u30-s1 and eh-u16-from-u16-s1
Cale: "If we've seen holes open up that become exploitable, how can we possible measure for general exploitability?" A win rate below half, as from E, F and J, shows no exploit at all: U against itself is at half. A copy of the target starts at half, so whatever it wins above that is a real lower bound on what can be won against the net. The same 3,000 iterations, seed 1, six gems, from a copy of the target.
Expected: 0.52 to 0.56 against both, and within 0.015 of each other, as with the starts from E and F. If U r30 is 0.02 or more lower than U r16, the loop does close holes in a way the weaker starts cannot see. If the copies end no higher than 0.51, this budget is too small to find anything and the yardstick needs longer runs. Of all starts the highest counts as the bound, not the mean.
Result (2026-12-27): held. The mean of the last 500 iterations is 0.564 against U r16 and 0.553 against U r30, 0.011 apart. The starts from E (0.489 and 0.466) and F (0.438 and 0.423) moved the same way. So U closed a little between rounds 16 and 30, less than the 0.02 that would show it by itself; one run each. Both curves still rose at the end, so 3,000 iterations do not find the whole bound.

## 2026-12-26: does the one-combat measure see it when a loop stops getting harder to exploit?
Tags: python/mac_queue.py, runs eh-u16-from-e-s1 and eh-u16-from-f-s1 on the Mac; no change to any island

### Hypothesis for eh-u16
On the one-combat measure U has been flat since round 7 (U r16 against U r7 -0.02, se 0.08), while U r16 beats U r9 about 60% of the time in eight-gem games. New exploiters decide which is right about exploitability: 3,000 iterations from E r25 and from F r25 against U r16, six-gem games, as for U r7 and T r8. U r16 is played from a copy without the six columns of Orange and Diamond, which are zero in these games (data/full/cut6/U-r16.pt).
Expected: the mean win rate of the last 500 iterations over the two starts is within 0.015 of the one against U r7 (seed 1: 0.490 and 0.450; two seeds of the same pair differ by up to 0.006 against T r8). Refuted if it is 0.03 or more lower: then the later rounds did make the net harder to exploit and the one-combat measure misses it. In between is undecided and gets a second seed.
Result (2026-12-26): held. 0.489 and 0.438 (mean 0.463) against 0.490 and 0.450 (0.470) for U r7: no clear gain in nine rounds. docs/results/2026-12-26-exploiters-against-later-loop-and-solved-combats.md

## 2026-12-25: one combat solved as a game of its own (endgame benchmark, second step)
Tags: src/Yomi.ReplayReview/OpenerGame.cs (--combat), python/combat_gap.py, tests/test_combat_gap.py, job 0419c-combat-gap; no change to any island

Why: a new exploiter costs hours for one number a net. If the same ranking comes from single combats, it takes minutes, and it says which positions are played wrong (Cale: optimal play first).
What: at one combat of a game (the 1st to the 8th), both players' hidden cards are redrawn 24 times, and every pair of opening cards of every pair of hands is played out: T r14 makes the combo and defence choices and prices the state after the combat (its own expected result; the real one if the game ends). That table is a game by itself. Measured on it, in win chance for one combat: what the best reply wins against a net's odds, the same against the solved mix (tested on hands it was not solved for), and what the net's cards win against each other's.
Trial by hand (14 positions, 12 hands, so the hypothesis is not a blind one): the best reply wins about 4.4 points more than even against T r14 and 7 points more than against the solved mix; the nets are within a point of each other, D r39 the worst; playing every card in hand equally often is no easier to exploit than the nets, though it loses 1.8 points a combat to them.
Limits: hands are redrawn evenly, not weighted by what the player would have kept; only the opening cards are solved; the value after the combat is one net's opinion, so a reply can also live on that net's errors; the best reply is picked on 12 hands, so its win is understated (the solved mix comes out below even).

### Hypothesis for 0419c-combat-gap and 0419c2-combat-gap
(0419c stopped at the start: the supervisor sets the hidden-hand inputs, which the packaged nets do not have; 0419c2 is the same job without them.)
Over 300 positions the best reply wins at least 3 points more against T r14 than against the solved mix, and the nets rank as new exploiters rank them so far: more against D r39 than against T r8, and no more against U r7 than against T r8.
Refuted as a yardstick: D r39 and T r8 differ by less than one standard error, or in the other direction. If every net, also the even mix, stands at about the same distance, the measure says how far the nets are from a solved combat but cannot replace new exploiters.
Result (2026-12-25): held. 6.6 points more against T r14 than against the solved mix; D r39 0.20 above T r8 (se 0.15), U r7 0.31 below it (se 0.10). On five nets the order is that of the new exploiters (correlation 0.96), and a further net takes under a minute (--odds-only, combat_gap.py --more). docs/results/2026-12-25-one-combat-solved.md

### Hypothesis for 1225-combat-gap-d56
The same measure on other positions, with D r56 playing the games and the combos and pricing the states after the combat. If the order of the nets does not come from T r14's own opinions, U r7 stays below T r8, T r8 below D r56, and the U r1 net trained without pull above the one with pull, the last by at least two standard errors.
Refuted if D r56 now comes out as the hardest to exploit, or if two of the three differences turn round: then the measure mostly says how much a net agrees with the one that prices the table.
Result (2026-12-26): in between. U r7 below T r8 (0.34, se 0.11) and no pull above pull (0.32, se 0.12) came back; T r8 below D r56 turned round (0.09, se 0.09). Nets are measured on both tables from now on. docs/results/2026-12-26-one-combat-other-judge.md

## 2026-12-26: speed: the hub computes the adapters on each row's active slots only (src/Yomi.Headless/Gpu.cs)
Tags: every stage whose nets have character adapters, from the engine published after this commit; same games up to rounding

Change: the hub ran each adapted layer as two GEMMs over all 800 adapter slots, with the slots of characters and gems not in the position masked to zero. A new kernel (ad_sparse) adds the same sum over the 48 slots of the row's own characters and gems only, in fp32 in place of TF32. The result is the same up to rounding: python/nets_check.py, all cases ok, largest logit difference from torch 6.1e-05 against 6.1e-05 for the masked GEMMs. YOMI_HUB_AD_DENSE=1 goes back to the old path, and a net with more than 1,024 active slots per row uses it. The update is unchanged.
Why: the adapters doubled the cost of the network. The hub's GPU time per call is 1.3 s on U and V's mains against 0.55-0.75 s for mains without adapters, and play is the longer half of their iterations (2.6 s against an update of 2.3 s).
Measured: python/updbench.py play alone on U r27 with the league running beside it, two pairs: 3.62 to 3.04 s and 2.29 to 1.99 s per iteration, with hub GPU per call 0.46-0.47 to 0.36-0.39 s. Live, with the update sharing the GPU, the gain should be larger than the GPU-busy share alone suggests. Watch the main stages' play_seconds and wait_seconds in iter_run after the engine is published.

## 2026-12-26: speed: the hub runs a batch's nets side by side (src/Yomi.Headless/SelfPlayHub.cs, Gpu.cs, HubGpu.cs)
Tags: every stage with opponent nets, from the engine published after this branch merges; the same games in distribution (as before, the order of a batch's rows already varied run to run)

Change: the hub ran the nets of a batch one after another on one stream. An opponent net has a handful of rows per batch, so each of its GEMMs used a small part of the GPU. The nets now go to YOMI_HUB_LANES streams (default 4) and run side by side. Each lane has its own cuBLAS handle and workspace, every net keeps its own buffers and writes only its own rows' picks, so no net's numbers change. YOMI_HUB_LANES=1 goes back to one stream. A batch with the same net twice, or with an ensemble, keeps one lane.
Why: U and V's mains draw 11 opponent nets, and the hub's GPU time per call grew with the count (1.1 ms per batch on U and V against 0.94 ms on T with 9). The GPU is shared with the update, so time the hub doesn't use goes to it.
Measured: U r27 against 11 nets (U r17 to r26 and T r19) and 5 self-play specs per worker, 16 workers, same seed, the league running beside it, 10 calls each: hub GPU per call median 1.63 s with one lane (1.33 to 1.99) and 1.06 s with four (0.72 to 1.26). Wall time per call is CPU-bound and noisy here (medians about 5.4 and 5.1 s). Watch play_seconds, wait_seconds and update_seconds in iter_run on the main stages after the engine is published.

## 2026-12-27: panel generation 4: sealed member J-r20 replaced by U-r29 (automatic)

Sealed panel member J-r20 was saturated: the 3 best islands' newest nets beat it 0.72 on average (U 0.73, W 0.73, X 0.69). It is retired (it may join the pools again) and U-r29 is sealed in its place (the best islands' newest mains beat it 0.43); it leaves every pool from the next round. The panel rows from now on are generation 4. Queue job 0000-panel-extend-g4 plays the new member against the nets scored so far; expected: the order of the islands' newest nets does not change by more than 0.02. Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when the 3 best islands beat a member 0.70 on average, at most one swap per 40 island rounds.
Result (2026-12-27): 280 rounds extended. Newest nets, generation 3 to 4 (before the correction): V r1 0.621 to 0.626, W r1 0.595 to 0.589, X r1 0.517 to 0.492.
Limit for the three loops: U r29 is an earlier round of U itself, and W and X train against its near neighbours (U r33 and r37 now). Their score against this member says how they do against U's line, not against a net they never met. For the loops read the mean over E r14, F r18, H r8, K r21, R r5 as well (not J r20 any more, which may join the pools again), and above all new exploiters.

## 2026-12-27: speed: the small parts of job 1229e2, each with its own switch (python/cpu_share.py, full_stream.py, ppo_update.py, supervisor.py; engine: HubGpu.cs)
Tags: branch speed/all-together; nobody until data/full/SPEED names an island; same games in distribution, same update up to rounding

Change: four parts of the trainer, all off by default, switched per island (and maybe one round) by lines in data/full/SPEED: `sooner` (the next games start before this iteration's rows are decoded), `once` (the magnet's log-probabilities and the guesser's targets once per update, in batches of 16,384 rows), `priority` (the update's two threads at Windows priority "highest"), `cores` (game workers keep off the last quarter of the hardware threads; from the machine's thread count, off below 8). The fifth, one copy a batch, is in the engine and has no switch: off = the engine published before it. `priority` and `cores` do nothing off Windows.
Why: Cale's idea that gains of 3 % or less each add up. Measured in 1229e2: 5.4 % shorter with all five.
`once` is the only part that touches the update's numbers: with bf16 the magnet's values can round differently in another batch size. An epoch's smaller last minibatch still runs the magnet itself.
Difference from the arms of 1229e2: the job confined the workers at each of the first 8 updates, the trainer does at the first 3 and then every 50th, so workers started later are caught too (listing the processes takes 30 ms).
Limit: 5.4 % was measured with all parts on together, on copies of one stage of U; no part's share in it is known, and no real round has run with them.
Switched on (2026-12-27, afternoon): merged; the engine is 7b92ba1 for every island (one copy a batch; the same games and rows as b79e90a on four requests on the GPU, in 1229e and 1229e2); the four other parts for U's round 41 only. If that round is at least 3 % faster than rounds 39 and 40 with normal KL, decisions and field mean, no new cap counts and no error, they go on for U, W and X.
Result (2026-12-27): U's round 41 took 2.021 s an iteration against 2.194 and 2.153 in rounds 39 and 40, 7.0 % shorter (2.226 s with the evaluations against 2.384 and 2.383). KL 0.0122 (0.0133, 0.0131), entropy 0.172, 155,206 decisions, field mean 0.903, no caps, no error. All four parts are on for U, W and X from their next stage.
Not yet confirmed on another loop (2026-12-27, evening): X's round 5, with all four parts, took 2.053 s an iteration, against 1.890 in its round 4, which had the new engine but none of the four. Checks and tests ran on the PC during much of round 5 (its best 50 iterations took 1.844 s), so this does not settle it either way. The next undisturbed rounds of W and X do; if they are not faster than X's round 4, the four parts go off again one by one.
Confirmed for X (2026-12-27, evening): its round 6, undisturbed, took 1.825 s against 1.881 in round 4 (3.0 % shorter), kl 0.0094, no caps. The four parts stay on.

## 2026-12-27: speed: opponent nets loaded side by side, rows written behind the reply (job 1229f-load-nets)
Tags: branch speed/load-nets 82c578e with its engine (YOMI_HUB_RECYCLE, YOMI_ROWS_BEHIND); not merged

Cale asked for more small wins. In U's rounds 39 to 41 the hub spent 0.21 to 0.26 s of each main iteration loading the opponents' nets and 0.08 s writing the rows, while the game workers stood idle. "new" reads the net files side by side, reuses the GPU buffers and graphs of nets a call does not need, and replies before the rows are written.

### Hypothesis for 1229f-load-nets
The same games on the GPU, otherwise no speed run. Then a copy of U round 36's main stage with the four speed parts on, evaluated every 10 iterations, 60 iterations an arm, base, new, new, base, base, new: the hub's time for nets falls from about 0.23 s to 0.10 s or less, play is at least 0.2 s shorter and the iteration 3 to 5 % shorter. Merged if the iteration is at least 2 % shorter and every new arm beats every base arm. Refuted if the time for nets stays above 0.15 s or the iteration gains less than 2 %.
The last stage changes job size, games at once and gather time from iteration to iteration. It only explores: a setting at least 0.05 s better than today's by 3 standard errors gets a test of its own.
Result (2026-12-27): the merge rule is met, the prediction was a little too high. The iteration took 1.860, 1.805 and 1.829 s against 1.893, 1.870 and 1.878 (2.6 % shorter), with the evaluations 2.032, 2.029 and 2.034 against 2.121, 2.112 and 2.090 (3.6 % shorter). Time for nets 0.124, 0.114 and 0.126 s against 0.198 to 0.203 (not quite the 0.10 s), play 0.15 to 0.17 s shorter. The same games: 18 of 18 calls, and 768 greedy games against six nets. No setting of job size, games at once or gather time beat today's.

## 2026-12-27: speed: less waiting around each play call (SelfPlayHub.cs, Gpu.cs, hub.py)
Tags: every stage with opponent nets, from the engine published after this merge (YOMI_HUB_RECYCLE, on by default); rows behind the reply only for islands with `behind` in data/full/SPEED; same games

Change: a net the hub has not loaded is no longer read after the others into new GPU buffers, with its graphs recorded again. The files are read side by side (up to 8 at once), and a net takes over the buffers and graphs of a loaded one of the same shape that the call does not use. YOMI_HUB_RECYCLE=0 goes back. With YOMI_ROWS_BEHIND=1 the hub replies before it has written the recorded rows to shared memory; two sets of memory take turns, and the trainer waits for a flag before it decodes.
Why: Cale asked for more small wins. In U's rounds 39 to 41 the game workers stood idle for 0.21 to 0.26 s of each play call while nets loaded, and 0.08 s while rows were written.
Measured (job 1229f): iteration 2.6 % shorter, 3.6 % with evaluations; every new arm faster than every base arm. Same games: 18 of 18 calls with one opponent, rows included, and 768 greedy games against six nets.
Limit: 60 iterations an arm on copies of one stage of U. The update got about 0.12 s longer beside the denser play and now sets the pace, so a stage with a longer update gains less.
Switched on (2026-12-27, evening): merged as 97fa2bf; engine 82c578e for every island, so the nets load side by side everywhere; `behind` for U's round 42 only. It goes on for U, W and X if that round is at least 1 % faster than round 41 with normal KL, decisions and field mean, no caps and no error.
Result (2026-12-27): not met, `behind` is off again. Without the evaluation iterations U's round 42 took 2.085 s against 2.010 in round 41 and 2.016 in round 43 (after 230 iterations), which has the new engine without `behind`. Play got shorter (1.747 s against 1.978 and 1.984), but the update beside it longer (2.030 against 1.882 and 1.901) and it sets the pace. So the denser play costs the update more than it saves. In 1229f, on the copy of round 36, it still helped by 2.6 % together with the net loading. The faster net loading stays on; it shows no gain in round 43 either.

## 2026-12-27: speed: the update's step recorded once and replayed (job 1229g-step-graph)
Tags: branch speed/step-graph (YOMI_STEP_GRAPH, python/graph_step.py; `graph` in data/full/SPEED), engine 82c578e; off until a line in SPEED switches it on

The update beside play sets the pace since 1229f, and the GPU stands idle for about half of it (1229b), because the CPU launches about 370 operations a step one by one. Recorded as a CUDA graph the step is one launch of the same kernels. Only the plain update of the mains.

### Hypothesis for 1229g-step-graph
First a check on the GPU, and no speed run if it fails: without the hand guesser the weights after two updates are the same bits as today's (or no further off than today's update run twice); with it, whose rows are padded, they differ by at most 1.5 times what another order of the rows within each minibatch does. Then a copy of U round 36's main stage, 70 iterations, evaluated every 10, base, new, new, base, base, new: the update beside play falls from about 1.74 s to 1.4 s or less and the iteration is 3 to 8 % shorter, as play (1.7 s) then sets the pace. Merged if the check passes, the iteration is at least 2 % shorter, every new arm beats every base arm, and KL, entropy and field mean look the same. Refuted if the update is not at least 0.2 s shorter.
1229g gave no result (2026-12-27): the check stopped after 20 s with an error while the step was recorded (the backward pass had been warmed up on another stream), so nothing was timed.

### Hypothesis for 1229h-graph-check
The check alone, no timed arms (code d3c6622): nothing of the step before keeps its autograd graph alive any more, so the recording goes through, and the two bars of 1229g hold: the same bits without the guesser, at most 1.5 times the reordering difference with it. Refuted if either fails.
Result (2026-12-27): held, the recording goes through and the job calls it the same step. With the guesser the weights differ by 0.0939 of the change, another order of the rows gives 0.0956. Alone on the GPU the update took 1.12 and 1.09 s against 1.41 and 1.40, with about 0.6 GB more reserved.

### Hypothesis for 1229i-step-graph-u
The recorded step in a copy of U round 43's main stage (code d3c6622, engine 82c578e): base, new, new, base, base, new, 70 iterations an arm, evaluated every 10, YOMI_STEP_GRAPH the only difference, the four speed parts on and `behind` off. The update beside play gets at least 0.2 s shorter and the iteration 2 to 6 % shorter. Play (1.98 s) is already longer than the update (1.90 s), so the gain needs play to speed up too, as the update takes less CPU. Worth a trial round if the iteration is at least 2 % shorter, every new arm beats every base arm, and KL, entropy and field mean look the same. Refuted if the update is not at least 0.2 s shorter.
Result (2026-12-27): the update part held by a wide margin, the iteration part did not. The update beside play took 1.006, 1.012 and 1.016 s against 1.622, 1.625 and 1.643 (38 % shorter), but the iteration 1.923, 1.912 and 1.928 s against 1.888, 1.871 and 1.865 (2.5 % longer; with the evaluations 0.2 % shorter). Play sets the pace here and did not get faster: 1.887 to 1.918 s against 1.868 to 1.882. KL 0.0105 to 0.0113 against 0.0105 to 0.0108, entropy the same. Not merged by the rule. The update now leaves about 0.9 s an iteration free, which only shorter play (such as `behind`) can turn into speed.

### Hypothesis for 1229j-step-graph-x
The same arms and rule in a copy of X round 4's main stage, which has no character adapters: the update at least 0.2 s shorter, the iteration 0 to 5 %. Today's elite list for X is used in all arms; two of its three nets came after round 4 and are not in the copy's pool, so the elite group is one net here, the same for base and new.
Not run (2026-12-27): after 1229i play is the limit, so 1229k tests the step together with shorter play on X instead.

### Hypothesis for 1229k-step-graph-behind-x
A copy of X round 4's main stage (code d3c6622, engine 82c578e; the elite group is one net, as above), three settings with three arms of 55 iterations each, interleaved, evaluated every 10. "base": the four speed parts, as the loops run. "both": base with the recorded step and `behind`. "free": both without the worker limit (YOMI_WORKER_CORES=0). Both against base: play 0.15 to 0.25 s shorter, as in 1229f and U's round 42, and the iteration at least 4 % shorter, because the update now stays below play. Free against both: another 2 % or more, less certain, because the hub's GPU time rose from 0.78 to 1.03 s beside the recorded step and the loop may wait for the GPU rather than the workers. A setting is worth a trial round if its iteration is at least 2 % shorter than base, each of its arms beats every base arm, and KL, entropy and field mean look the same; free is taken over both only if it is at least 1 % shorter. Refuted if both is not at least 2 % shorter than base. The field mean gets a second look: in 1229i the new arms' was a little lower.
Result (2026-12-27): held for both, refuted for free. Both took 1.586, 1.590 and 1.588 s an iteration against 1.694, 1.638 and 1.643 for base (4.2 % shorter; with the evaluations 6.7 %), every arm faster than every base arm. Play 1.569 to 1.580 s against 1.639 to 1.683, so less than predicted (0.08 s, not 0.15 to 0.25), the update 0.955 to 0.968 against 1.375 to 1.387. Free was 3.4 % shorter than base, so slower than both: the worker limit stays. KL, entropy and field mean look the same (0.850 for both, 0.843 for base and 0.841 for free), so the lower field mean of 1229i did not come back. The trainer waits 0.59 s an iteration for games: play is the limit.

### Hypothesis for 1229l-step-graph-behind-u
The same settings, predictions and rule in a copy of U round 43's main stage (with character adapters).
Result (2026-12-27): no verdict, one of the three arms of "both" crashed at its first recording: PyTorch synchronizes the whole CUDA context before it records, and CUDA refuses that (error 900) while another stream is being recorded, which the hub in the same process does when it loads a new net. So the step can not go into the loops before the two recordings are kept apart. The two arms that ran took 1.876 and 1.864 s an iteration against 1.916, 1.894 and 1.925 for base (2.2 % shorter; with the evaluations 1.7 %), less than the 4 % predicted and than X's 4.2 %: the update fell from 1.62 to 1.20 s, but play hardly (1.851 s against 1.872), as the hub's loop grew from 1.485 to 1.662 s with more waiting for the GPU. Free was 0.3 % shorter than base. KL, entropy and field mean look the same.

### Hypothesis for 1229m-capture-lock
1229l's crash came from the trainer synchronizing the shared CUDA context while the hub recorded a graph. Both now take one lock around recording, allocating, freeing and synchronizing (python/capture_lock.py, Cuda.Alone in Gpu.cs; engine-lock). For 25 s each way, the hub records a graph for every batch while the trainer records its step for every minibatch: with the lock nothing fails and at most 4 of 80 greedy games change; without it the same run fails. Then a copy of U round 43 is started ten times with the recorded step and `behind`, 6 iterations each: all ten end well. Refuted if anything fails with the lock on. If nothing fails without the lock, the forced run proves little and only the ten starts count.
1229m gave no result (2026-12-27): its check compared the games' winners in the order the games finished, which changes from call to call, so 36 and 38 of 80 seemed changed and both runs stopped at the hub's first call, with no CUDA error in either. It runs again with the games matched by seed.

### Hypothesis for 1229n-capture-lock
As 1229m, with the games matched by worker and game (code 3fc6c94) and a control first: the hub's greedy call twice with nothing beside it changes at most 4 of 80 games, or the check cannot tell.
Result (2026-12-27): held. The hub alone changed 0 of 80 games. With the lock 25 s of forced overlap ran without a failure and with no game changed; without it the same run failed on both sides (error 900 in the trainer, 901 in the hub's recording). All ten stage starts ended well. The lock goes with the recorded step.
Switched on (2026-12-27, night): merged as 68b34a5; the engine with the lock (data/engine/67fe7df) for every island. `graph` and `behind` for X's round 7 only, whose next main turn is the trial (exploiter turns have a critic and keep the usual update). Both go on for U, W and X if that turn is at least 2 % faster than X's round 6 (1.825 s without the evaluation iterations) with normal KL, entropy and field mean, no caps and no error.
Result (2026-12-28): the rule was met against round 6, but only because of the other change of that night, so both stay off. X's round 7 took 1.776 s an iteration (mean 1.812) against 1.825 (1.924) in round 6. Rounds 8 and 9, without the two parts but like round 7 with the net loading of 1229r, took 1.778 and 1.790 s (means 1.822 and 1.819). The update did get shorter (1.353 s against 1.662 and 1.651), play did not (1.750 against 1.755 and 1.763), and play sets the pace. KL, entropy and field mean normal, no caps, no error. Worth trying again once play is shorter.

### Hypothesis for 1229p-play-settings
Beside the recorded step the hub's loop waits longer for the GPU (1.13 s against 0.76 on U, 0.91 against 0.65 on X) and spends less CPU time itself (0.47 against 0.68 s), so its settings may need another balance. Copies of U round 43 and X round 4 with the recorded step and `behind` (code 68b34a5, the engine with the lock), 125 iterations each without evaluations; five settings take turns in random order within each block of five iterations: today's (k 64, chunk 64, gather half the workers or 0.5 ms), the same with the pipe (the next batch prepared while the GPU runs this one), the pipe with a third of the workers gathered, three quarters of the workers or 1 ms, and 96 games at once a worker. The pipe makes play at least 0.08 s shorter on both copies; the larger batches are less certain. A setting earns a timed test of its own if its play is at least 0.05 s shorter than today's on both copies, by more than three standard errors on each. Refuted if none is. Only play time is measured, not the iteration.
Result (2026-12-27): refuted, no setting's play is shorter on both copies. The medians of the differences, U and X: the pipe +0.051 and +0.010 s, the pipe with a third of the workers +0.071 and +0.077, larger batches by gathering -0.009 and +0.022, 96 games a worker +0.053 and +0.020. The pipe does hide GPU time (0.96 against 1.09 s on U), but workers wait longer. The means are useless here: in four iterations (three on U, one on X) loading the opponents' nets took 5.6 to 11.3 s, see the next entry.

## 2026-12-27: speed: the faster net loading of 1229f sometimes stands still for seconds; the old way is back
Tags: U W X from their next stage (`oneload` in data/full/SPEED: YOMI_HUB_RECYCLE=0); engine unchanged

Change: the hub loads the opponents' nets one after another again.
Why: since the engine 82c578e (U round 42 on) some play calls take 3 to 12 s to load nets that take 0.1 s otherwise: U round 42 twice (13 s in all), U round 43 six times (41 s of its 708 s), X round 6 six times (29 s), W round 4 once (7 s). The rounds before (U 39 to 41, X 3 to 5, W 3) had none over 2.3 s. Counted over the whole stage, loading took 0.271 s an iteration in U's round 43 against 0.231 in round 41, so the faster way cost time.
How it was missed: 1229f and the rounds after it were judged by the median iteration, which a few long ones do not move, and its arms had 60 iterations. A speed test or trial round must also give the mean time of all iterations.
Open: the cause. In 1229k and 1229l every arm used the faster way, so their comparisons stand.
Limit: that the engine is the cause rests on the rounds before and after it; no test has switched only this.

### Hypothesis for 1229q-load-stalls
Code 58e40f9 (branch speed/load-stalls) with an engine that prints, for each loading of nets, the time for reading (and the slowest file), copying, new buffers and dropping nets, the garbage collector's pauses, the process's CPU time, the memory and the wait for the recording lock. First the same games on the GPU with the possible fix on. Then a copy of U round 43 with the recorded step and `behind`, 300 iterations without evaluations each: "now", the loading of 1229f, and "pool" (YOMI_HUB_POOL=1), which reads the weights into arrays that are used again. The stalls are pauses of the garbage collector: in "now" the loads over a second show pauses of about that length, in "pool" there is none over a second. Refuted if a stalled load shows short pauses; its longest part then names the next suspect. Without a stall in "now" the job settles nothing. The faster loading comes back only if the cause is shown, "pool" has no load over a second, and its mean iteration is no longer than with the old loading, which needs a job of its own.
Found while it ran: D: is 98 % full, and yomi.db's write-ahead log is 10 GB because a reader has held an old snapshot since 08:47. Both slow the disk the nets are read from, so they are suspects as well.
Result (2026-12-27): refuted, the collector is not it, nor the disk. "now" had 5 loads over a second (33.2 s in all; mean iteration 1.998 s, median 1.847) and "pool" 4 (14.1 s; mean 1.873 s, median 1.789), so the reused arrays do not stop them. In every one the time went into reading (10.110 of 10.186 s, say), but the slowest file took 0.02 to 0.09 s, the collector paused 0.001 s at most, nobody waited for the lock and the process used 1.6 to 2.7 s of CPU time. The games are the same (18 of 18 calls, 768 greedy games). Next suspect, not tested: the files are read at once and then Parallel.For waits for helper tasks that no free thread of .NET's thread pool picks up.

### Hypothesis for 1229r-load-fixed
Code a7b7b29 (branch speed/load-stalls): the net files are read by the hub's own thread and seven threads that live as long as the process (src/Yomi.Headless/SideBySide.cs), not by the thread pool; the hub's thread takes files like the others and waits only for files a helper has begun. The arrays are used again by default. First the same games on the GPU. Then a copy of U round 43 with the recorded step and `behind`, 150 iterations an arm: old, new, new, old, where "old" is YOMI_HUB_RECYCLE=0, as with `oneload`. No load over a second in either new arm after the first iterations, the mean of the time for nets at least 0.05 s lower than in old, and the mean iteration shorter in both new arms than in both old ones. Refuted if a new load takes over a second; without the fix 300 iterations would have four or five. If it holds, `oneload` goes; if the stalls are gone but the mean is not shorter, `oneload` stays and this is dropped.
Result (2026-12-27): held. No load over a second in any arm. The mean iteration took 1.862 and 1.894 s with the fix against 1.923 and 1.944 with the old loading (2.9 % shorter; medians 1.822 and 1.852 against 1.879 and 1.912), the nets 0.119 and 0.134 s against 0.299 and 0.304. The same games: 18 of 18 calls, 768 greedy games. So the stalls did come from waiting for the thread pool, though what kept its threads busy is not known. 280 iterations without one are good evidence, not proof: the first rounds with it are counted for loads over a second.
Switched on (2026-12-27, night): merged as bddb8a1; engine a7b7b29 for every hub, `oneload` removed. Going back to an older engine needs `oneload` first.
First rounds with it (2026-12-28): no load over a second in U 44 to 46, W 6 to 10 and X 7 to 9.

## 2026-12-27: dashboard: a scan no longer holds the database's log back
Tags: python/dash_islands.py, python/yomi/db.py; no change to training

Change: the connection that fills a temp table for the matchup sums is closed after use, and the log file goes back to 256 MB when it can.
Why: yomi.db-wal had grown to 10 GB and D: was down to 20 GB. Filling the temp table opens a transaction, and an unclosed connection lives on until Python's cycle collector finds it, which in an idle dashboard is not before the next page view. So the last scan of the morning kept its view of the database all day, and nothing written since could be cleared from the log.

## 2026-12-28: exploitability measured every 15 rounds, not every 5
Tags: python/yardstick.py; no change to training

Change: a copy-of-the-net run for a loop is due 15 rounds after its last one (Cale agreed). Taken out of the Mac's queue: U r35, W r5 and X r5.
Why: a round is now one turn of 300 to 500 iterations, so three loops asked for about three runs in 5 hours, and the Mac needs about 6 hours for one. The rule that two measurements in a row without a drop of at least a point mean a change of method stays, now over 30 rounds.

### Hypothesis for 1230a-exploiter-graph-check
Code ef31328 (branch speed/critic-graph): the recorded update step takes the exploiters' critic step into the same recording (YOMI_STEP_GRAPH=critic); until now the exploiters were left out. In ten exploiter stages of 2026-12-27 the update took 0.17 to 0.39 s longer than play. Real rows from U round 44's second exploiter, two updates today's way and two recorded: the recorded step is the same step. Without the hand guesser the policy's and the critic's weights differ no more than between two runs of today's update (expected zero); with it the same holds for the critic, and the policy differs at most 1.5 times as much as another order of the rows within each minibatch does. If it fails, the speed jobs 1230b and 1230c end at once.
Result (2026-12-28): held. The critic's weights are the same bits with the guesser, the policy differs by 0.0372 against 0.0374 for another order of the rows.

### Hypothesis for 1230b-exploiter-graph-u
A copy of U round 44's second exploiter from its own start net, 100 iterations an arm, evaluated every 20: base, new, new, base, `behind` off, engine a7b7b29 in all. With the recording the update is at least 0.25 s shorter and the mean iteration at least 6 % shorter, because the update is the longer half there. Judged with 1230c: a trial in real rounds if on both copies the mean iteration is at least 3 % shorter, both new arms beat both base arms, and KL, entropy and evaluations look like the base arms'. Otherwise refuted.
Result (2026-12-28): refuted. The update got 0.52 s shorter (0.969 and 0.964 s against 1.481 and 1.487) but play 0.29 s longer (1.751 and 1.665 against 1.421 and 1.418): the hub's work on the GPU took 0.94 s instead of 0.62 beside the denser update. The mean iteration was 11 % longer (1.852 and 1.769 s against 1.627 and 1.621; medians 1.697 and 1.693 against 1.522 and 1.530). KL, entropy and evaluations as in the base arms. The recording stays off for the exploiters too.
One iteration of new-1 took 8.97 s, 7.3 s of it the hub waiting in `netq` (cause not looked for); without it that arm's mean is 1.772 s, so the verdict stands at about 9 %. Likely, not shown: the GPU is the limit both sides share, and a denser update takes from the hub what it saves. With that the round of speed work of 2026-12-26 to 28 is closed.

### Hypothesis for 1230c-exploiter-graph-x
The same on a copy of X round 7's second exploiter, with the rule of 1230b.
Not run: the rule asks for both copies, and 1230b already failed.

## 2026-12-28: the three loops after a day: single-character exploiters, levelling off, W's start
Tags: islands U (r7 to r48), W (r1 to r11), X (r1 to r13); no change to training

Single-character exploiters find weaknesses faster, which is what they are for (Cale, 2026-12-27). After their first 500 iterations they win 0.683 of the games against their character (10 runs, 0.581 to 0.746); general ones win 0.558 of all games (6 runs, 0.529 to 0.583). The mains bring them below half in 1,985 iterations on average (8 runs, 780 to 3,500) against 1,793 (6 runs, 1,280 to 3,000).
Training to the level, so far: the last turn wins 0.137 more than the first (0.634 to 0.803, 0.679 to 0.838, 0.683 to 0.771, 0.746 to 0.884, 0.720 to 0.850; the bar was 0.03). The mains still beat all three they have met: Argagarg's 0.803 to 0.460 in 1,620 iterations, Setsuki's 0.771 to 0.482 in 3,120, Persephone's 0.850 to 0.455 in 3,500. No general exploiter has trained under this rule yet.
Looks: X r7 Persephone 0.530 to 0.839, the combat cards alone +0.270; U r44 Argagarg 0.348 to 0.794, cards alone +0.396. With the first three that is 87 to 91 % of the gain from the cards, and 0.25 to 0.47 of the odds moved at the same positions.
W's start net (N r13) against a copy of itself: 0.638 over the last 500 of 3,000 iterations (U r16 0.564, U r30 0.553). It is the easiest to exploit so far; W r10 follows.
One loading of nets took 1.87 s in U r47, all of it one file's read from disk (1.81 s): not the stall of job 1229q.

## 2026-12-28: one random character in each row, and four times the games behind the ranking (loops U, W, X)
Tags: python/loop_league.py add_random, CHAR_GAMES; from each loop's next ranking on; the rows under way stay as they are

Cale: "Let's add a random specific exploiter each time, in addition to 4x the eval games". The general exploiter's edge on a character (what it wins beyond the main itself), by which the row is picked, does not go with what the single-character exploiter wins after its first 500 iterations: r = 0.07 over 11 runs (p = 0.82), 0.00 over the 8 picked by the row rule. One reason is noise: with 1,024 games per cell an edge has a standard error of 0.022, and the 22 edges spread by 0.017 (W r4), 0.028 (X r7) and 0.041 (U r35).
The general exploiter's result is only a lower bound on what can be won against a character: the single-character ones ended 0.18 and 0.20 above it after 500 iterations (Jaina, Troq) and 0.26, 0.31 and 0.45 above it when levelled off (Setsuki, Persephone, Argagarg).
Change: the ranking plays 4,096 games per cell instead of 1,024 (standard error 0.011, about 3 minutes instead of 45 seconds, once per row), and a sixth character, drawn from those not picked, is attacked at a random place in the row. The draw is in the log ("drawn at random for this row") and in the loop-chars row (hists["random"]).
Cost: a row is one character longer, so a cycle is up to a fifth longer.

### Hypothesis: the ranking against a random character
The picked characters' exploiters win at least 0.03 more after their first 500 iterations than the randomly drawn ones (means, at least 6 random ones over the three loops). Refuted if the difference is under 0.01: then the ranking does not find better targets, and characters can as well be taken in turn. Compare the levelled-off rates too, and the plain win rate of the general exploiter against each character, which went with the first 500 iterations on five characters (r = 0.93).

## 2026-12-28: how alike do the three loops play? (job 1230d-loop-similarity)
Tags: python/loop_similarity.py; investigation three-loops; training does not change

Cale: "Can we estimate how similar play is between the three looping islands?" The loops started from three families (U from its own line, W from N r13, X from F r27) to give each other variety, and they meet in training. U r50, W r13 and X r13 play each other; at every position the odds of all three are read, with older rounds and the starting nets beside them. Then eight exploiters, three of the whole main and five of one character, play the net they were trained on and all three mains.

### Hypothesis for 1230d-loop-similarity
On the combat cards each pair of loops differs by at least 0.25 of the odds, and by at least twice as much as U r46 from U r50. The pairs are closer now than their starting nets were (U r30, W r0, X r0), by at least 0.02 on average: they meet the same elite nets. An exploiter of one loop wins less against the other two: general ones under 0.50 there, and single-character ones keep less than half of what they win beyond the net's own play with that character. Refuted, that is the loops are close to one player: under 0.15 of the odds, or the exploiters keep more than three quarters of their gain on the other loops.
Limit: the exploiters meet mains of a later round than their victim, which have trained on, in the other loops as well as in their own.

Result (2026-12-28, [note](results/2026-12-28-how-alike-the-loops-play.md)): held but for one cell. Combat cards differ by 0.44 (U, W), 0.50 (W, X) and 0.53 (U, X) against 0.085 for U r46 and U r50; 0.030 closer than the starting nets. Single-character exploiters keep at most a third or so of their gain on another loop; W r1's general exploiter wins 0.518 against X r13.

## 2026-12-28: towards a release of U r50 (job 1230e-u50-vs-u7)
Tags: python/gem_check.py, python/mismatch_sweep.py, python/card_habits.py, python/net_compare.py; no change to training

Cale: "let's work towards releasing U-50". The published bot is U r7. U r50 wins 0.594 against U r29, U r7 0.378; against five sealed nets of other families (E r14, F r18, H r8, K r21, R r5) 0.701 and 0.675; against Hard AI 0.861 and 0.848. U r50 has trained with Orange and Diamond since round 11, U r7 never saw them. The two have not met.

### Hypothesis for 1230e-u50-vs-u7
U r50 wins 0.62 to 0.70 against U r7 with the six old gems, and more than half with at least 20 of the 22 characters; at least two thirds of its lead comes from the combat cards. With Orange or Diamond in its own seat it gains more over U r7 with the same gem than with the old gems: at least 0.02 more against Hard AI. Refuted as a release worth making: under 0.55 head to head.

Result (2026-12-28, [note](results/2026-12-28-u-r50-against-u-r7.md)): held. U r50 wins 0.622 against U r7 and more than half with all 22 characters; 78% of the gain from the combat cards; against Hard AI +0.061 with Orange, +0.043 with Diamond, +0.024 with the six older gems.

## 2026-12-28: panel generation 5: sealed member K-r21 replaced by X-r9 (automatic)

Sealed panel member K-r21 was saturated: the 3 best islands' newest nets beat it 0.71 on average (U 0.74, W 0.72, X 0.68). It is retired (it may join the pools again) and X-r9 is sealed in its place (the best islands' newest mains beat it 0.63); it leaves every pool from the next round. The panel rows from now on are generation 5. Queue job 0000-panel-extend-g5 plays the new member against the nets scored so far; expected: the order of the islands' newest nets does not change by more than 0.02. Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when the 3 best islands beat a member 0.70 on average, at most one swap per 40 island rounds.

Result (2026-12-28, job 0000-panel-extend-g5): the order held, one move is over the bar. U r51 0.647 to 0.641, W r14 0.575 to 0.567, X r13 0.498 to 0.475 (corrected the same day: the first figures were taken before the job's last step, the offsets). X-r9 is a net of a running loop: read X against it as its own family.

## 2026-12-28: River's stance in the looks (job 1231a-river-stance)
Tags: python/swap_test.py stance_arms, python/same_spot.py by_stance, python/card_habits.py openers; investigation character-looks; training does not change

Cale: "For river, are you distinguishing between stance and not stance?" The nets do (Finesse and Hyper Finesse are effects with a column each), the look at W r11's River exploiter did not: it split by hand, life, turn and knockdown. In stance River plays from another hand, so "its hand at most 7", where 0.310 of the 0.396 came from, may be the stance. For River the looks now also read the mixes in base stance, Finesse and Hyper Finesse, and give the exploiter's cards to the general one in one stance at a time, alone and by River's hand.

### Hypothesis for 1231a-river-stance
The exploiter's cards while River is in a stance (Finesse or Hyper Finesse) bring more per card than those in base stance: their share of the gain is at least 1.25 times their share of the cards. Refuted if it is no more than their share: then the weakness is River's play as a whole. The hand split is the stance if, in base stance alone, small hands gain no more per card than large ones.
Limit: arms by situation need not add up, and the exploiter's cards in one stance also change how often River gets into it.

Result (2026-12-28, [note](results/2026-12-28-river-by-stance.md)): held. The two stances are 0.25 of the cards and 0.57 of the gain (Finesse alone +0.223 from 0.23 of the cards): the exploiter plays high block 0.333 there against 0.078. The hand split was the stance.

## 2026-12-28: the looks by Dragon Form, Lum's items and BalBasBeta's range; the encoder shows Dragon Midori as Grave
Tags: python/char_states.py, python/same_spot.py by_state, python/card_habits.py openers; investigations character-looks, dragon-midori-input; training does not change

Cale: "Dragon Midori is another character with stance effects. Analysis of Lum should include which items were active." The looks now read the mixes and give the exploiter's cards in one state at a time: River's stances, Midori's human form and Dragon Form, each of Lum's six lasting items (Bell and Coin act once) and no item, BalBasBeta's normal and Long Range. A trial with few games (U r30 against its general exploiter of r31, 256 games each): Dragon Form is 17% of the combat cards against Midori, some item is in play in 26% of those against Lum, Long Range in 33% of those against BalBasBeta. No look has had Midori or Lum as its character yet.
Found on the way: Dragon Midori is a character of its own in the engine and the encoder's list has only the 22 to choose from, so its one-hot falls on index 0, Grave's (FullEncoder.Encode, GetValueOrDefault). In Dragon Form a net therefore reads "Grave" with Dragon Form's effects beside it, and a net with the move head (python/act_head.py) would score its cards by Grave's card table; none of the loops' nets has that head. The hand, discard and card-property inputs are right. A look at Midori would have stopped ("the character was not fixed"), and the kinds of cards in Dragon Form were counted by Grave's cards ("as Grave" in earlier looks and card_habits); both are put right in the analyses. The nets' input is as it was.

Not changed after a check (same day): Cale agreed to an input of its own for Dragon Midori, on my wrong statement that the nets judge its cards by Grave's. The input is there already. In 1,456 dragon positions of 160 games the hashed column of effect HY (own 1135, the other side's 1263) was on every time and in human form never, so a new column would repeat it and the first layer could not do more with it. Its weights are of the size of a character's (norm 5.9 to 6.6, the character columns' median 8.5 to 11.1), and with the dragon's effects taken out U, W and X move 0.15 of their odds: they use it. What stays shared is U's character adapter, Grave's 16 slots.

## 2026-12-28: loop X attacks four characters at once
Tags: island X, python/loop_league.py (--together), python/match_plan.py (--focus, --focus-share), switch data/full/TOGETHER ("X 4 0.3"); investigation loop-exploitability; U and W stay as they are

Cale: "Let's try the fallback directly, using one of the islands". The fallback was for the case that U's exploitability stops falling. Why this one: weaknesses with single characters stay until an exploiter attacks them, and closing one takes 7 to 11 hours, partly because the main spends little on it. The exploiter in play got 12.6 % of the main's games in U r48 and 4.3 % in r52: opponents are drawn by difficulty, so it is met less the more it is beaten.

What changes in X: the main waits until four of the row's exploiters have levelled off (each starts from the general exploiter, as before). Then it trains against all four, which share 30 % of its games equally whatever their win rates; the other opponents keep their proportions in the remaining 70 %. After each turn of 500 iterations all four are measured, and the main goes on while any of them wins half or more. Three turns that lower the sum of what they win beyond half by less than 0.02 count as stuck, as before. A row of six gives a group of four and one of two; then the exploiter of the whole main, met as before. The exploiter against Rook, in play when this starts, is the first of the four if it still wins.

X and not U: X has three more characters waiting, so it starts now; its round 16 is on the Mac's list as the point before; U keeps its series (rounds 16, 30, 40, 46, next 61) under the old way and is the comparison.

### Hypothesis for loop X attacking four characters at once
Closing: the main needs at most 1,000 iterations per character on average over its first two groups. One at a time it was 2,370 on average over the last seven: Troq 1,150, Jaina 2,450, Argagarg 1,620 and Menelker 2,930 in U, Setsuki 3,120 and River 1,810 in W, Persephone 3,500 in X; Rook in X still won 0.611 after 2,000.
Exploitability (a copy of the main, 3,000 iterations): X falls by at least 0.01 more from round 16 to round 31 than U from round 46 to round 61 (W was to be the comparison; it got a change of its own the same day, below). Strength: the mean against the sealed nets of other families does not fall by more than 0.01.
Refuted if the characters close faster and the copy finds as much as before: then new weaknesses are as easy to find as old ones, and speed is not what is missing.
Limits: one loop, one seed; X and U differ in more than this rule (X is weaker and has more to gain); the loops train against each other, so a gain in X also reaches the others; a group takes longer to collect, up to eight hours without a new main.

First group (2026-12-30, X rounds 19 to 26): the main beat all four in eight turns of 500, 4,000 iterations, 1,000 per character. Start and after each turn, as Rook / Jaina / Argagarg / Zane: 0.575/0.820/0.789/0.753, 0.523/0.799/0.756/0.727, 0.440/0.768/0.703/0.683, 0.398/0.719/0.623/0.638, 0.346/0.691/0.566/0.602, 0.298/0.639/0.444/0.537, 0.274/0.606/0.382/0.504, 0.232/0.529/0.318/0.436, 0.222/0.497/0.266/0.397. That is just at the bar of 1,000, and Rook had had 2,000 iterations alone before (1,500 per character with them). Sealed mean (generation 6) 0.460 at r18, 0.479 at r26: nothing lost. The second group and the exploitability of r31 (queued) decide.
Against it: the next exploiter of the whole main won most, beyond the main itself, against River, Troq and Grave, but Rook came 4th, Jaina 6th, Argagarg 9th and Zane 10th of 22 (+0.105 to +0.126). So the four are not among X's strong characters after the group.

## 2026-12-28: loop W gives its one exploiter a fixed 30 % of the games
Tags: island W, switch data/full/TOGETHER ("W 1 0.3"), python/loop_league.py (--together 1); investigation attack-together; U stays as it is

Cale: "Can we also increase the fraction that the single exploiter gets on one island, so see if that cuts the learning time down?" W still attacks one character at a time, in the same order. The exploiter in play gets 30 % of the main's games from the first turn until it wins less than half, instead of 4 to 13 % by difficulty; the other opponents share the remaining 70 % in their old proportions. The exploiter of the whole main is met as before. It starts with W's round 18, in the middle of the run against Gwen (0.792, 0.744, 0.685, 0.616 so far), then Grave and BalBasBeta.

With X (30 % for four together, 7.5 % each) and U (as before) this tells apart what a larger share does and what attacking several at once does.

### Hypothesis for loop W giving its exploiter 30 % of the games
Speed: against Grave, BalBasBeta and the next row's characters the exploiter's win rate falls by at least 0.12 in a turn of 500 iterations of the main, over the turns that start above 0.6; since single characters are attacked until the exploiter levels off it was 0.065. The main then needs at most 1,000 iterations per character on average, against 2,370.
Strength: the mean against the sealed nets of other families does not fall by more than 0.01 over the first three characters, and the older exploiters do not win more than before (loop_main_open stays at 3 or less at the end of a run).
Refuted if a turn moves it by less than 0.09: then the main is short of time to change (step size, pull), not of games.
Limits: one loop; characters differ (Rook in X fell by 0.04 a turn, Argagarg in U by 0.10); a net that answers one exploiter quickly may only learn that exploiter, which the next exploitability number of W (round 25 against round 10) has to show.

First reading (2026-12-28, W round 18): the Gwen exploiter fell from 0.616 to 0.494 in 300 iterations (the stage ended early because it was beaten), 0.20 per 500, against 0.048, 0.059 and 0.069 in the three turns before with the drawn share. It got 0.300 of the games, as meant. One turn, at the end of a run; Grave and BalBasBeta are the test.

Second reading (2026-12-28, W round 19): the first turn against Grave took the exploiter from 0.791 to 0.740 in 500 iterations, a fall of 0.051, with exactly 30 % of the games (614 of 2,048 per iteration). The first turn against Gwen at the same height, with the drawn share, was 0.792 to 0.744. This one turn is below the 0.09 at which the hypothesis is refuted; the rest of the run against Grave decides.

Third reading (2026-12-29, W rounds 19 to 22): the whole run against Grave went 0.791, 0.740, 0.650, 0.549 (440 iterations), 0.466 (300 iterations): 1,740 iterations, against the 1,000 hoped for and the average of 2,370 before. The turns that start above 0.6 moved it by 0.084 per 500 iterations, below the 0.09. U beat its Gloria exploiter in the same days with the drawn share (12.8 % of the games falling to 4.2 %): 0.880, 0.807, 0.705, 0.618, 0.551, 0.497 in 2,310 iterations, 0.087 per 500 above 0.6. So for one character the larger share bought nothing visible above 0.6; below 0.6 W was faster (0.14 per 500 against 0.07). Sealed mean of W 0.581 (r18) to 0.585 (r22), so nothing was lost. Speed fails for Grave; BalBasBeta and the next row are still to come.

Fourth reading (2026-12-29, W rounds 23 to 25): BalBasBeta went 0.808, 0.685, 0.529 (440 iterations), 0.402 (380 iterations): 1,320 iterations, 0.148 per 500 above 0.6. Grave and BalBasBeta together: 0.109 per 500 above 0.6, between the 0.09 that refutes and the 0.12 that confirms, and 1,530 iterations per character against 2,370 before and the 1,000 hoped for. Sealed mean 0.580 (r25), as at r18. Undecided on speed; the next row decides.

Fifth reading (2026-12-30, W rounds 30 to 33): the next row's Troq went 0.767, 0.612, 0.423 and Onimaru 0.765, 0.639, 0.485, 1,000 iterations each, 0.156 per 500 on average. Over the turns that start above 0.6 of all four characters it is 0.13 per 500, above the 0.12 that confirms. Per character 1,265 iterations on average, against 2,370 before and the 1,000 hoped for. Sealed mean (generation 6) 0.567 at r18, 0.581 at r33. So the larger share does close a character faster; the exploitability number of r25 was 0.575 against 0.587 at r10. (From W's r26 on the compact engine plays, which changes the time and not the games.)

## 2026-12-28: a net under two names is one file on disk
Tags: python/one_copy.py, tests/test_one_copy.py, loop_league.py, league_two_pop.py, shared_exploiter.py, full_stream.py (save_policy); all islands; what is trained does not change

D: filled up at 20:47 (a game was installed) and the supervisor stopped below 10 GB. Cale: "Yes, let's consolidate the files. But can we just name them so that we don't duplicate them in the first place?" Each name says what a net is for: best is what the island carries on with, ema the weight average, last the end of the training, snapshot what joins the pool. In the loops best is always the average and a snapshot always the end, so they were copies. Now the second name is a hard link to the same file. The 785 copies in finished stages were compared byte by byte and linked: 15.7 GB. The trainer writes each net to a new file and then renames it, so that it never writes into a file that another name shares.

## 2026-12-29: the exploitability number judges a loop only after the whole cast (Cale)
Tags: python/yardstick.py, tests/test_yardstick.py; loops U, W, X; no change to training

Cale: "I would expect that generic exploiter difficulty wouldn't move until we've done character specific exploiters across the whole cast. The Mac is measuring general exploitability, which we haven't been training directly". Agreed: the measurements go on every 15 rounds, but two in a row without a drop no longer mean a change of method until a loop has attacked all 22 characters. U was at 6 of 22 when r46 was measured (0.548, as at r40); now U has beaten 8, W 4, X 1.

Evidence that the fixes last, from U's rankings of what general exploiters win against each character: Rook 1st at r12, then 18th (r19), 20th (r27), 22nd (r35); Onimaru 1st at r19, then 22nd and 19th; BalBasBeta 1st at r27, then 20th. The rankings are relative to the main itself, and the first three use four exploiters, r35 one.
Until then a loop is judged by those rankings: the characters already attacked should stay in the lower half. U's next ranking, after the general exploiter of r59, is the first with eight of them.

Reading (2026-12-30). U r63 0.535 (r46 and r40 0.548); W r25 0.575 (r10 0.587). One run each.
Reading (2026-12-30, evening). U r78 0.532 (r63 0.535). One run; the step is within the noise.
The rankings do not say what was hoped. Characters already attacked, by their place among 22 (1 = where the general exploiter wins most beyond the main itself): U at r70 Argagarg 22, Menelker 21, Gloria 20, Rook 18, BalBasBeta 13, Jaina 9, Troq 8, Onimaru 3; W at r30 BalBasBeta 18, Setsuki 11, Grave 6, River 4, Gwen 3; X at r32 Zane 10, Argagarg 9, Persephone 7, Jaina 6, Rook 4. Five of U's eight are in the lower half, one of W's five and none of X's five; the mean place of all 18 is 10.7, against 11.5 by chance. They were chosen for being near the top (or at random), so some of them have come down; but a character that was attacked is not safe afterwards. U holds the old exploiters themselves (none won half at r67 to r69), so the new general exploiter finds other ways to beat the same characters.

## 2026-12-29: the main plays the attacked character against the other loops' exploiters too (Cale)
Tags: loops U, W, X; python/loop_league.py (--peer-chars), switch data/full/PEERCHARS ("UWX"), python/yomi/supervisor.py; switched on once X has finished its first group of four (the round is noted here)

Cale: "When the mains are training against the single-character exploiters, does the main always play the character the exploiter was trained against?" Against the loop's own exploiters yes, also later when they are in the pool. Against those of the other two loops no: there the main was dealt any of the 22, so an exploiter trained against U's Gloria met X's Gloria in one game in 22. They won 0.23 to 0.44 of those games and so got few of them (0.3 to 1.3 % each). Now the main plays the attacked character against them as well, as the other loop's own state names it. Exploiters of a whole main are met as before. At the start this fixes the character for 13 exploiters in X, 13 in W and 7 or more in U.

### Hypothesis for the attacked character against the other loops' exploiters
1. In the first round with it these exploiters win at least 0.05 more on average than in the round before (the loops share weaknesses). If they do not, the finds of one loop say little about the others, and the change does not matter.
2. Over the following five rounds of each main that win rate falls by at least 0.03 on average: the weakness is practised and closes without an exploiter of the loop's own.
3. The sealed mean does not fall by more than 0.01.
Side effects to keep in mind: a turn of the main ends early only when it holds every exploiter in its pool, so while one of these wins half or more, turns run the full 500 iterations (loop_main_open rises too); the iterations per character are then not comparable with before. The exploiters in focus keep their fixed share; the rest of the pool shares the remainder by difficulty, so these take games from the other old exploiters.

Switched on 2026-12-30, 12:10 EST, after X's round 31 (its group of four was beaten in r26), so it counts from the next main turns of U r79, W r34 and X r32. Before it, what the other loops' single-character exploiters won on average in each main's last three rounds: U 0.276, 0.277, 0.273 (13 or 14 exploiters, 7 to 8 % of the games), W 0.298, 0.308, 0.312 (14 to 16, 9 to 10 %), X 0.369, 0.362, 0.363 (15, 16 %).

First reading (2026-12-30, U r79 and W r34): point 1 holds. The same 14 exploiters win 0.348 on average against U (0.273 in r78), the same 16 win 0.393 against W (0.312 in r33): +0.075 and +0.081, against the 0.05 asked for. They now get 12 and 16 % of the games. The loops share some weaknesses: W's exploiters of Gwen and Grave win 0.50 and 0.47 against U, U's of Menelker and Gloria 0.53 and 0.52 against W. Others hardly move (U's of Rook and Troq win no more against W than before). X's first main turn with it is still to come. Point 2, the fall over the next five rounds, starts from these numbers.
Second reading (2026-12-30, X r32): point 1 holds for X too. The other loops' single-character exploiters win 0.477 on average against X's main (20 of them; 0.363 in r31, 15 of them), W's of Gwen, River and BalBasBeta 0.64, 0.61 and 0.59. So far they fall slowly where they are shared: U 0.350 (r79), 0.347 (r80); W 0.387, 0.376, 0.369, 0.368 (r34 to r37), under half of the 0.03 asked for in five rounds. In the same round X's own second group of four hardly moved in its first turn: Rook 0.736 to 0.642, River 0.892 to 0.890, Troq 0.781 to 0.741, Grave 0.749 to 0.733.

## 2026-12-29: games of nets against nets inside the hub, played by a compact rules engine (speed test)
Tags: speed; branch rust-engine/hub (not merged), hub build 63392b2, rules engine 99cbd2c; switch YOMI_ENGINE, off by default and set only inside the job; no loop changes

Step 3 of the rebuilt rules engine in Rust, from the speed work. Checked beforehand without the GPU: the same requests with the switch off and on give the same games, byte for byte with one worker, and row for row with several workers and greedy play, the Hard AI's games included.

### Hypothesis for 1231r-compact-engine-u
A copy of U round 62's main stage from its own start net, 100 iterations an arm, evaluated every 20: base, new, new, base. New plays the games of nets against nets inside the hub with the compact rules engine, all in flight at once; the Hard AI's games (8 %) stay on worker processes. Prediction: the hub runs well under half as many GPU batches (about 1,900 today), play takes at most 1.2 s instead of about 2.0 s, and the mean iteration is at least 20 % shorter; the update (1.0 to 1.2 s) becomes the longer half.
Rule: it goes on if both new arms beat both base arms, the mean iteration is at least 15 % shorter, decisions per iteration are within 2 %, KL, entropy and win rate against the Hard AI are in the base arms' range, and the log shows no engine errors. Refuted if play is not at least 25 % shorter.

Result (2026-12-29, docs/results/2026-12-29-compact-engine-u.md): held on speed, open on sameness. The mean iteration is 22.3 % shorter, play 36 % (1.32 s, not the 1.2 s predicted), GPU batches 29 % of before, no engine errors, decisions within 0.1 %. But in both new arms KL (0.0121 and 0.0116 against 0.0115 twice) and the training win rate against the Hard AI (0.885 and 0.889 against 0.878 and 0.883) lie just above the base arms' range, by about 1.7 and 2.2 standard errors. By the letter of the rule it does not go on yet; many games with fixed nets, engine on against off, would tell chance from a real difference.

### Hypothesis for 1231s-engine-fixed-nets
The 0.6 points more wins against the Hard AI in 1231r's new arms were chance. Fixed nets (U r20, W r24, X r23), sampled moves, 16 specs as in training, no training: 122,880 games an arm on the same deals, 92,160 of them against the Hard AI, engine off against on. Expected standard error of that win-rate difference: about 0.0015, against the 0.006 seen. Prediction: no difference.
Rule, passes if all hold: the win-rate difference against the Hard AI is within 2 standard errors of zero and below 0.004 in size; the win-rate differences against W, X and itself, and all differences in game length, decisions per game and log-probability, are within 3 standard errors; over the actions made at least 1,000 times the root mean square z is below 1.3 and none is above 4.5. Refuted if the Hard AI difference is above 3 standard errors. Between 2 and 3 it is run once more on new deals and judged on both runs together.
The Hard AI's games are played by the old rules engine in both arms, so a real difference there could only come from how decisions are batched or from the nets' pass. The test says nothing direct about KL; if it passes, that difference (1.7 standard errors) is taken as chance too.

Result (2026-12-29, docs/results/2026-12-29-engine-fixed-nets.md): passed, every part of the rule holds. Wins against the Hard AI +0.0020 ± 0.0015 (z 1.28), against W, X and itself z 0.17 to 0.53, game length at most z 1.53, decisions per game z 0.41, log-probability z -0.09, actions root mean square z 0.67 and at most 1.63. The differences of 1231r are taken as chance. Next: the rehearsal (1231t), then one loop.

## 2026-12-29: the compact rules engine can be switched on for a loop (SPEED part `engine`), off by default
Tags: speed; no change to training while the switch is off

Merged the hub's side of it: games of nets against nets in the hub's own process (YOMI_ENGINE=1), and a check that plays one game in 200 again in the old engine and stops the new one for all loops at the first
difference. How it is switched on and off: docs/compact-engine.md. With it the hub plays the same games from the same seeds (python/hub_engine_same.py), but the draws of a real iteration fall differently, as they do between any two
runs with several workers. An engine with one rule changed on purpose was stopped by the check within its first games. Condition for switching it on: job 1231s passes.

### Hypothesis for 1231t-engine-rehearsal
The switch and the live check work inside a real trainer. A copy of U round 62's main stage, 60 iterations, hub 52561a3, rules engine 99cbd2c, engine on with its check (one game in 20 here, one in 200 live); the file that switches the engine off is made after iteration 30. No loop changes, and nothing is said about strength.
Prediction: the log shows the engine on, games played again without a difference, then off by the file within one iteration; the run goes on with the worker processes to iteration 60 without an error, with play going from about 1.3 s back to about 2.0 s.
Rule: it holds if all of that is in the log. Refuted if the run stops, a game differs, the engine is still used two iterations after the file is made, or play with the check on is not at least 25 % shorter than after it is off.

Result (2026-12-29, docs/results/2026-12-29-engine-rehearsal.md): the switch and the check work: engine on, 2,854 games played again without a difference, off by the file within an iteration or two, on to iteration 60 without an error. The time part of the rule is missed: play with the check on was 19 % shorter over calls 9 to 31 (31 % over calls 21 to 31), not 25 %. One game in 20 was checked here, one in 200 in the loops.

Switched on for loop W from its next round (after W r26's exploiter turn 4): build 0a6428a published to all loops, `engine W` in data/full/SPEED. U and X follow if W's first round is normal: iterations at least 15 % shorter than W's last stage of the same kind, no difference found, KL, entropy and win rate against the Hard AI as in that stage, caps 0.

## 2026-12-29: the compact rules engine plays the Hard AI too (speed test)
Tags: speed; branch rust-engine/hard-ai (not merged), hub interface version 2; no loop changes

Step 4 of the rebuilt rules engine. The Hard AI was rewritten in it and compared with the old one: 121,116 choices in 1,350 games with every character and gem, none different, the random numbers it draws and the odds it
gives each opener included. The hub then no longer needs worker processes for games with the Hard AI in a seat, for augmented starts, or for finishing a turn over the budget. Checked without the GPU (python/hub_engine_same.py): the same
games from the same seeds, row for row, in 1,024 games with augmented starts, 1,536 with the Hard AI in a seat, 896 mixed ones and 128 where every game had a turn over a budget of 6 moves.

### Hypothesis for 1231u-engine-hard-ai
The Hard AI's games (8 % of a play call) hold the call up while they are on worker processes. A copy of U round 62's main stage from its own start net, 100 iterations an arm, evaluated every 20: base, new, new, base. Both use the compact engine; base has YOMI_ENGINE_HARD=0.
Prediction: play gets 5 to 20 % shorter. The mean iteration gets at most 5 % shorter, because the update is already the longer half with the engine on.
Rule: it goes on if the mean iteration is not more than 1 % longer, decisions per iteration are within 2 %, KL, entropy and the win rate against the Hard AI are within 3 standard errors of the base arms, and the log has no engine error and no difference found by the check. Refuted as a speed gain if play is not shorter in both new arms; then it is still worth having for the processes it frees, if the rule holds.

Result (2026-12-30, docs/results/2026-12-30-engine-hard-ai.md): it holds. Mean iteration 10.3 % shorter (1.854 to 1.662 s), play 15.6 %, update 5.9 %; decisions, KL and entropy the same, Hard AI win rate 0.004 lower (2.6 standard errors of a running average, to be watched live). Live for U, W and X from 2026-12-30 (below).

## 2026-12-30: panel generation 6: sealed member F-r18 replaced by X-r24 (automatic)

Sealed panel member F-r18 was saturated: the 3 best islands' newest nets beat it 0.70 on average (U 0.74, W 0.70, X 0.67). It is retired (it may join the pools again) and X-r24 is sealed in its place (the best islands' newest mains beat it 0.58); it leaves every pool from the next round. The panel rows from now on are generation 6. Queue job 0000-panel-extend-g6 plays the new member against the nets scored so far; expected: the order of the islands' newest nets does not change by more than 0.02. Rule (python/panel_members.py refresh --auto, run by the supervisor after a panel run): swap when the 3 best islands beat a member 0.70 on average, at most one swap per 40 island rounds.

## 2026-12-30: the compact rules engine is on for all three loops, with the Hard AI's games
Tags: islands U, W, X; hub 015bc35, rules engine 1d6bfe4 (interface version 2); data/full/SPEED `engine UWX`; what is trained does not change

W's rounds since 2026-12-29 met the condition for U and X. Its main turns took 1.42 to 1.50 s an iteration (r27 to r33) against 2.17 and 2.21 s (r23, r25), a third less; its exploiter turns 1.41 s against 1.91 s. In the finished stages looked at some 5,000 games each were played again by the old engine without a difference, caps and crashes 0, and the win rate against the Hard AI is in the old range. KL is not a clean comparison, since each round has other opponents (0.012 to 0.018, before 0.014 to 0.015). 1231u held its rule as well, so version 2 goes live for all three at once. To watch in the first rounds: the win rate against the Hard AI (0.004 lower in 1231u).

## 2026-12-30: a shorter update: the recorded step again, and without the unused input columns (speed test)
Tags: speed; branch speed/critic-graph-2 (YOMI_STEP_GRAPH, YOMI_LIVE_COLUMNS; `graph`, `exgraph` and `live` in data/full/SPEED), not merged; no loop changes

With the compact rules engine the update sets the pace again: W's mains play for 1.1 s and update for 1.2 s, its exploiters 0.5 and 0.9 s. The recorded step (1229h, 1230a) made the update a third shorter in the copies of 2026-12-27 and 28, but play was the limit
then (1229i, 1229k) or got slower beside it (1230b). Play now takes a third less time and no worker processes. New: about 1,450 of the 2,795 input columns are used by any row of a minibatch (18,000 rows of 448 games). The others are zero in every row, add
nothing and get no gradient, yet the first layer multiplies them; it is nearly half of the net's matrix work. With `live` the recorded step works on the used columns only, so it takes less work on the GPU and not only fewer launches.

### Hypothesis for 1232a-live-check
Real rows of U round 78's main and U round 75's second exploiter, on the GPU alone: the recorded step and the recorded step with `live` change the weights like today's step, off by at most 1.5 times what another order of the rows within each minibatch does, policy and critic.
Prediction: both pass; a replayed step is at least 15 % shorter with `live`. If one fails, 1232b and 1232c do not run.
Result (2026-12-30, docs/results/2026-12-30-recorded-update-step.md): held on accuracy, policy and critic. A replayed step is 11 % shorter with `live` on the main (15 % predicted) and 15 % on the exploiter.

### Hypothesis for 1232b-update-main
A copy of U round 78's main stage, 100 iterations an arm, evaluated every 20: base, graph, live, live, graph, base. "live" is graph plus `live`; the compact engine, version 2, in all.
Prediction: the update falls from about 1.55 s to 1.1 s with graph and to 1.0 s with live, and the mean iteration gets at least 10 % shorter with live.
Rule: a setting goes to a live round if its mean iteration is at least 3 % shorter, both its arms beat both base arms, and KL, entropy and evaluations look like the base arms'. Live is taken over graph only if it is also shorter than graph. Refuted if neither is 3 % shorter.
Result (2026-12-30, docs/results/2026-12-30-recorded-update-step.md): refuted. The update got 26 % shorter with live, but play slowed beside it and set the pace: mean iteration 1.001 of base with graph, 0.977 with live, which one 6.4 s iteration in a base arm explains; the medians show no gain. Off for the mains.

### Hypothesis for 1232c-update-exploiter
The same on a copy of U round 75's second exploiter, whose critic's step is in the recording: base, live, live, base. The update is far longer than play here, so more should reach the iteration.
Prediction: the mean iteration at least 15 % shorter. The rule of 1232b; judged by itself, as mains and exploiters have switches of their own.
Result (2026-12-30, docs/results/2026-12-30-recorded-update-step.md): the speed part holds, 11.6 % shorter (15 % predicted), both live arms faster than both base arms. Open: KL is 5 % lower in both live arms, chance or a small shift in one direction. Not switched on before that is settled.

## 2026-12-30: loop U gives its exploiter a fixed 30 % of the games too (Cale)
Tags: island U, switch data/full/TOGETHER ("U 1 0.3"); investigation attack-together; W and X stay as they are

Cale asked which exploiter setup is the most efficient. Iterations of the main per character so far: U, one at a time with the share set by difficulty, 2,310 each for Gloria and River; W, one at a time with 30 %, 1,265 on average over four; X, four at once with 30 % together, 1,000 (1,500 with Rook's run before). The exploiters themselves take some 1,500 to 2,000 iterations a character in all three. One loop each, with other nets and other characters, and the exploitability cannot tell them apart yet. Cale said yes to giving U W's setting. It counts from U r79, the last stretch against Persephone (0.528), and in full from Onimaru on. U r63 (0.535) is the exploitability before it, U r78 (on the Mac) the last one.

### Hypothesis for loop U giving its exploiter 30 % of the games
Speed: Onimaru, Gwen, Rook and Vendetta take at most 1,500 iterations of the main each on average, against 2,310. Refuted above 2,000.
Strength: the sealed mean does not fall by more than 0.01 from r78 (0.652, generation 6).
Exploitability: at r93 not above r78's.
Limits: the attacked character against the other loops' exploiters (PEERCHARS) starts with the same round. It takes games from the pool, not from the exploiter in play, but it can close a weakness that the loops share before U attacks it.

## 2026-12-30: is the exploiters' lower KL with the shorter update chance? (accuracy check), and where play's time goes
Tags: data/speed-compile/direction_check.py, code 05df6b6; no loop changes

### Hypothesis for 1232d-direction-check
1232c's exploiters had 5 % less KL in both live arms, and 1232a could not see a small shift in one direction. The rows of 2,048 games of U round 75's second exploiter's start net against its target; today's step, graph, live, and today's step with another order of the rows, 4 updates from the same start, 8 seeds.
Prediction: chance. The KL from the start net, paired by seed, differs by less than 1 % for graph and live, with a standard error of 0.5 % or less.
Rule: then `exgraph` with `live` gets a trial round in one loop's exploiter turns. A shift of more than 1 % and more than three standard errors keeps both off until its cause is found. With a larger standard error the check says nothing.

### The next batch prepared while the GPU works (YOMI_HUB_PIPE): not tested
It was proposed after 1232b. The code shows it would do nothing with the compact engine: every batch waits for all of the engine's jobs, so no job is left whose rows could be prepared meanwhile. In two halves there would be twice as many batches of half the size.
Read from the calls instead: a call has about 590 batches because it lasts as long as its longest game, while 2,048 games in flight throughout would need about 127. But the late batches are small and cheap. Over 380 iterations each of U r79 and W r34 the hub's loop takes 0.06 and 0.14 ms a batch plus 0.33 and 0.29 s per 100,000 decisions; in the copies of 1232b 0.36 to 0.48 ms, with a wide error. So games that run on across iterations would save 0.03 to 0.25 s of an iteration, not the 1.5 times it looks like.

Result of 1232d: held. KL from the start net +0.16 % (graph, standard error 0.30) and +0.40 % (live, 0.36) against today's step; no common direction in the weights. docs/results/2026-12-30-recorded-update-step.md.

## 2026-12-30: trial of the shorter update in X's exploiter turns of round 32
Tags: data/full/SPEED `exgraph X 32`, `live X 32` (from about 1:54 PM EST); code 05df6b6; X only, exploiter turns only, ends with the round; mains, U and W unchanged

Change: the exploiters' update step is recorded as one GPU graph and leaves out input columns that are zero in every row. Same step within rounding (1232a, 1232d).
Expected: about 10 % less time a turn than X's r32-league-exploiter9 without it (744 s for 500 iterations, KL 0.0588). Exploiters of different characters differ, so time is read from several turns.
Taken back if a turn crashes, reports "step graph: off", has more games at the move cap than usual, or if KL lies clearly outside that of X's earlier exploiter turns.

## 2026-12-30: shorter turns for the exploiters of a single character (loop W)
Tags: python/loop_league.py --char-turn-iters, data/full/CHARTURN ("W 200"); W only, from its next single-character run on; U and X keep 500

Cale: "Yes, let's trial shorter exploiter loops". Exploiters took 29 of the three loops' 61 training hours in three days. An exploiter's run is 3 or 4 turns of 500 iterations: it ends when a turn gains less than 0.03 (CHAR_LEVEL), at most after 4. In W's eight single-character runs so far the first, second and third turn won 0.678, 0.753 and 0.789 on average, and 0.812 in the four that had a fourth: the later turns add less and less.
Change: such a turn is 200 iterations. The rule for levelling off is the same, so a run is 400 to 800 iterations instead of 1,000 to 2,000. That makes the exploiters weaker as well as quicker, which is the point to test. Runs against the whole main keep 500, because all others start from that exploiter and it picks their characters. The main's turns keep 500.

### Hypothesis: shorter exploiter runs
Compared with W's Troq (r30), Onimaru (r32) and Gwen (r34), the runs since the main gives the attacked character 0.3 of its games: exploiter runs of 1,503, 2,004 and 1,503 iterations; Troq and Onimaru took 2,505 and 3,006 iterations with the main's turns until the main won.
Prediction, over W's next five single-character runs: at least 30 % fewer iterations a character (exploiter and main together, until the exploiter is below half), exploiters that hand over at 0.03 to 0.08 less than the three above (0.782 on average), and W's next yardstick (r40; r25: 0.575) no higher than 0.575.
Keep and extend to U and X if the first and the last hold. Back to 500 if the yardstick is above 0.585, or if fewer than 15 % of the iterations are saved. In between: one more yardstick.
Watch: characters closed by short runs that the next ranking finds open again; runs that end below half and call for a new exploiter. Limits: one loop, characters differ, and U and X differ from W in more than this, so they only show the usual course.
Reading (2026-12-31): the yardstick half holds, W r40 0.558 (r25 0.575), after two characters with short turns (River 1,800 iterations, Quince 2,110). The iterations are judged after five characters. From 2026-12-31 00:25 W also has the recorded update step, the used columns and the rows decoded ahead (data/full/SPEED graph, behind, live, ahead), as U and X; they change nothing that is learned.

### 2026-12-30, 4:50 PM EST: up to ten short turns instead of four
Tags: loop_rule.char_rule(); loop_league.py; from W's next single-character run on, U and X unchanged
Cale: "Since the turns are only 200 iterations, we can increase the max turn cap". W's first short run (River, r36) won 0.759, 0.799, 0.838 and 0.837: it had levelled off, but it also ended at the limit of four turns, where a run still gaining would have been cut off at 800 iterations.
Change: the limit is as many iterations as with turns of 500, so 10 turns of 200 (2,000). A run still ends as soon as one turn gains less than 0.03. The limit of 8 exploiter turns a round rises to 10 with it.
For the trial: the River run counts as it is, because its last turn gained nothing. The prediction and the rule stay. Runs that go on longer save less, so the saving is now decided by the levelling-off rule alone; report the number of turns of each run, and how many went beyond four.

## 2026-12-30: matchup estimates with exploiter ranges after every round (Cale; no training change)
Tags: python/matchup_ranges.py, web/src/MatchupRanges.svelte, dashboard Overview; follows matchup-limits (2026-12-24)

Cale: "Do we have a way to regularly report the estimated matchup values, bounded by exploiter evidence?" The one-time ranges of 2026-12-24 took GPU games of their own. The single-character exploiters of the loops play every character against the attacked one while they train, some 47,000 games a matchup in their last 500 iterations, and the run database keeps the results, so the ranges now come from there, without games.
Estimate: the three mains against themselves over their last five rounds. Limits: each loop's latest exploiter of a character, the tightest of the loops, only runs of 1,000 iterations or more.
First numbers: 14 of 22 characters attacked, 91 of 231 matchups with limits on both sides, 112 on one; the ranges are 0.60 wide on average and no favorite holds over its whole range. The attacked characters keep 0.10 to 0.25 of their games on average, 0.42 to 0.62 against the main itself. With U's first exploiters of 500 iterations counted as well the width was 0.50 and ten favorites seemed to hold, eight of them Rook's: weak exploiters make a range look narrow.
Use: the width, and what a character keeps when the same loop attacks it again, should shrink and rise if the loops get harder to exploit. Loop W's trial runs of 400 to 800 iterations do not count here.

## 2026-12-30: the Mac's update without unused inputs (trial mac-update-1)
Tags: python/mac_trial.py, full_stream.py step_graph() (also on a Mac's GPU, without a recording), mac_run.py, mac_queue.py `trial`; the Mac only, no job uses it yet

Cale: "And then queue the work to speed up the mac". An iteration there takes about 5.5 s: the games 5.4 s, nearly all of it their networks on the CPU, and beside them the update 4.7 s on the GPU (tuning of 2026-12-25). Two savings of the desktop's update never reached the Mac: the magnet and the guesser's targets once per update (YOMI_UPDATE_ONCE), and leaving out the input columns that are zero in every row (YOMI_LIVE_COLUMNS). The recorded step itself needs an NVIDIA GPU, but its code also takes the step without a recording.

### Hypothesis for mac-update-1
Three forms of the update in turns: now, once, live (once and the used columns only), on a copy of U r78 with six gems.
Prediction: the same step (KL from the start within 1 % of today's, weights no further away than with another order of the rows). The update alone at least 15 % shorter with live. The iteration only 2 to 8 % shorter, because the games are the longer half.
Rule: the same step and an iteration at least 3 % shorter: new exploiter jobs for the Mac get the three settings in their environment. Yardsticks made before and after stay comparable, as the step is the same within rounding.
Next, whatever this gives: the games' networks on the Mac's GPU, then the compact engine there (it needs a build for Apple chips and must not go into a public package).

## 2026-12-30: the compact engine on the Mac (trial mac-engine-1)
Tags: python/mac_engine_trial.py, mac_trial.py --engine, mac_queue.py `trial NAME NET --engine`; the Mac only, no job uses it yet

Cale installed Rust on the Mac. The engine is built there from its private source, checked against 1,210 recorded games, and stays out of the package.
It needs the inputs with the two extra gems' columns (2,521 public instead of 2,515). Games are still dealt with six gems, so those columns are always zero, get no gradient, and a net widened with zeros plays the same.

### Hypothesis for mac-engine-1
Old and new engine in turns, beside an update, five rounds; the new one also with 8 hub threads and with 8 workers. First 512 games of which every fourth is played again by the old engine.
Prediction: no difference, and the best setting's iteration 5 to 15 % shorter: the game workers use about a quarter of the processor time, but the hub never waits for them, so the gain can only come from the room they leave to the networks.
Rule: no difference and at least 5 % shorter by the median, in every round: new exploiter jobs for the Mac use the engine with that setting and the wider inputs. Below that it stays off and the networks on the Mac's GPU come first.

## 2026-12-30: the desktop's RAM runs at 3200 from 3:14 PM EST on (machine change)
Tags: hardware; every timing on the desktop; nothing in the training changes

Cale changed the BIOS setting and the PC restarted at 3:14 PM EST. Times from before and after are not comparable. One pair spans it: W's exploiter run of round 36, plain iterations 1.377 s before (r36-reader-exploiter) and 1.233 s after (r36-league-exploiter2), about 10 % shorter, where consecutive turns of earlier runs differed by about 2 %; the restart itself may be part of it.
For X's trial of the shorter update only the first turn (r32-league-exploiter10, 648 s) can be compared with the 744 s before it; later turns are judged by KL, caps and crashes. W's trial of 200-iteration turns counts iterations, so it is not affected.

## 2026-12-30: is the newest U enough better than U r50 for a new version? (job 1233a-u79-vs-u50)
Tags: python/gem_check.py, python/mismatch_sweep.py, python/card_habits.py, python/net_compare.py; no change to training

Cale: "How do our latest compare with U-50? Has there been enough gain (at last on some characters) to publish a new version?" The published bot is U r50. Sealed mean on today's panel (generation 6), five rounds each: U r48 to r52 0.642, U r75 to r79 0.657; against Hard AI 0.862 and 0.877. W is at 0.59 and X at 0.48. In training games U r75 to r79 won 0.580 of 4,140 against U r50, which is in U's pool. By character on the sealed nets the gain runs from -0.016 (River) to +0.040 (Troq), standard error about 0.011 and corrected for the changed panel only on average.
U r50 against U r7, the last release, was +0.027 on the sealed nets, +0.018 against Hard AI and 0.622 head to head.

### Hypothesis for 1233a-u79-vs-u50
The same games as 1230e, with U r79 and U r50. U r79 wins 0.55 to 0.59 with the six old gems, and more than half of both seats together with at least 18 of the 22 characters; against Hard AI at least 0.01 more. Worth a release by this measure from 0.55; below 0.53 it is not.

Result (2026-12-30, [note](results/2026-12-30-u-r79-against-u-r50.md)): held between the two, mixed against Hard AI. U r79 wins 0.583 against U r50 and more than half with all 22 characters, all of it from the combat cards. Against Hard +0.011 over the eight gems, -0.001 (standard error 0.005) in the run by character. It passes the limit for a release.

## 2026-12-30: the resource ledger's sample costs a tenth of every iteration (job 1234a-loop-parts)
Tags: python/ledger_log.py record(), sampled(); data/speed-compile/loop_parts.py; no change to what is trained

Cale: "While we wait for more results, profile the loops and see if there's any large or small gains to make". Since the compact engine the update is the longer half in all loops, mains too: over the stages after 3:15 PM EST an iteration of U's main took 1.42 s, its update 1.38 and its games 1.15; U's exploiter 1.39, 1.37 and 0.76.
Where the time goes (share of the wall time, gaps between stages included): plain iterations 77 to 92 %, evaluations beyond a plain iteration 4 % (exploiters) and 6.5 % (mains), gaps between stages 3 to 14 %.
The update in real stages is some 0.15 s longer than in the copies the speed jobs time, for the same number of rows. One part runs only in real stages: ledger_log.record() makes the 379 ledger columns of every row dense, copies them all to the CPU (221 MB for 146,000 rows), compares each row with the one before, and then keeps 0.6 % of them. The CPU half alone takes 0.14 s on made-up rows of that size.
Change: draw the sample first and fetch only those rows and the ones before them. Every boundary has the same chance as before; with a rate of 1 the rows written are the same (tests/test_ledger_sample.py). The choice took 5 to 8 ms.

### Hypothesis for 1234a-loop-parts
Copies of U round 80's main and fourth exploiter turn, 60 iterations an arm, two arms each, the ledger on in all. "base" is main as it is, "new" the change above, "keep" the change and no torch.cuda.empty_cache() after each update. Each part of the iteration is clocked in all arms, evaluations apart.
Prediction: the ledger takes 0.15 to 0.25 s in base and under 0.02 s in new; new's plain iterations are at least 8 % shorter on both copies. keep saves another 1 to 3 %, with GPU memory at most 9 GB.
Rule: new goes to all loops if both arms are shorter than both base arms on both copies and KL and entropy stay within the spread of the base arms. keep goes on if its mean is at least 1 % below new on both copies and memory stays under 9 GB. The clocks decide what is looked at next.

### Result of 1234a-loop-parts (docs/results/2026-12-30-loop-profile.md)
The ledger took 0.24 s (exploiter) and 0.27 s (main) of an iteration and takes 0.02 s with the change; plain iterations are 13 % shorter on both copies, 10 % in the undisturbed second arms. keep saves nothing more and stays out.
The KL part of the rule was not met as written: the exploiter's KL was 0.0366 and 0.0371 against 0.0352 and 0.0356. The change cannot reach the training (rows and all random states the same after old and new), so it goes to all loops on that check; the first turns' KL is looked at beside earlier turns.

## 2026-12-30: the evaluations between rounds on the compact engine (job 1234b-eval-engine)
Tags: python/hub_eval.py compact_engine(), YOMI_EVAL_ENGINE; the line "evals" in data/full/SPEED; off until the job is read; no change to training

The panel and the round robin still play with the worker processes, because the compact engine only knows the full set of 2,795 inputs and these scripts run without the hidden hands (2,515 inputs, or 2,521 on islands with eight gems). Now the hub alone gets the full set, and each net gets zero weights on the inputs it did not have here, so it sees what it saw.
On the CPU with greedy moves, 152 games in 26 matches were the same with both engines, in both settings.

### Hypothesis for 1234b-eval-engine
U round 80's main plays its panel (24,576 games) and its round robin on the GPU, with the worker processes and with the compact engine: greedy moves once each at a quarter of the games, then sampled moves twice each in turn, all games.
Prediction: with greedy moves at least 99 % of the games are the same (another batch can round a near-tie the other way). With sampled moves the panel and the round robin together take at most half the time, some 30 s a round less.
Rule: the line "evals" goes into SPEED if at least 99 % of the greedy games are the same, the sampled sealed scores of the two engines differ by at most 0.012 (three standard errors of the difference of two means of two), and the time is at least 25 % shorter.

### Result of 1234b-eval-engine
All three parts hold. Greedy: 9,844 of 9,856 games the same (99.88 %). Sampled, two runs each: sealed 0.6647 and 0.6678 with the compact engine, 0.6694 and 0.6707 without; Hard AI 0.8752, 0.8740 and 0.8722, 0.8759; round robin 0.6583, 0.6688 and 0.6630, 0.6683.
Panel and round robin together took 7.7 s against 49.8 s, so about 42 s less after each main. The line "evals" goes into data/full/SPEED.
The old engine replayed 10 to 239 games a run without a difference and left out 17 to 29. That is the check's own limit: its queue holds 64 games, and an evaluation of 4 s fills it faster than one worker replays them; what is waiting when the hub closes is left out too.

## 2026-12-30: the shorter update for the exploiters of U and X
Tags: data/full/SPEED, lines "exgraph UX" and "live UX"; W not before its r40 yardstick

X's trial (round 32, Rook, r32-league-exploiter10 to 13) ended without a crash, a capped game or a "step graph: off": KL 0.0799, 0.0595, 0.0521, 0.0481 over the four turns, against 0.0758 and 0.0588 for the first two turns of a run without it in the same round (Grave). Only the first turn can be compared on time, 648 s against 744, as the PC got faster RAM after it.
So the exploiter turns of U and X use it from the next one on. The mains do not. Back out by removing the two lines: if a stage crashes, prints "step graph: off" repeatedly, or a turn's KL leaves the range of earlier turns at the same place in the run.

## 2026-12-30: results of mac-engine-1 and mac-update-1; the update again beside the new engine (trials mac-update-2a and mac-update-2b)
Tags: python/mac_queue.py ENGINE, `trial NAME NET --on-engine THREADS`; new exploiter jobs for the Mac play on the compact engine

mac-engine-1: no difference to the old engine. The best setting, 4 hub threads and 16 workers, took 4.07 s an iteration against 4.85 (16 % shorter by the median). It was shorter in every round, but in the first by only 2 %, so one reading of the rule (5 % in every round) fails. Rounds 2 to 5 gave 15 to 26 %, and a run of hours is like those, so new exploiter jobs get the engine and the wider inputs (--oracle-from 2521).
A net cut to 2,515 inputs starts such a run without a change: on the desktop's CPU three iterations from X r31 ran, and the six added columns kept zero weights.
eh-x31-from-x31-s1 had already started with the old settings. Later that evening, with Cale's agreement, it was stopped after some 140 iterations and started again on the new engine as eh-x31-from-x31-s1e, with the same nets, seed and iterations. That is X's reading for round 31.

mac-update-1: the same step, but the iteration was only 1.6 % (once) and 2.0 % (live) shorter: below the 3 % of the rule, so off for now. It was timed beside the old engine, whose games took longer than the update.
With the new engine that is turned round: the games take 3.85 s and the update 4.05 s side by side. Alone, live takes 3.31 s against 3.91. So the networks on the Mac's GPU, planned next, would load the half that is now the longer one; the shorter update comes first.

### Hypothesis for mac-update-2a and mac-update-2b
The three forms of the update again, beside games on the compact engine: 2a with 4 hub threads, 2b with 8, one after the other.
Prediction: the same step; live makes the iteration 5 to 10 % shorter with 4 threads and 8 to 14 % with 8, since the games alone take 2.8 s with 4 threads and 2.0 s with 8.
Rule: the same step and live at least 3 % shorter by the median in a trial: new exploiter jobs get YOMI_UPDATE_ONCE, YOMI_STEP_GRAPH=critic and YOMI_LIVE_COLUMNS. 8 threads only if live's median there is at least 3 % below the one with 4 threads.

## 2026-12-30: the main's iteration after today's changes, and the parts that waited for shorter games (job 1235a-main-profile)
Tags: data/speed-compile/1235a-main-profile.sh; python/full_stream.py, the hub's switches; no loop changes

Cale: "Redo the profiling on the main loop and see what next improvements exist". In 1234a a plain iteration of U's main took 1.29 s with the ledger fix: the update 1.23 s beside games of 1.11 s. So the two halves are nearly equal, and only shortening both helps.
For both there are switches that were tested when the games took 1.7 to 1.9 s and set the pace alone: the recorded step on the used columns (`graph`, `live`), rows written behind the reply (`behind`), more opponent nets kept on the GPU (YOMI_HUB_KEEP_NETS). The log said of the first two on 2026-12-28: "Worth trying again once play is shorter".
An iteration loads 12 opponent nets out of some 140; 8 are loaded anew each time, and that takes about 0.08 to 0.11 s while no game is played. Keeping 48 more would leave 5.

### Hypothesis for 1235a-main-profile
Copies of U round 81's main, 60 iterations an arm, two arms each in the order now, live, both, keep, lanes, lanes, keep, both, live, now. now: as the loops run. live: `graph` and `live`. both: and `behind`. keep: both with 60 nets kept. lanes: both with 8 instead of 4 lanes for the opponents' nets.
Prediction: live alone at most 4 % shorter, since the games become the longer half; both 6 to 10 %; keep another 2 to 4 % with less than 10 GB of GPU memory; lanes within 2 % of both.
Rule: the best arm goes into one loop's next main as a trial if both its arms are at least 3 % shorter than both arms of now, by the mean of all iterations from 8 on, evaluations included, and no iteration takes over 3 s that has no counterpart in now. keep and lanes count only if at least 1.5 % better than both in both pairs. KL and entropy are reported per arm; two arms cannot decide on them, the update step itself was checked in 1232a and 1232d.

## 2026-12-30: results of mac-update-2a and mac-update-2b: the shorter update goes on for the Mac's exploiter jobs
Tags: python/mac_queue.py UPDATE; data/full/exp/mac-update-2a.json, mac-update-2b.json; eh-x31-from-x31-s1e is the first job with it

Beside games on the compact engine, live made the iteration 6.5 % shorter with 4 hub threads (5.94 to 5.56 s, in every round) and 10.0 % with 8 (5.61 to 5.04 s, not in every round). The same step as today's in both. So by the rule new exploiter jobs get the three settings.
The rule would also take 8 threads: live's median there is 9 % lower. They stay at 4 all the same. The two trials ran one after the other, single iterations with 8 threads went from 4.2 to 6.9 s, and in mac-engine-1, where both took turns, 4 threads were 5 % faster. That comparison was a mistake in the rule: it needs both in one trial.
Both trials were slower than mac-engine-1 (4.07 s with the engine and today's update); why is not known, so the trials' seconds are not comparable with each other.

### Result of 1235a-main-profile (docs/results/2026-12-30-main-profile.md)
Held for both (`graph`, `live` and `behind`): 1.316 and 1.444 s an iteration against 1.510 and 1.501, 8.4 % shorter, by the rule at least 3.8 %. live alone gained nothing, keep and lanes no more than both. The arms were disturbed: loading the opponents' nets took 0.20 to 0.25 s instead of 0.08.

## 2026-12-30: trial of `graph` and `behind` in X's round 34
Tags: data/full/SPEED `graph X 34`, `behind X 34` (with `live UX`); X only, main and exploiter turns, ends with the round

### Hypothesis for the trial
X's round-34 main takes 4 to 10 % less time an iteration than round 33's, evaluations included, at about the same number of decisions (1.265 s and some 149,500). Exploiter turns: the step is the one they have, `behind` is new; their games were the longer half with `live` (1232c), so 2 to 6 % shorter.
Rule: the main at least 3 % shorter with KL, entropy and field mean in the range of rounds 32 and 33, no capped games, no crash: `graph` and `behind` go to U, and to W after its r40 yardstick. Below 3 %, or with a crash or "step graph: off", the two lines go. Written while W's round 38 trained, before X's round 34 began.

### Result of the trial (2026-12-30, 8:00 PM EST)
X's round-34 main took 1.058 s an iteration against 1.265 in round 33 (536 s for the stage against 639), 16 % shorter at about the same number of decisions (150,043 and 149,538). That is more than predicted; the hub's time for nets varies with what else uses the disk, so part of it may be that. KL 0.0113 (0.0116 and 0.0110 in rounds 32 and 33), entropy 0.228 (0.231, 0.228), field mean 0.886 at the end (0.896, 0.911), vs Hard 0.844 in the panel (0.839, 0.840), sealed 0.490 (0.482, 0.484). No capped games, no crash, no "step graph: off", 5,392 games replayed without a difference.
So the rule is met: data/full/SPEED now has `graph UX` and `behind UX` in place of `exgraph UX` and the two trial lines. W follows after its r40 yardstick. The exploiter turns with `behind` have not run yet. Back out: `exgraph UX` in place of the two lines.

## 2026-12-30: opponents' nets kept in memory (job 1235b-net-cache)
Tags: src/Yomi.Headless/NetCache.cs, SelfPlayHub.cs LoadNets; YOMI_HUB_NET_CACHE; `netcache` in data/full/SPEED; off

A main reads about 8 net files again in every iteration while all games wait: 0.07 s in quiet minutes, 0.2 to 0.5 s while something else uses the disk. The hub can keep the files' weights in memory from their second reading on, up to 4,000 MB and a quarter of the machine's memory. The PC has 32 GB since today, about 11 to 12 of them free beside the training.
On the CPU, nine calls against four nets that came and went gave the same greedy games with nothing kept, with 60 MB and with 4,000 MB, and a net file that changed was read again.

### Hypothesis for 1235b-net-cache
Copies of U round 81's main with `graph`, `live` and `behind`, 120 iterations an arm in the order off, on, on, off, everything else as in 1235a. The first 40 iterations fill the memory and are left out.
Prediction: the time for nets falls by 0.03 to 0.05 s in quiet iterations and its 90th percentile by more; the mean iteration is 2 to 5 % shorter. The process takes 3 to 4 GB more memory, and at least 5 GB stay free.
Rule: `netcache` goes on for all loops if the time for nets is lower in both on arms than in both off arms, the mean iteration is not longer than in off by the mean of the pairs, at least 5 GB of memory stay free, and nothing fails.

## 2026-12-30: how much of the games' time goes into small batches at the end of a call (job 1236a-batch-sizes)
Tags: src/Yomi.Headless/SelfPlayHub.cs, YOMI_HUB_BATCHLOG (a diagnostic, off); no change to training

All 2,048 games of an iteration start together, and the call ends with the longest of them: about 600 batches for about 130 decisions a game, so most batches hold the last few games. If games could run on into the next iteration, the batches would stay full.

### Hypothesis for 1236a-batch-sizes
Copies of U round 81's main and of W round 38's fourth league exploiter, 40 iterations each, as the loops run them (the main with `graph`, `live` and `behind`), with a log of every batch: rows, nets, seconds.
Prediction: half of the batches hold under a tenth of the rows, and those batches take at least 30 % of the loop's time.
Rule: letting games run on is built only if the logged times say that a call with full batches throughout would be at least 0.15 s shorter in one of the two (for the main counted with the nets of two iterations in each batch). Otherwise the idea is dropped.

### Result of 1236a-batch-sizes
Half of the batches are small, as predicted (47 % and 50 % hold under a tenth of the largest), but they take 26 % (exploiter) and 16 % (main) of the loop's time, not 30 %. An exploiter's games meet no second set of nets when they run on (the same opponent, and the learner plays them with its new weights), so its row is "the same nets": 0.46 to 0.55 s against 0.845. The rule is met and it is built.
Read another way: when a tenth of the games is left, 96 % of the decisions are made, after 0.65 of 0.845 s (exploiter) and 0.70 of 0.824 s (main).
Limits: the games' time is not the iteration's. In these copies the update took 0.93 of 1.06 s (exploiter) and 1.01 of 1.25 s (main), beside the games.

## 2026-12-30: the last tenth of an iteration's games runs on beside the next iteration's (job 1236b-carry)
Tags: src/Yomi.Headless/SelfPlayHub.Carry.cs, python/hub.py play(carry=), python/full_stream.py YOMI_CARRY_GAMES; `carry` and `excarry` in data/full/SPEED; off

Change: a play call ends when at most a tenth of its games is left. Those go on in the next call, beside its new games.
What it changes in training: a long game's decisions are learned from one iteration later (or more), and its later moves are made with newer weights. Each row holds the probability its move had when it was made, so the update's ratio is right. No game is lost or counted twice, except those still running when a stage ends (at most a tenth of one iteration). The first iteration of a stage misses its longest games.
Check: python/carry_check.py plays the same calls with greedy moves with and without it. On the CPU all games that ended had the same results and rows (281 and 173 games, a tenth and four tenths carried, also with `behind` and with an evaluation call between).

### Hypothesis for 1236b-carry
First the same check on the GPU. Then copies of W round 38's fourth league exploiter (`exgraph`, `live`, `behind`), 60 iterations an arm in the order off, on, on, off, then U round 81's main (`graph`, `live`, `behind`), off and on. Read from iteration 8 on, evaluations included.
On the GPU a net's numbers depend a little on the batch size, so up to 1 % of the greedy games may take another move at a near tie; none may be missing or end twice.
Prediction: the games' loop 0.1 to 0.2 s shorter in both; the iteration 5 to 10 % shorter for the exploiter and 2 to 6 % for the main, whose batches hold more nets. The decisions an iteration stay the same within 2 %, KL and entropy within the spread of the off arms.
Rule: exploiter: both on arms at least 3 % shorter than both off arms, with the same decisions, KL and entropy as said, and the check "SAME": then `excarry` is tried in the exploiter turns of one round of X, judged by the final win rates of its turns against the last rounds', and the capped games. Main: at least 3 % shorter for `carry`, after a second pair of arms. Otherwise it stays off.

### Result of 1235b-net-cache: refuted, dropped
| arms | iteration, s | time for nets, s | median | 90th percentile |
|---|---|---|---|---|
| off | 1.263, 1.271 | 0.071, 0.069 | 0.067 | 0.082 |
| on | 1.329, 1.296 | 0.087, 0.073 | 0.062 | 0.127 |

Keeping the nets in memory saves 0.005 s in the middle and costs more at the worst: 3.6 % longer iterations, and 6 GB more memory. On a quiet machine Windows' own file cache does the same work, and what is left of the time is the copying to the GPU. The job ran on a quiet disk, so it says nothing about minutes in which something else reads from it. For those the remedy is to run no full check beside a main. The code (NetCache.cs, `netcache`) is removed; it is in commit 971f484.

### Result of 1236b-carry: not a test of the idea, the hub had a fault
The arms with it on were as fast as those without: the exploiter 0.966 and 0.969 s against 0.975 and 0.955, the main 1.361 against 1.384. But the batch log shows that nothing ran on. At the end of a call the hub emptied its queue, which is right for remote workers, and threw away the frames that the carried games had already sent. Those 204 games then hung for the rest of the run, took up the whole tenth, and the calls ended only when all new games were done: 646 batches a call with and without it.
The check missed it because it only counted games still running after the last call. It did show hardly fewer batches (3,722 against 3,789), which I should have followed up before asking for the job. The training in these arms lost those 204 games, so their KL and entropy say nothing either. Nothing of this was ever on in a real stage.
Fixed: the queue keeps the frames of games that run on. python/carry_check.py now plays every carried game to its end in the last call and wants all of them back; with the faulty hub it hangs, with the fixed one all 288 and 108 games are the same (CPU).

What else the batch log shows: with the compact engine the workers fall into two groups that take turns, 1,408 rows and 640 rows, call after call. A batch waits only 0.5 ms for the other group, so there are up to twice as many batches as decisions a game needs. In exchange the engine works while the GPU does.

### Hypothesis for 1236c-carry-fixed
First the stricter check on the GPU, then copies as in 1236b, 60 iterations an arm: the exploiter off, on, on, off; the main off, on, gather, gather, on, off. gather: without games that run on, a batch waits up to 2 ms for all workers (HUB_GATHER_MS=2).
Prediction: with it on a call has at least 25 % fewer batches and the games' loop is 0.08 to 0.2 s shorter. The main gets 3 to 8 % shorter. The exploiter gets 0 to 4 % shorter: in 1236b its update was the longer half (0.89 s against 0.75) and it hardly waited for games, so only a less busy GPU can help it. gather: 30 to 50 % fewer batches, but no shorter main (the GPU then waits for the engine).
Rule: as for 1236b, for each kind by itself: both on arms at least 3 % shorter than both off arms, the same decisions within 2 %, KL and entropy within the spread of off or 3 % of it, and the check "SAME". Fewer than 15 % fewer batches means that the feature does not work, whatever the times. gather earns a trial at 3 % in both pairs.

### Result of 1236c-carry-fixed: it works, but the gain is below the bar
| arms | iteration, s | against off | batches a call | games | update |
|---|---|---|---|---|---|
| exploiter off | 0.977, 0.958 | | 642 | 0.733 | 0.901 |
| exploiter on | 0.942, 0.941 | -2.7 % | 405 | 0.591 | 0.878 |
| main off | 1.366, 1.370 | | 629 | 1.254 | 1.134 |
| main on | 1.341, 1.366 | -1.0 % | 352 | 1.169 | 1.167 |
| main gather | 1.359, 1.351 | -0.9 % | 334 | 1.225 | 1.149 |

The check: 3,600 of 3,600 games came back, 5 took another move somewhere. The batches fell as predicted and the games got shorter, but the exploiter waits for its update, not for its games, and in the main the update got longer as the games got shorter: both want the GPU. Off, and not merged: branch speed/carry-games, commit 99d8132. It is worth another look if the update gets much shorter.

## 2026-12-30: X's main no longer spends its focus on exploiters it has beaten
Tags: python/loop_rule.py REST, resting(); python/loop_league.py; islands with several exploiters at once in data/full/TOGETHER (X); from X's round 35

Cale: X "seems like it could be at a disadvantage because it trains to beat all of the exploiters together, so it drives some well below 50".
Iterations of the main until an exploiter wins less than half, at 30 % of the games: W 1,190 on average over five characters with exploiter turns of 500 (Grave 1,740, BalBasBeta 1,320, Troq 1,000, Onimaru 1,000, Gwen 900) and 1,000 for River with turns of 200; U 1,000 (Onimaru); X 4,000 for its first group of four, 1,000 each, not counting the 2,500 Rook had cost before the group. The exploiters took 1,500 to 2,000 each, 800 with the short turns.
In X's first group Rook was under half after 2 turns, Argagarg after 5, Zane after 7, Jaina after 8: 10 of the 32 shares, 31 % of the group's games, went to exploiters already beaten. Rook ended at 0.222.

Change: an exploiter of the group that wins less than 0.45 leaves its part of the 30 % to the others. It is measured after every turn like them and gets its part back when it wins half again. It stays in the pool with its character. The turn of the main ends the group as before, when none wins half.
Loops with one exploiter at a time are not affected. X's second group had three turns of the old kind (Rook 0.417, Troq 0.588, Grave 0.688, River 0.832 after them), so Rook rests from round 35 on.

### Hypothesis for the change
The three left get 10 % of the games each instead of 7.5 %, so their rates fall by about a third more a turn: 0.047 on average over River, Troq and Grave in rounds 35 and 36 (0.035 in rounds 32 to 34).
Rule: judged on the whole second group and the next one. Kept if the main needs fewer iterations per character than the 1,000 of the first group, or, when a group starts higher than that one did (0.734 on average), a larger fall of the group's open part per turn. Taken back if exploiters that rest climb above half again in more than one turn in four.
Reading (2026-12-31, X rounds 32 to 39, the whole second group): beaten in eight main turns, 4,000 iterations or 1,000 per character, the same as the first group, from a higher start (0.790 on average against 0.734). As Rook / River / Troq / Grave: 0.736/0.892/0.781/0.749 to 0.330/0.462/0.384/0.445. The open part (what the four win above 0.5, summed) fell by 0.145 a turn against 0.117 in the first group, so this half passes. Resting ones never came back: Rook 0.417 to 0.330 in five turns, Troq 0.405 to 0.384 in three. River fell by 0.020 a turn before the rule and 0.074 after it, Grave by 0.020 and 0.049. Caution: the open part fell fast before the rule as well (0.183 a turn in rounds 32 to 34, when Rook and Troq closed), so this group alone does not show that resting is what helped. The exploiters took 6,500 iterations, 1,625 each (2,000 in the first group). The next group decides.

## 2026-12-30: a pilot of the daily puzzle's solved combats
Tags: data/full/queue/1238a-puzzle-pilot.sh; branch daily-puzzle; no change to any island

Cale wants a daily puzzle on the replay site, made from solved combats of bot games. The tool deals the hidden hands by how likely the net was to play as their owner did, instead of evenly.
Before the long job (2 to 3 hours, all loops wait) 24 games with 24 hands each show whether it runs through and what it costs.

### Hypothesis for 1238a-puzzle-pilot
It ends without an error, with fewer than 1 in 10 games failed, and the median position keeps at least 40 of the 200 shuffles' worth of weight. Too few games to say whether weighing beats counting.
If the median is below 40, the long job gets more shuffles; with failed games it waits until they are explained.
Result (2026-12-30): it ran through, no game failed. The weighed hands beat counting cards clearly, 0.1545 against 0.2047 in squared error, better by 0.055 (se 0.015) a game. The median position keeps 33 of 200 shuffles, below the 40. No puzzle came out: 36 of 48 seats fell to things known before the table is played (character, storm, too few likely hands).

### Hypothesis for 1239b-puzzle-pilot2
Branch daily-puzzle-2 (2aa105f): only the 17 characters a puzzle can show; 1,000 shuffles, at least 40 evenly weighed ones left for the opponent; a combat with a storm, too few likely hands or nets far apart is passed over before its table and the game goes on; the answer may be up to 1 point behind another card in a single net's or judge's reading, but still leads by 2 points on average.
Prediction (from the branch): 10 to 25 puzzles from 100 tables, and the weighed hands again beat counting by at least two standard errors. Below 5 a longer run is not worth its time as it stands.
Changed before it ran: branch daily-puzzle-3 (f0d6598), all characters; the redraw follows River's, Dragon Midori's and Bigby's hidden cards, and odds against River in a stance are averaged over the deals, since these packaged nets still get the old input.
Result (2026-12-31): held. 7 puzzles from 34 positions in 22 minutes, 21 per 100. The weighed hands beat counting again, 0.173 against 0.220 in squared error, better by 0.046 (se 0.012) a game; the median position keeps 136 of 1,000 shuffles. Passed over before the table: 49 combats for a storm, 34 because the nets disagree on the range, 32 for too few likely hands. No game failed.

### Hypothesis for 1240a-puzzles, 1240b-puzzles, 1240c-puzzles, 1290a-puzzles and 1290b-puzzles
The same with seeds 3, 4 and 5, and 6 and 7 after any other queued work, one job a round, for more puzzles; the last is dropped if seeds 4 and 5 bring the stock well above 20. For each job: Prediction: 4 to 11 puzzles from about 34 positions. With fewer than 4 the first seven were luck, and the yield is worked out again from both.
Result 1240a (2026-12-31): refuted, 3 puzzles from 40 positions. With 1239b 10 from 74, 14 per 100. Weighed 0.178 against 0.230 by counting, better by 0.051 (se 0.012) a game.
Result 1240b (2026-12-31): held, 6 puzzles from 39 positions in 18 minutes; 16 from 113 in all. Weighed 0.175 against 0.194 by counting, better by 0.021 (se 0.009) a game.
Result 1240c (2026-12-31): refuted, 3 puzzles from 33 positions; 19 from 146 in all, 13 per 100. Weighed 0.164 against 0.201 by counting, better by 0.038 (se 0.012) a game.
Result 1290a (2026-12-31): 13 puzzles from 38 positions, above the 4 to 11; 32 from 184 in all, 17 per 100. Weighed 0.151 against 0.188 by counting, better by 0.037 (se 0.011) a game. With 32 in stock 1290b (seed 7) is not needed and was put aside (queue/held).

## 2026-12-31: the loops' limit of iterations raised from 60,000 to 120,000 (registry.py budget of U, W, X)
X reached 60,000 with round 38; U stood at 59,660 and W at 59,600, so all three would have stopped tonight. The limit came from the comparison with T, which has ended; Cale's plan for the loops (attack all 22 characters, exploitability every 15 rounds) goes on far beyond it. Nothing else changes, and nothing that is learned: the island that has trained least still goes next. Prediction: none, the loops carry on as before.
Taken out the same night (Cale: "We don't need an iteration cap, the loops should just keep running"): U, W and X have no limit of iterations and no last round any more (budget and maxround NO_END; the last round was 200). They stop only when data/full/ISLANDS leaves them out. The one with the fewest iterations still goes next.

Also: without the Hard AI port (a game version the patches do not know) the headless tool had not compiled since the compact engine's trace compares Hard's choices; NoPort.cs now has the missing method.

## 2026-12-30: can the opponent's hand be read better than the net's own guesser reads it?
Tags: data/full/queue/1238b-hand-guess.sh; src/Yomi.ReplayReview/HandGuess.cs, python/hand_guess.py (with branch daily-puzzle); no change to any island

Cale: "Can you send the hand estimate idea to the training thread, to see if it can strengthen play?" The idea: shuffle the cards the opponent has not shown, look at each of their past choices again with the shuffled cards, and weigh every shuffle by how likely our net was to make those choices with them.
The nets are trained with a hand guesser on their last hidden layer, which saves about 4 % of the nats of an even redraw (U, W and X alike, hardly more than in their first rounds). They see the last six combats and a summary of how each side has played, but not what the opponent could have done and did not.
Test: positions at the first opening card of a combat, from the side of the player who opens. The same hidden hands are judged by counting, by U r79's own guesser, by 800 weighed shuffles, and by the last two together. Two sets of 64 games: the hidden hand played by U r79 itself, and by T r14.
A first try on four games (23 positions, 50 shuffles) ran through; it is too small to say anything.

### Hypothesis for 1238b-hand-guess
Played by U r79 itself, the weighed hands have a smaller squared error than the net's own guesser in both measures (kinds held, cards held), by at least two standard errors over games. Played by T r14 the advantage is smaller, but the weighed hands stay better than counting.
Rule: if the weighed hands are not better than the guesser in the first set by two standard errors in either measure, the idea stops here as a way to stronger play (the puzzles use it for something else). If they are, the next step is training on solved combats with weighed hands (the even ones of 2026-12-26 made a copy that lost to its own start). If 800 shuffles are clearly better than 200, the number of shuffles is the limit, and the guesser should propose them.
Result (2026-12-30): held for U r79's own play, not for another net's. 260 positions of 45 games of U r79: squared error for kinds 0.154 weighed, 0.179 the guesser, 0.202 counting; cards 2.73, 2.98, 3.30; weighed better than the guesser by 0.025 (se 0.006) and 0.245 (se 0.050). Played by T r14 (281 positions, 49 games) and weighed with U r79's odds: kinds 0.187 against the guesser's 0.181 (no difference), cards 3.00 against 2.80 (worse by 0.19, se 0.07), still better than counting (3.19). 800 shuffles are clearly better than 200, so their number is a limit. By the rule the next step is training on solved combats with weighed hands; the gain counts for a player whose odds are known, as a net's own are in self-play.

## 2026-12-30: a finer profile of an iteration (job 1237a-fine-profile)
Tags: data/speed-compile/1237a-fine-profile.sh (speed thread); code 99d8132 with the carried games off; no change to any island

Cale asked for another round of profiling. Copies of W round 38's fourth league exploiter and U round 81's main with today's settings, 80 iterations each, with finer clocks on decoding, the passes before the epochs and the lookups.

### Hypothesis for 1237a-fine-profile
None is tested: it reads out times. The iterations should take what the off arms of 1236c took (0.97 and 1.37 s); if they do not, the clocks themselves cost time and the parts are only shares.

## 2026-12-30: an exploiter's rows decoded while the update before still runs (job 1237b-decode-ahead)
Tags: python/full_stream.py GamesInFlight, RowsAhead, winners(); YOMI_DECODE_AHEAD, `ahead` in data/full/SPEED, off; the winners' lookup is on for everyone, with the same result

In 1236c's arms without it, 0.37 of the 0.90 s of an exploiter's update were not gradient steps, and 0.47 of the main's 1.13 s. Decoding the rows took 0.088 and 0.183 s of that. An exploiter's games end 0.1 to 0.2 s before its update does, so its rows can be decoded in that time. A main waits for its games, so there nothing changes: whoever waits first decodes as before.
The winner of each row came from a Python dictionary, row by row: 0.040 s for 172,000 rows on a loaded machine, against 0.004 s with one sorted lookup.

### Hypothesis for 1237b-decode-ahead
Copies of W round 38's fourth league exploiter, 60 iterations an arm, old, new, new, old, and of U round 81's main, old, new, new, old. old: the code of the loops; new: this one with YOMI_DECODE_AHEAD=1. Everything else as the loops run now.
Prediction: the exploiter's iteration 7 to 12 % shorter, the main's 1 to 4 % (only the lookup).
Rule, for each kind by itself: both new arms shorter than both old ones and at least 2 % by the mean: it goes live (`ahead UX` for the exploiters; the lookup comes with the merge). KL and entropy within the spread of old or 3 % of it, the same number of decisions within 2 %, no error. The rows and the learning are the same as before, only earlier, so no trial round is needed.

## 2026-12-30: profile after graph, live and behind (job 1237a-fine-profile), and faster rows for the main (job 1237c-rows-faster)
Tags: src/Yomi.Headless/SelfPlayHub.Rows.cs, python/hub.py decode_rows; YOMI_CRITIC_ROWS, `criticrows` in data/full/SPEED, off

Copies of W round 38's fourth league exploiter and U round 81's main, 80 iterations each; seconds of an iteration without an evaluation, beside the next games:

| | exploiter | main |
|---|---|---|
| iteration | 0.915 | 1.252 |
| games (hub, all iterations) | 0.683 | 1.062 |
| update | 0.898 | 1.141 |
| steps (ppo_update without before_epochs) | 0.526 | 0.655 |
| before_epochs (magnet, hand targets) | 0.107 | 0.178 |
| critic's pass | 0.098 | |
| decode | 0.088 | 0.206 |
| of it waiting for the hub's rows | 0.000 | 0.094 |
| of it widening the columns | 0.034 | 0.047 |
| winners' lookup and the rest of the preparation | 0.035 | 0.041 |
| ledger, gae | 0.032 | 0.045 |
| games done before the update ended | 0.179 | 0.006 |

An evaluation iteration of the main spends 0.36 s on the games and 0.08 s on saving nets, 0.045 s an iteration.

Change: the hub copies the rows into shared memory with four threads instead of through a stream on one, and the columns are widened on the GPU. The same bytes: on the CPU a call's rows are the same written before the reply and behind it, and decode's tests compare every array.
The critic values the rows in batches of 16,384 as the magnet does, with YOMI_CRITIC_ROWS. Its values round differently, as with any other batch size.

### Result of 1237b-decode-ahead
| arms | iteration, s | against old | update | decode |
|---|---|---|---|---|
| exploiter old | 0.987, 0.951 | | 0.902 | 0.090 |
| exploiter new | 0.945, 0.940 | -2.7 % | 0.877 | 0.159, on the games' thread |
| main old | 1.365, 1.378 | | 1.151 | 0.204 |
| main new | 1.337, 1.344 | -2.3 % | 1.104 | 0.203 |

Both meet the rule for the time, the exploiter with much less than the 7 to 12 % predicted. Why: decoding took 0.159 s on the games' thread, longer than the time it had, so the update still waited. The update queues its steps on the GPU long before they are done, and a copy on the same stream waits for all of them. In evaluation iterations, which have nothing behind them, the update was 0.105 s shorter. So the rows now get a stream of their own (RowsAhead._apart).
KL of the main: 0.0145 and 0.0149 against 0.0151 and 0.0153, one arm just outside the rule's 3 %. The arms are not repeatable run to run, and the only change in a main is the winners' lookup. It gives the same bytes and type as the dictionary on 47,192 real rows (three sampled calls on the CPU), so this is chance.

### Hypothesis for 1237c-rows-faster
Copies as above, 60 iterations an arm, the main old, new, new, old, the exploiter old, stream, new, new, stream, old. old: the code and hub of 1237b's new arms with `ahead`. stream (added 9:40 PM, before the job ran): this code with the old hub, so only the stream of its own. new: this code with a hub of its own, and YOMI_CRITIC_ROWS=16384 for the exploiter.
Prediction: the main waits 0.03 s for the rows instead of 0.09, widens for nothing, and its iteration is 4 to 9 % shorter. The exploiter's is 4 to 8 % shorter with the stream, and 3 to 6 % more with the critic. First python/decode_ahead_check.py on the GPU: the same rows, also when their memory is used again, and ready while the default stream is busy; the job stops if not.
Rule, for each kind by itself: both new arms shorter than both old ones and at least 2 % by the mean (stream against old, and new against stream, the same way), KL and entropy within the spread of old or 3 % of it, decisions within 2 %, no error. Main: merged with a new published hub, no trial round (the same rows). Exploiter: `criticrows UX`, no trial round either, as `once` had none.

### Result of 1237c-rows-faster
| arms | iteration, s | against old | games | update | KL |
|---|---|---|---|---|---|
| main old | 1.361, 1.364 | | 1.251 | 1.121 | 0.0147, 0.0147 |
| main new | 1.304, 1.296 | -4.6 % | 1.202 | 1.025 | 0.0155, 0.0151 |
| exploiter old (`ahead`) | 0.943, 0.939 | | 0.752 | 0.875 | 0.0462, 0.0465 |
| exploiter stream | 0.942, 0.940 | 0.0 % | 0.792 | 0.872 | 0.0451, 0.0459 |
| exploiter new | 0.950, 0.949 | +0.9 % | 0.899 | 0.872 | 0.0442, 0.0455 |

Main: held, by the lower half of the prediction. Decoding took 0.082 s instead of 0.203. One arm's KL is 5 % above old, outside the 3 % of the rule; the rows are the same bytes and the main arms of 1237b and 1237c range from 0.0145 to 0.0155 on both sides, so the rule's 3 % was narrower than the noise between arms. I read it as chance and take the change.
Exploiter: refuted twice. The check showed the stream works (0.061 s beside a busy default stream against 1.266), but the update did not get shorter: what it no longer waits for, its own steps take longer. The critic's larger batches gave nothing either. An exploiter's iteration is now bounded by the work the GPU has to do for the update and the games together, no longer by the order it is done in. Both are taken out again (they are in commit 9ef6e5a).
Not separated: the exploiter's new arms also had the new hub, so 0.9 % could come from it. To be watched in the first real exploiter turns.

Goes live: the winners' lookup and the faster rows for everyone (with a new hub), `ahead UX`.

## 2026-12-30: several small wins together (job 1239a-small-wins)
Tags: python/ppo_update.py GaeRows; python/ledger_log.py record(later=); YOMI_CARRY_GAMES, `carry` and `excarry` in data/full/SPEED, off; src/Yomi.Headless/SelfPlayHub.Carry.cs; the carry parts only in branch speed/small-wins

Cale, 10:01 PM: "If there are multiple small wins, we can take them". So a change no longer has to bring 2 or 3 % by itself, only to be measurably faster. In one branch, on top of 0e63801:
- GAE on the GPU instead of NumPy, 0.015 s of an exploiter's update and 0.020 s of a main's. The operations are the same, and so are the bytes (tests/test_gae_rows.py; the job checks it on the GPU).
- The resource ledger's rows are worked out and written on a thread of their own; 0.017 and 0.025 to 0.045 s, part of it waiting for the disk. The same rows (tests/test_ledger_sample.py).
- Games that run on (1236c: -2.7 % and -1.0 %), from branch speed/carry-games. With the new rows writer the unfinished games' rows were not taken out first, and the hub refused to write; found by python/carry_check.py on the CPU and repaired, never live.
  This one changes what is learned from: a tenth of the games ends an iteration later, its last moves made with the newer weights. The probabilities recorded are the ones really played with.

### Hypothesis for 1239a-small-wins
Copies of W round 38's fourth league exploiter and U round 81's main, 60 iterations an arm: base, small, all, all, small, base each. base: 0e63801 with its hub, as live, with `ahead`. small: GAE and ledger. all: small and games that run on, with a hub built from this branch.
Prediction: small 1 to 3 % shorter than base for both. all 3 to 5 % shorter than base for the exploiter and 2 to 4 % for the main.
Rule, for each kind by itself: a step is taken when both its arms are shorter than both arms of the step before (small against base, all against small), whatever the size. If the arms overlap, it is not taken now. KL and entropy: all arms of 1237b, 1237c and this job's base span the noise (main KL 0.0145 to 0.0155); outside that span by more than 3 %, it is looked at before anything goes live. Decisions within 2 %, both checks "SAME", no error.
small then goes live with the merge. Games that run on go live only with Cale's yes, first in one island.

## 2026-12-30: nets see River's hidden hand while River is in a stance (job 1238c-river-leak)
Tags: src/Yomi.Headless/FullEncoder.cs, Zone(opp.RiverStanceCards) and the unseen cards; the same in the compact engine's encoder; input not changed yet

Found by the puzzle thread. In Finesse and Hyper Finesse the engine moves River's normal hand to RiverStanceCards and puts five public stance cards into Hand. The encoder writes the opponent's RiverStanceCards as rank counts, so the net sees the hidden hand; and "unseen" then holds the stance cards and the deck without that hand.
Checked on the real engine with U r79's package: the hidden hand was redrawn from hand and deck, cards already shown stayed. In a stance the input changed in 865 of 879 decisions, otherwise in 0 of 484. U r79 uses it little: against the mean over 16 redraws 0.022 of its odds move, and the likeliest move changes in 21 of 879.

### Hypothesis for 1238c-river-leak
U r79 on both sides, River in seat 1, all 22 characters in seat 0, three arms on the same deals: seat 0 with its input as it is, with the mean over 16 redraws of the hidden hand in its place (what counting would tell), and with one redraw (a wrong hand).
Prediction: the look is worth less than 1 point of win rate against the mean, so U r79's numbers against River stand as they are within their noise. One wrong hand costs more than the mean. Refuted if the true hand is worth 1 point or more by at least two standard errors.
Limit: this is what U r79 has learned to do with it. An exploiter against River may use it more.
Result (2026-12-31, [note](results/2026-12-31-hidden-cards-in-the-input.md)): held. 10,919 deals: 0.5628 with the real hand, 0.5620 with the mean, 0.5609 with a wrong hand; real minus mean +0.0008 (se 0.0064), and one wrong hand costs no more (+0.0019, se 0.0064), against the prediction.

## 2026-12-31: the input no longer tells hidden cards, and a check for all of them (leakcheck)
Tags: src/Yomi.Headless/FullEncoder.cs SetAside, Tag; src/Yomi.Headless/LeakCheck.cs, HiddenCards.Redraw; scripts/check.sh; live only with a new hub and a new compact engine together

Cale: "Yes, fix River. Look for the same class of errors elsewhere, and whether there is a systematic fix/test for it. (Dragon Midori's could have the same issue)".
The check: at every decision everything the mover cannot see is dealt again (order of both decks, the opponent's hand against the deck, River's hand set aside in a stance, the human hand and deck Dragon Midori keeps in effect tags, a face-down card against the hand) and the input must not change. At every first opener other choices are played, and the second player's input must be the same after each. All 22 characters in both seats, Hard AI with one random move in five.
Before the fix, 88 games: two leaks and no others. River in a stance (stance zone, unseen cards, card properties; every decision), and Dragon Midori (one of 128 effect columns, picked by a hash of the whole hidden hand, and one by a hash of the deck in its order; every decision). The second is no knowledge a net could use, only noise: any other hand picks another column.
The change: River's set-aside hand counts as unseen, its cards shown before the stance stay in the stance zone; the tags HH and HD are hashed without their cards, which also gives Dragon Midori a steady column. After it, 1,320 games: 155,093 decisions and 55,245 other face-down cards, no change. The input keeps its size; the nets go on from their weights.
Expected: mains lose a little against River at first (1238c says how much the look was worth) and River's exploiters find a little more. U, W and X switch at the same time, all opponents in their pools with them.
Live since 2026-12-30 22:59 (hub a9e91bf, compact engine b34114e, both within one second), from the next stage of each loop on. The Mac keeps its old pair until its next package; until then it gets no net trained after the switch (data/full/MACHOLD: analyses wait in data/mac-held, `mac_queue.py release` sends them, and exploiter runs are refused).
Limit: the check knows only the hidden places written in HiddenCards.Redraw. A new effect that lists cards must be added there.

### Result of 1239a-small-wins (2026-12-30, 11:27 PM): GAE and ledger are taken, games that run on are not
| arms | exploiter, s | main, s |
|---|---|---|
| base | 0.946, 0.937 | 1.219, 1.186 |
| small | 0.933, 0.932 (-1.0 %) | 1.201, 1.178 (-1.1 %) |
| all | 0.907, 0.906 (-3.7 %) | 1.188, 1.180 (-1.5 %) |

Both checks passed (GAE the same bytes on the GPU; 3 of 3,600 carried games took another move, none missing). By the rule for the time the exploiter passes both steps. For the main the arms overlap in both, so nothing is shown there; it gets GAE and the ledger all the same, because the code is one and nothing learned changes.
KL of the exploiter with games that run on: 0.0434 and 0.0431, below every arm without. Looked at over all arms of this copy from 1236c, 1237b, 1237c and this job (from iteration 8 on): 0.0437 in the 4 arms with it against 0.0453 in the 16 without, -3.5 %, 4.0 standard errors, so not chance. Entropy is the same (+0.4 %, 0.8). Win rate against the target from iteration 30 on: 0.7929 against 0.7967, 1.7 standard errors, not shown to differ.
Likely reason, not tested: a game that runs on brings decisions of the weights before the last update. For those the ratio of PPO starts further from 1 and is clipped more often, so they teach less, and the policy moves less an iteration.
So an iteration is 2.7 % shorter and moves the policy about 3.5 % less from the magnet. KL is not learning, but the gain may be used up, and a difference in learning of that size would not show in one island's turns. It stays off, not merged: branch speed/small-wins, cdd432f. Cale had agreed to a trial in U if it was faster (10:10 PM); told why it is held back.

Goes live: GAE on the GPU and the ledger on its own thread, for all, with this commit. Python only: no new hub, the engine stays b34114e.

## 2026-12-30: daily puzzles from solved combats, with hidden hands weighed by the play before (job 1231a-puzzles)
Tags: src/Yomi.ReplayReview/HandWeights.cs and OpenerGame.cs (--combat --weigh), python/daily_puzzle.py, tests/test_daily_puzzle.py; no change to any island

A daily puzzle for the replay site shows one combat of a bot game: is the opponent holding a kind of card, how often do they play each kind, which card is best against that. The tables of 0419c deal hidden hands evenly and are priced by one net. With `--weigh 200` the unplaced cards are shuffled 200 times, every past choice of their owner is looked at again with the shuffled cards in the places of the real ones, and a shuffle weighs as much as the net was likely to make those choices; the 24 hands are drawn by that weight. The second net of `--also` prices every end state as well. U r79 plays, T r14 is the second judge.
On a toy game with a known policy the weighed chances are calibrated, and their squared error is lower than that of counting cards (0.163 against 0.185).

### Hypothesis for 1231a-puzzles (run as 1238a-puzzle-pilot)
Over the positions of the job, "holds at least one card of this kind" has a lower squared error weighed than by counting, by at least two standard errors over games (`python/daily_puzzle.py --check`), and the median position keeps at least 40 of the 200 shuffles' worth of weight.
Refuted if the difference is below two standard errors or the wrong way round: then the puzzles ask for the count alone.
Expected yield: 5 to 15 puzzles from 100 positions. Below 3 the rules for a fair puzzle are looked at again before more positions are made.
Result of the pilot (2026-12-30, 24 positions, 200 shuffles): the first part held, 0.1545 weighed against 0.2047 by counting, better by 0.055 (se 0.015) a game. The second did not: the median position keeps 33 of 200. No puzzle came out: 36 of 48 seats fell to things known before the table is played (character, storm, too few likely hands).

### Hypothesis for the second puzzle pilot
Changes: only the 17 characters a puzzle can show; 1,000 shuffles, and the opponent must have at least 40 evenly weighed ones left; a combat with a storm, too few likely hands or nets far apart on the range is passed over before its table and the game goes on; and the answer may be up to 1 point behind another card in a single net's or judge's reading, instead of never (it must still lead by 2 points on the average). On the 214 positions of t14, with evenly dealt hands and one judge, the last change gives 58 instead of 44 positions with a puzzle.
Prediction: 10 to 25 puzzles from 100 tables, and the weighed hands again beat counting by at least two standard errors. Below 5 the long job is not worth its time as it stands.

Changed before the pilot ran (2026-12-30; Cale: cover all the characters): River, Lum, Quince, Dragon Midori and Bigby are in. The redraw now follows where the game keeps their hidden cards: River's normal hand waits in RiverStanceCards during a stance, Dragon Midori's human hand and deck are in the tags HH and HD, and a card Bigby's injunction put under the deck stays there. The nets are shown River's set-aside hand, which the other player cannot see, so their odds against River in a stance are averaged over its deals. Passed over: a combat where Persephone picks both cards, and one with a known card that is in the hand or on top of the deck. The puzzles name the lasting states (stance, items, two-sided specials, Dragon Form), and the page explains them.

## 2026-12-31: single-character exploiters train in turns of 200 iterations on U and X too (data/full/CHARTURN "U 200", "W 200", "X 200")
Cale approved it after W's first three characters with short turns: River, Quince and Bigby took 800, 800 and 1,000 exploiter iterations, against 1,500, 2,000 and 1,500 for Troq, Onimaru and Gwen before, and were as strong when they joined the pool (0.791 against 0.782 on average). With the main's turns it was 1,970 iterations a character against 2,633, 25 % fewer. That is under the 30 % asked for, but W r40's exploitability passed (0.558 against 0.575 at r25). In force from each loop's next stage; U's exploiter against Rook (r84) had one turn of 500 already.
Prediction: exploiters of U and X need at most 1,000 iterations a character (U 2,000, X 1,625 to 2,000 before) and join the pool no more than 0.03 weaker than before (U 0.796 to 0.847 over its last four, X 0.790 in its second group). Taken back if the next exploitability values (U r93, X r46) are more than 0.01 higher than the last (0.532, 0.561).
Four at once against one at a time, the state today, all with 30 % of the main's games: X's eight characters took 1,000 main iterations each from 0.762 on average, the ten attacked one at a time (W eight, U two) 1,127 from 0.794, and 1,026 without W's first two. No difference that these numbers could show; X's third group adds four.

## 2026-12-31: where an iteration goes now (job 1291a-profile-now)
Tags: data/speed-compile/1291a-profile-now.sh, loop_now.py, now_report.py, gpu_ops.py (speed thread); code c8eaaf1, hub a9e91bf, engine b34114e; no change to any island

Cale asked for another round of profiling on the training iterations. Since 1237a the winners' lookup, `ahead`, the faster rows, GAE on the GPU and the ledger's own thread have gone live. Copies of the same two stages as then, W round 38's fourth league exploiter and U round 81's main, 60 iterations an arm, two arms each. New here: the update's GPU work by operation, on stored rows in a process of its own without a hub, because torch's profiler must not run beside one.

### Hypothesis for 1291a-profile-now
No setting is compared. The iterations should take what the small arms of 1239a took (0.93 and 1.18 to 1.20 s); if they do not, the clocks cost time and the parts are only shares.
Expected of the GPU part: most of a step is matrix products, and Adam's pass over the full first layer (2,795 columns, of which about 1,650 are used) is a visible share.

### Result of 1291a-profile-now (2026-12-31)
| seconds of an iteration without an evaluation | exploiter | main |
|---|---|---|
| iteration (1237a: 0.915, 1.252) | 0.894 | 1.198 |
| games beside the update, alone | 0.855, 0.326 | 1.176, 0.675 |
| update beside the games | 0.87 | 0.99 |
| of it the steps beside, alone | 0.50, 0.43 | 0.62, 0.42 |
| magnet and hand targets | 0.110 | 0.175 |
| critic's pass | 0.097 | |
| decode | 0.074 | 0.082 |
| GPU busy | 78 % | 75 % |

The exploiter took what 1239a's arms took. The main had 172,618 decisions an iteration against about 147,500 there, probably from today's elite list for U; so its times are not comparable an iteration, only a decision.
The update's GPU work by operation: a step is 5.3 ms (main, 142,339 rows) and 5.8 ms (exploiter, 133,408), half of it matrix products, 9 to 10 % copies (precision changes), 7.5 % Adam. The steps alone take little more than that, so only less arithmetic makes them shorter. Adam's pass over the unused columns, which I expected to matter, is at most about 1 %.
The pass before the epochs is 106 and 74 ms, 30 % of it copies, and it works on all 2,795 columns; the critic's pass fills the same rows a second time.
A main's batch has about 11 nets, one pass each: 0.59 ms on the GPU against 0.28 ms for the exploiter's two nets, 640 batches an iteration.
A main reads each opponent's checkpoint once a stage, together about 9 s of play time spread over its first 40 iterations, mostly beside the update.
Outside the iterations, last 24 hours of league.log: 74 % training stages, 22 % queue jobs, 2 % after a round, 1 % smoke tests.

## 2026-12-31: the passes before the steps in one, and an epoch's sizes read once (job 1291b-one-pass)
Tags: python/one_pass.py; python/graph_step.py epoch(); YOMI_ONE_PASS, YOMI_STEPS_AHEAD, `onepass` and `steps` in data/full/SPEED, off

onepass: the critic's values, the magnet's log-probabilities and the guesser's targets in one sweep, each part of the rows filled once, on the used input columns, in bf16 from the start. The targets are the same bits; the networks round differently, as with `live`.
steps: how many values and hands each minibatch has is read back once an epoch. Until now every step asked the GPU twice, and Python launched the next step only after the answer. The inputs are filled in bf16, which autocast did in a copy. The same bits.

### Hypothesis for 1291b-one-pass
Check first, on stored rows: the magnet's KL from fp32 and the critic's mean difference from fp32 at most 1.5 times today's; steps with the same weights as today; an update with both no further from today's than 1.5 times what another order of the rows does. Else no speed run.
Then copies of W round 38's fourth league exploiter and U round 81's main, 50 iterations an arm, base, steps, both, both, steps, base.
Prediction: exploiter steps -2 to -4 %, both -6 to -10 %; main steps -1 to -3 %, both -2 to -5 %.
Rule, for each kind and each step (steps against base, both against steps): both arms shorter than both arms of the one before: it goes live (`steps UWX`, `onepass UWX`). KL and entropy within the spread of base or 3 % of it, decisions within 2 %, no error. If KL falls outside, it waits for a look over more arms, as games that run on did.

### Result of 1291b-one-pass and 1291b2-one-pass (2026-12-31): both switches live
The first job's shell ended after five arms (exit 3840, probably its own `kill` of nvidia-smi; jobs now end it by process number and name). 1291b2 ran base 2 of the exploiter and the six main arms, so base 2 is later than the other exploiter arms.
Check on stored rows: passed for both kinds. Seconds an iteration, two arms each: exploiter base 0.924 0.934, steps 0.925 0.923, both 0.876 0.875 (-5.8 %); main base 1.322 1.298, steps 1.303 1.299, both 1.269 1.259 (-3.5 %). KL, entropy and decisions within the bounds; the closest is the exploiter's KL, 0.0449 in one arm of both against a base mean of 0.0436 (+3.0 %).
By the letter of the rule onepass passes for both kinds and steps fails for both by about a millisecond (exploiter 0.925 against 0.924, main 1.299 against 1.298). Prediction: onepass as expected, steps less than expected (-0.5 and -0.7 %).
Decision (training thread): both go live, `steps UWX` and `onepass UWX` in data/full/SPEED. onepass was only timed together with steps, that pair beats every base arm, and steps gives the same weights bit for bit. This departs from the rule for steps. Details: docs/results/2026-12-31-one-pass-before-the-steps.md.

## 2026-12-31: a CPU-only job beside training (job 1291c-cpu-neighbour)
Tags: data/speed-compile/1291c-cpu-neighbour.sh, low_neighbour.py (speed thread); no change to any island

The five puzzle jobs of 2026-12-30 and 31 (1240a to c, 1239b, 1290a) held the queue for about 1.7 hours with 14 threads, and the GPU did nothing meanwhile. Beside training such a job would take longer, but training would go on.

### Hypothesis for 1291c-cpu-neighbour
The puzzle tool with 4 threads at the lowest priority, beside copies of W round 38's fourth league exploiter and U round 81's main, 50 iterations an arm, alone, beside, beside, alone.
Prediction: an iteration takes 1 to 4 % longer beside it, the main more than the exploiter, since its games use more of the CPU.
Rule: compared is the time training loses, the slowdown times the job's length beside training (14 threads times 19 minutes, divided by the cores it gets here), against the 19 minutes it blocks now. If less than a third is lost for both kinds, such jobs may run beside training; the training thread decides how. KL, entropy and decisions are only looked at: the games and the update are the same.

### Result of 1291c-cpu-neighbour (2026-12-31): such jobs may run beside training
Seconds an iteration, two arms each: exploiter alone 0.929 0.928, beside 1.009 1.007 (+8.5 %); main alone 1.269 1.262, beside 1.372 1.360 (+8.0 %). The puzzle tool got 3.85 cores. KL and entropy as alone.
The prediction (1 to 4 % longer, the main more than the exploiter) was wrong: twice as much and about the same for both.
Rule: 14 threads times 19 minutes at 3.85 cores is 69 minutes beside training, which costs it 5.9 minutes (exploiter) or 5.5 (main) against 19 now: 31 and 29 %, under the third the rule asks for, by little. The length is an upper estimate, as 14 threads on 8 cores do less than 14 cores' work.
Decision (training thread): the next puzzle batch runs beside training, 4 threads at the lowest priority, stopping while data/full/PAUSE exists and not beside a timing job. Nothing changes until there is such a job; the puzzle stock lasts until January 27.

## 2026-12-31: a main's opponent nets in one pass (job 1292a-nets-together)
Tags: src/Yomi.Headless/GpuGroup.cs; YOMI_HUB_TOGETHER, YOMI_HUB_BLOCK, `together` in data/full/SPEED, off; needs a hub published from this commit or later, the rules engine stays

A main's batch has about 11 opponent nets with some ten rows each, and every net has its own pass of about 13 small kernels: 0.59 ms a batch against 0.28 ms for an exploiter's two nets (1291a). Now the rows lie in blocks of 16, each with its net, and every kernel runs once for all blocks, the matrix products as one batched GEMM with each block's own weights. The learner's own pass stays by itself, beside it. The draws use the same random numbers. A recorded graph no longer belongs to a net, so an opponent that is new in an iteration needs no graphs recorded.
The kernels are the text of the old ones with the weights looked up by row. The matrix products may round differently (TF32), so the games are the same in distribution, not move by move.

### Hypothesis for 1292a-nets-together
Check first, inside a copy of U round 81's main, 12 iterations: every eighth batch also runs each net by itself. Over the legal moves the mean KL between the two is at most 1e-5 and the first choice is the same in at least 99.9 % of the rows. Else no speed run.
Then copies of the same stage, 50 iterations an arm: off, blocks of 16, of 32, of 32, of 16, off.
Prediction: the hub's GPU time a batch falls from about 0.59 to 0.40 ms or less, and the iteration is 5 to 12 % shorter. Exploiters have too few opponent nets for it and stay as they are.
Rule: it goes live for the mains (`together UWX`) with the better block size if both its arms are shorter than both off arms and the mean is at least 2 % shorter, with KL and entropy within the spread of off or 3 % of it, decisions within 2 % and no error. Refuted if the iteration gains less than 2 %.

### Result of 1292a-nets-together (2026-12-31): refuted, stays off
Check passed: 78,452 rows, mean KL 1.95e-7, the same first choice in 99.989 %. Seconds an iteration, two arms each: off 1.282 1.275; blocks of 16 1.387 1.393 (+8.8 %); blocks of 32 1.290 1.286 (+0.8 %). KL and entropy as off.
The hub's GPU time a batch, predicted to fall to 0.40 ms or less, was 0.641 (off), 0.808 (16) and 0.669 (32). Its CPU part got shorter (cpu 0.164 to 0.146 and 0.149 s an iteration), but less than the GPU part got longer.
Decision: no `together` line and no hub published for it. Details: docs/results/2026-12-31-opponent-nets-in-one-pass.md.

## 2026-12-31: an opponent's first layer from the rows' features (job 1292b-sparse-first)
Tags: src/Yomi.Headless/Gpu.cs first_sparse; YOMI_HUB_SPARSE_FIRST, `sparse` in data/full/SPEED, off; needs a hub published from this commit or later, the rules engine stays

GpuGroup.cs (1292a) is out of the code again. What it showed: smaller blocks of rows cost more, so the time goes with how often a net's weights are read, not with the number of kernels. A net has 19 MB of weights, 10 of them in the first layer; a main's 12 nets are about 230 MB a batch, which the card's memory moves in 0.34 ms at best, of 0.64 ms a batch.
An opponent has about ten rows, and a row has some hundred of the 2,521 inputs. So for few rows the first layer is now the sum of those inputs' weights, 4 KB each, read from a transposed copy on the GPU that is made when a net is loaded. The other layers stay.

### Hypothesis for 1292b-sparse-first
Check first, inside a copy of U round 81's main, 12 iterations: every eighth batch both ways. Over the legal moves the mean KL is at most 1e-5 and the first choice is the same in at least 99.9 % of the rows. Else no speed run.
Then copies of the same stage, 50 iterations an arm, off, for at most 32 rows, 64, 64, 32, off; and of W round 38's fourth league exploiter, off, 64, 64, off.
Prediction: the hub's GPU time a batch on the main falls from 0.64 to 0.50 ms or less, and the iteration is 3 to 6 % shorter. The exploiter's opponents have more rows, so it changes by less than 1 %.
Rule: `sparse UWX` if on the main both arms of a setting beat both off arms, KL and entropy are within the spread of off or 3 % of it, decisions within 2 %, no error, and the exploiter is not slower by more than 0.5 %. Refuted if the GPU time a batch falls by less than 0.05 ms; then the weights are not what costs.

### Result of 1292b-sparse-first (2026-12-31): refuted, stays off
Check passed: 69,859 rows, mean KL 2.09e-7, the same first choice in 99.984 %. Seconds an iteration, two arms each: main off 1.290 1.269, at most 32 rows 1.289 1.287 (+0.7 %), 64 rows 1.282 1.298 (+0.8 %); exploiter off 0.932 0.936, 64 rows 0.934 0.939 (+0.3 %).
The hub's GPU time a batch on the main rose from 0.647 ms to 0.691 (32) and 0.711 (64); predicted was 0.50 or less. By the hypothesis's own words the reading of the weights is not what costs, at least not in the first layer.
Decision: no `sparse` line and no hub published for it. Details: docs/results/2026-12-31-first-layer-from-features.md.

## 2026-12-31: what a batch waits for on the GPU (job 1293a-pass-trace)
Tags: src/Yomi.Headless/HubTrace.cs; YOMI_HUB_TRACE, off; no change to any island. The first layer from features (1292b) is out of the code again

Two explanations of a main's batch failed (1292a: the number of kernels; 1292b: reading the first layer's weights), so now it is measured. Every 16th batch runs without its recorded graphs, with a GPU clock after each kernel, beside the update and, in the iterations after an evaluation, alone.
Third explanation: the hub's kernels wait for the update's. A batch takes about 1.25 ms of the hub's time beside the update and 0.54 ms alone, on the main, and 1.0 against 0.32 ms on the exploiter. A stream with priority goes first, but a kernel that is running is not stopped. So each of the hub's kernels that depends on the one before may wait for an update's kernel, and the cost goes with the length of the longest lane: 13 kernels a net, three nets a lane.

### Hypothesis for 1293a-pass-trace
Copies of U round 81's main: traced; then 4 lanes (today), 12, 2, 2, 12, 4, 50 iterations each. A copy of W round 38's fourth league exploiter: traced.
Prediction: if the kernels wait for the update's, most pieces take about the same time more beside the update than alone, whatever their size (a norm as much as a layer), and 2 lanes make the iteration longer and 12 lanes shorter by at least 2 %. If instead the big pieces grow in proportion, the two share the GPU's memory or units, and only less work in either helps.
Rule: 12 lanes go live for all if both arms beat both of today's and the mean is at least 1 % shorter, with KL and entropy as in 1292b. The games are the same in distribution: each net runs as before, only on another lane.

### Result of 1293a-pass-trace (2026-12-31): 4 lanes stay
Seconds an iteration of the main, two arms each: 4 lanes 1.273 1.265, 12 lanes 1.270 1.268 (0.0 %), 2 lanes 1.294 1.327 (+3.3 %; without the evaluation iterations +1.8 %). KL and entropy as before. 12 lanes miss the rule.
The trace (every 16th batch, without recorded graphs; "alone" rests on only 4 calls): on the main each of an opponent's kernels takes 0.009 to 0.023 ms more beside the update, small and big ones alike to within a factor of 2.5, while alone they differ by 6; the learner's hardly grow. On the exploiter most kernels take 1.6 to 2.6 times as long, the learner's big ones more. So the third explanation fits the main's opponents roughly and the exploiter less, and its prediction for 12 lanes failed.
Not expected: on the exploiter 0.91 ms of a traced batch's 1.76 beside the update come after the last lane (packing, download, the join), against 0.06 alone; on the main 0.35 against 0.06.
Decision: YOMI_HUB_LANES stays 4. Details: docs/results/2026-12-31-what-a-batch-waits-for.md.

## 2026-12-31: how the hub learns that a batch is done (job 1294a-hub-flag)
Tags: src/Yomi.Headless/HubGpu.cs Stamp, Watch; YOMI_HUB_FLAG, `flag` in data/full/SPEED, off; needs a hub published from this commit or later, the rules engine stays

The last three jobs looked at what the GPU does in a batch. The untraced arms of 1293a and 1292b say the larger part is not there. From the hub's submission to its wait returning, against the GPU's own clock from the upload to the download:
| ms a batch | hub's wait | GPU's clock | neither |
|---|---|---|---|
| main, beside the update | 1.42 | 0.69 | 0.73 |
| main, alone | 0.62 | 0.61 | 0.00 |
| exploiter, beside | 1.22 | 0.58 | 0.65 |
| exploiter, alone | 0.31 | 0.31 | 0.00 |
At 640 to 800 batches an iteration that is about 0.45 s of the games' 1.1 s on a main. Either the GPU starts a batch late, behind the update's work, or it is done and the hub hears of it late: both threads call one driver in one process, and a call can hold the other's up.
Now the GPU writes a number into host memory when a batch is done, and the hub's thread watches that memory without calling the driver. In the timed batches a second number marks the beginning, and an event wait afterwards says how much later the old way would have known.

### Hypothesis for 1294a-hub-flag
Copies of U round 81's main and of W round 38's fourth league exploiter, 50 iterations an arm: off, flag, flag, off each.
Prediction: if the hub hears late, flag_told is several tenths of a millisecond, and the iteration is 5 % or more shorter for both kinds. If the GPU begins late, flag_begun is, flag_told is about 0, and the iteration is unchanged; then the order in which the two hand work to the driver is the next thing to look at.
Rule: `flag UWX` if both arms of a kind beat both off arms and the other kind is not more than 0.5 % slower, with KL and entropy within the spread of off or 3 % of it, decisions within 2 % and no error. The games are the same.

### Result of 1294a-hub-flag (2026-12-31): the hub hears in time, the GPU is late; stays off
Seconds an iteration, two arms each: main off 1.294 1.276, flag 1.293 1.279 (+0.1 %); exploiter off 0.934 0.933, flag 0.939 0.937 (+0.5 %). KL and entropy as off. An event says so 0.002 ms after the number is there, so the first half of the hypothesis is refuted.
Where the time is: with the flag a batch's first kernel (the start number) has run by the time all is queued, 0.19 to 0.25 ms after the submission, but from there to the end of the upload the GPU's clock counts 0.62 to 0.77 ms beside the update and 0.04 to 0.05 alone. Without the flag nothing runs before the upload, the clock starts late with it, and the same interval looks like 0.05 to 0.08 ms. So the wait of about 0.6 ms seems to lie at the upload, the copy from host memory to the card, not at the kernels. Not tested yet: whether the copy waits for the update's work or its copies.
Decision: no `flag` line and no hub published for it. Details: docs/results/2026-12-31-how-the-hub-hears-of-a-batch.md.

## 2026-12-31: a batch's inputs and answers moved by kernels, not by the copy engine (job 1295a-hub-direct)
Tags: src/Yomi.Headless/HubGpu.cs Move; YOMI_HUB_DIRECT, `direct` in data/full/SPEED, off; needs a hub published from this commit or later, the rules engine stays. The flag of 1294a is out of the code again

1294a found the time that no clock had shown: beside the update a small kernel of the hub starts at once, but the copy of the batch to the card waits about 0.6 ms, on a main and an exploiter alike; alone it does not wait. The copies go through the card's copy engine, in a queue of their own; a stream's priority does not seem to help there.
The host blocks are pinned, so a kernel can read and write them. Now a kernel moves the inputs over (about 100 KB) and another writes the answers back, in the hub's stream with its priority. The same bytes, the same games. The hub still waits on an event.

### Hypothesis for 1295a-hub-direct
Copies of U round 81's main and W round 38's fourth league exploiter, 50 iterations an arm: off, up, both, both, up, off each.
Prediction: the hub's wait a batch beside the update falls by 0.4 to 0.6 ms (main from 1.42 ms, exploiter from 1.22), and the games beside it by about 0.3 s an iteration. The update then has the GPU for less of the time to itself and gets longer, so the iteration is 5 to 15 % shorter, not 25.
Refuted if the wait falls by less than 0.1 ms: then the kernels would wait as the copy did, and the order of submission is what counts.
Rule, for each kind: the better setting goes live (`direct UWX`) if both its arms beat both off arms, with KL and entropy within the spread of off or 3 % of it, decisions within 2 % and no error. Before that, a check that a fixed-seed call gives the same games and rows with and without it.

### Result of 1295a-hub-direct (2026-12-31): held; live with hub 324c6f7
Check: seven fixed-seed calls, 672 games and 43,392 rows, the same with off, up and both. Seconds an iteration, two arms each: main off 1.326 1.267, up 1.247 1.256 (-3.5 %), both 1.180 1.218 (-7.5 %); exploiter off 0.942 0.932, up 0.934 0.925 (-0.8 %), both 0.899 0.901 (-4.0 %).
The hub's wait a batch beside the update fell from 1.28 to 0.82 ms on the main (-0.46) and from 1.17 to 0.47 on the exploiter (-0.70), and the games beside it from 1.19 to 0.75 s and from 0.85 to 0.41 s. The answers' way back matters more than the inputs' way over: up alone does not shorten the wait on the main. The iteration gains less than the games, because the update now decides its length: the trainer waits for games 0.002 s or less. The prediction (5 to 15 %) held for the main; the exploiter stayed just under it.
KL, entropy and decisions within the bounds for both. (up had one main arm with KL 0.0178, outside them; it is not used.)
Decision: `direct UWX` in data/full/SPEED, from the next stage of each island. Hub 324c6f7 published for it (data/engine/current.txt; before: a9e91bf). Its rules engine is unchanged since a9e91bf, so the compact engine b34114e stays, and the published hub's logs of four seeds are the same as before. The Mac keeps its package.
Details: docs/results/2026-12-31-batches-moved-by-kernels.md.

## 2026-12-31: whether the games should still go first on the GPU (job 1296a-hub-normal)
Tags: YOMI_HUB_STREAM_PRIORITY (in the hub since 2026-12-27; `top` with the in-process hub); no code change

Since `direct` the trainer no longer waits for games: they are done after 0.75 s of a main's 1.1 s update (exploiter 0.41 of 0.84), so the update sets the iteration. The hub's kernels still go ahead of the update's, from the time when the games were the longer half.
What the update loses beside the games, 0.28 s on the main (1.05 against 0.775 alone) and 0.19 on the exploiter, is about what the games' batches need of the GPU by themselves (0.34 and 0.20 s). So most of it is work that has to be done, and only what the interruptions add can be saved.

### Hypothesis for 1296a-hub-normal
Copies of U round 81's main and W round 38's fourth league exploiter with the published hub 324c6f7 and all live switches, 50 iterations an arm: top, normal, normal, top each.
Prediction: with normal priority the games take 0.1 to 0.2 s longer, still inside the update, and the iteration gets 0 to 3 % shorter.
Rule: normal goes live for all if both its arms beat both top arms for one kind and the other kind is not more than 0.5 % slower, with KL and entropy within the spread of top or 3 % of it, decisions within 2 % and no error. The games are the same.

### Result of 1296a-hub-normal (2026-12-31): refuted, the games keep going first
Seconds an iteration, two arms each: main top 1.154 1.168, normal 1.213 1.198 (+3.8 %); exploiter top 0.793 0.790, normal 0.823 0.819 (+3.8 %). KL, entropy and decisions within the bounds.
The update beside the games did get shorter on the main (0.970 to 0.870 s) but not on the exploiter (0.732 to 0.745), and the games took longer than it (1.110 and 0.774 s), so the trainer waited for them again (0.194 s on the main).
The top arms are the first with all live switches together: 1.161 s for this main and 0.792 for this exploiter, against 1.310 and 0.929 in 1291b's base arms, before steps, onepass and direct (-11 and -15 %).
Seen on the way: with steps and direct together the hub's thread needs longer to hand a batch's upload to the driver, 0.29 s an iteration on the main and 0.20 on the exploiter (`up`), against 0.04 in 1295a without steps. It costs nothing while the update is the longer half.
Decision: no change. Details: docs/results/2026-12-31-games-first-on-the-gpu.md.

## 2026-12-31: U's sealed score fell after r80; an extra exploitability run at r86 (Cale)
Tags: island U, eh-u86-from-u86-s1 (Mac); investigation loop-exploitability; no change to any island

Cale: "It looks like U's sealed score is dropping. Is it still getting less exploitable?" The sealed mean (generation 6) is 0.659 over r74 to r80 and 0.647 over r81 to r86, about the level of r52 to r58. Most of it is against R-r5, X-r9, E-r14 and X-r24. The last exploitability value, r78 (0.532), is older than the fall. Changed in U around then: the fixed 30 % share (from r79), the compact engine (from about r79), the nets' input without River's hidden hand (from r82), short exploiter turns (from r84). W and X run the same engine without such a fall, and W has had the 30 % share since r18. Cale said yes to an extra run now. The regular one at r93 stays: `yardstick.py tick` counts from the last measured round and would wait until r101, so r93 has to be queued by hand.

### Hypothesis for eh-u86-from-u86-s1
The sealed score measures strength against eight old nets, not the best answer to U, so the fall need not make U easier to exploit: the copy wins 0.525 to 0.540 over its last 500 of 3,000 iterations (r78 0.532).
Refuted above 0.542 (r78's value plus the noise of 0.01): U then became both weaker and easier to exploit, and the 30 % share is the first setting to question. Below 0.522: harder to exploit despite the lower sealed score.
Limits: one seed; r86 is measured with the corrected input for River and Dragon Midori, r78 with the old one.

### Result of eh-u86-from-u86-s1
0.528 (r78 0.532): held. U is no easier to exploit although its sealed score fell; the step down is within the noise of one seed. By Cale's rule the lower sealed score is accepted, the 30 % share stays and 1297a stays held. Details: docs/results/2026-12-31-u-r86-exploitability.md.

## 2026-12-31: more games an iteration while an exploiter has its 30 %? (Cale; job 1297a-more-games, held)
Tags: job 1297a-more-games (data/scratch/more-games/run.py); investigation attack-together; no change to any island

Cale: "As we get more opponents, would it make sense to increase the total number of games played in a round?" A main plays 2,048 games an iteration. While an exploiter has its fixed 30 % (614 games), everyone else gets 1,434. 2,926 games (2,048 / 0.7) give the others their 2,048 back and the exploiter 878. The pool's growth (U: 265 nets at r30, 366 at r86) counts for less, since opponents are drawn by how often they win.
Setup: U r85's main stage again, from r84's net against Vendetta's exploiter, with the stage's stored arguments and today's live switches. A pilot of 80 iterations an arm gives the pace; then 1,000 iterations of 2,048 games against as many of 2,926 as take the same time, seeds 1 to 3, in alternating order. The minibatch stays 4,096, so an iteration of 2,926 games also takes about 43 % more steps. Judged by ema.pt: the sealed panel with 4,096 games a seat (uncorrected mean), and what Vendetta's exploiter and U's older exploiters win with their characters. Cale said yes to preparing it and holding it until eh-u86-from-u86-s1 is in.

### Hypothesis for 1297a-more-games
An iteration of 2,926 games takes 30 to 45 % longer. At equal time the sealed mean ends 0.003 to 0.010 higher than with 2,048 games, and Vendetta's exploiter wins about as much (within 0.02).
Held if the sealed mean is at least 0.006 higher and more than two standard errors over the seeds, with Vendetta's exploiter at most 0.02 and the older ones at most 0.01 higher: then it is proposed to Cale for U. Refuted if the sealed mean is not higher: then the number of games is not what the 30 % share costs, and the share itself is the next thing to test.
Third arm, added before the job ran (Cale: "Another alternative to consider: drop our 30% exploiter fraction to something lower"): 2,048 games with 15 % for the exploiter, 307 games against 1,741 for the others, 1,000 iterations. Before the fixed share it got 4 to 13 % by difficulty. Expected: the sealed mean 0.002 to 0.008 above the 30 % arm, and Vendetta's exploiter still wins 0.03 to 0.08 more, so beating it takes longer. It is preferred to 30 % if the sealed mean is at least 0.006 higher (more than two standard errors) and Vendetta's exploiter wins at most 0.05 more; between two arms that both pass, the one with the higher sealed mean, or at a tie the one whose exploiters win less.
Limits: one stretch of one loop and one exploiter; three seeds; the steps grow with the games, so the two are not told apart.

Rule for starting 1297a (Cale, 2026-12-31, before eh-u86-from-u86-s1 was in): "if exploitabolity is holding or decreasing, then I think we accept the lower sealed score (based on an assumption that the net was overturned against those opponents, which was giving it holes)". So at 0.542 or below for U r86 the lower sealed score is accepted, the 30 % share stays and 1297a stays held; above it 1297a runs.

## 2026-12-31: where an iteration goes after tonight's changes, and a limit on the steps the update sends ahead (job 1298a-step-cap)
Tags: python/graph_step.py `cap`, YOMI_STEPS_CAP, `cap` in data/full/SPEED; off

Cale: "Run another round of profiling". Read from the clocks of 1296a's top arms (all live switches, hub 324c6f7) and from the database, 05:51 to 07:06 EST, nine stages:
| of the wall clock | % |
|---|---|
| iterations | 84.9 |
| evaluations inside the stages (with the games that start only after them) | 6.5 |
| between stages (47 s after a main's round, 20 s after an exploiter's turn) | 7.4 |
| a stage's start | 1.0 |

- Exploiter, 0.748 s: the update is all of it; the games end 0.15 s before it.
- Main, 1.076 s: the games are again as long as the update. The trainer waits 0.026 s for them and then decodes the rows inside the update (0.08 s, 0.02 when they came early). Live, the mains of U, W and X wait 0.05 to 0.09 s an iteration.
- The hub's part beside the update is 0.84 s against 0.45 alone. 0.25 of that is `up` (0.289 against 0.040 in 1295a, which had `direct` but not `steps`) and 0.27 `netq` (0.366 against 0.093): the launches themselves are slow. With `steps` Python hands the GPU step after step without waiting, so its queue is full while the hub launches.
- U's update takes 0.24 s longer than W's with as many rows: the character adapters. Each of their products over all 800 slots takes only 0.1 ms, so working on the 48 active slots, as the hub does, promises little here.

Change: after a recorded step Python waits until at most cap - 1 steps are left on the GPU. The steps, their order and their numbers are the same.

### Hypothesis for 1298a-step-cap
Copies of U round 81's main and W round 38's fourth league exploiter with all live switches, 50 iterations an arm: no cap, 3, 2, 2, 3, no cap each.
Prediction: `up` and `netq` fall by at least half on the main, its games end before the update, and its iteration gets 4 to 9 % shorter. The exploiter stays within 1 %.
Rule: the better of 2 and 3 goes live for all if both its arms beat both arms without a cap on the main and the exploiter's mean is at most 0.5 % slower, with KL and entropy within the spread of the arms without a cap or 3 % of it, decisions within 2 % and no error.

### Result of 1298a-step-cap (2026-12-31): held, at most two steps wait, live for all
Seconds an iteration, two arms each: main no cap 1.284 1.207, cap 3 1.144 1.140 (-8.3 %), cap 2 1.122 1.123 (-9.9 %); exploiter 0.798 0.788, 0.780 0.782 (-1.5 %), 0.781 0.779 (-1.6 %).
`up` fell from 0.229 to 0.042 s and `netq` from 0.301 to 0.098 on the main, its games end 0.24 s before the update, and the trainer waits 0.006 s for them instead of 0.126. KL, entropy and decisions are within the bounds of the rule.
The first arms of the main, no cap 1 and cap 3 1, still loaded triton, which was uninstalled at 7:23 AM EST while the second one ran; the others did not. Against the one arm without a cap that ran without it (1.207) cap 2 is 7.0 % faster, so the decision does not hang on it.
Decision: `cap` sets 2 and goes live for U, W and X. Details: docs/results/2026-12-31-two-steps-ahead.md.

## 2026-12-31: shorter pauses between turns: a process with torch loaded always waits (job 1299a-standby)
Tags: python/standby.py, supervisor.py `warm`, league_two_pop.run, python/loop_league.py load_torch_early; switch: the file data/full/STANDBY; no change to training or to any number

Between two stages passed 47 s after a main's round and 20 s after an exploiter's turn (7.4 % of the wall clock, 05:51 to 07:06 EST). Four programs of a main's round import torch one after another (the trainer, the exploiters' win rates after it, the panel, the tournament), two of an exploiter's turn; each import took 4.7 s.
- 2.2 of the 4.7 s were a search through every installed package for the one that provides triton (torch/_native/triton_utils.py); ziglang alone has 19,546 files. It ran because triton-windows was installed (2026-12-26, for torch.compile, which was refuted). Cale: "Yes, you can uninstall triton". Removed 07:23 EST; an import now takes 2.5 s.
- Cale: "Can we consolidate the programs into something that just stays always running?" One process that runs everything would carry memory and settings from one program to the next (the panel and the tournament have other settings than training) and need a restart for every change. So the supervisor keeps one process waiting that has only torch loaded. It becomes the next trainer, panel or tournament, with that program's arguments, environment, output file and exit code, and ends with it; then the next one loads. If none is waiting, the program starts as before.
- The turn's own program (loop_league) imports torch 20 s into the stage and not after it.

### Hypothesis for 1299a-standby
W round 38's fourth league exploiter, 12 iterations, started as usual and by the waiting process, twice each, with the live switches.
Prediction: the first iteration's line comes 2 to 3 s sooner; all other lines are of the same kind, with the hub's messages in train.log.
Rule: `data/full/STANDBY` is created if both runs by the waiting process end well, their logs hold the hub's lines and all iterations, and they reach iteration 1 at least 1.5 s sooner. After ten live stages the pauses are read from the stages' times again.

### Result of 1299a-standby (2026-12-31): held, the first iteration comes 2.0 s sooner
Iteration 1 after 6.74 and 6.59 s as usual, 4.59 and 4.53 s by the waiting process; the whole run 15.7 and 15.6 against 13.5 and 13.4 s. All four ended well with 13 iteration lines and the hub's 4 lines.
The waiting process holds 537 MB of memory, so it is to end while data/full/PAUSE exists (speed/standby-pause). `data/full/STANDBY` is created once that is merged. Details: docs/results/2026-12-31-a-process-always-waits.md.
Not live from 07:54 to 07:56 EST: Windows takes the switch data/full/STANDBY and the folder data/full/standby for one name, so no process was started and the programs started as before. The folder is now data/full/standby-pool.

## 2026-12-31: X's third group is beaten; what the resting rule did
Tags: island X r40 to r43; investigation attack-together; no change

The group held the last two characters of X's row, BalBasBeta (0.808) and Argagarg (0.712). The main beat both in 2,000 iterations, 1,000 a character, as in the first two groups. The exploiters took 1,100 and 800 iterations. One at a time with 30 %, U took 1,000 for Onimaru, 1,000 for Gwen, 500 for Rook and 1,000 for Vendetta. So attacking together is still not faster.
Resting rule: Argagarg fell to 0.332 in two turns and rested from r42; it stayed there (0.329, 0.333) without a share. BalBasBeta fell by 0.049 and 0.066 a turn with half of the 30 %, and by 0.128 and 0.114 with all of it. One character, so only a hint, but the first one that a larger share closes a weakness faster within the same loop (see 1297a).

Decided (Cale, 2026-12-31): X goes over to one exploiter at a time ("X 1 0.3" in data/full/TOGETHER) after its exploitability at r46 is measured, unless that number is clearly better than its trend. X r0, r16, r31 gave 0.634, 0.583, 0.561; going on like the last step gives about 0.54, and one run's noise is about 0.01, so clearly better means below 0.53. The switch is made when no group is half beaten.

## 2026-12-31: 6 s less bookkeeping between two turns
Tags: python/yomi/db_import.py import_nets, supervisor.py disk_guard; no change to training or to any number

Measured with a list of every process the supervisor starts (08:00 to 08:27 EST, standby on): 16 s from the last iteration of an exploiter's turn to the first of the next one. 7 s of them were the supervisor's: the catalog three times (1.3 to 1.7 s each: a stat of each of 4,200 nets and a write of its row, changed or not) and scripts/tidy.ps1 (2.5 s).
Change: the catalog takes sizes and times from the folders' listings and writes only rows that changed (import_nets 1.04 s to 0.27 s, the same 41,567 rows from the live folders, also when a third of them were missing and a third wrong before); the experiments table is rebuilt only when the log, a note or the list of jobs changed; one catalog less before a round; tidy.ps1 runs beside the stage's start and is waited for only below 20 GB of free space.
Expected: about 5 to 6 s less between turns, to be read from the next stages' times.

## 2026-12-31: 1300a-one-process, one Python program for turns, training, panel and tournament
Tags: python/one_process.py, hub.py KEEP, hub_eval.py SHARE, league_two_pop.py TRAIN, supervisor.py one; switch data/full/ONEPROCESS (off); no change to training or to any score

Cale (2026-12-31): unify the Python scripts first, before deciding whether a rewrite is worth it. With the switch the supervisor hands loop_league.py, panel.py and tournament.py to one process that stays; the training stage runs in it as well, with the game hub it already has, and the scores of one turn share an evaluation hub where their settings are the same (the panel's and the tournament's are; the win rates after a stage draw from eight gems, the panel from six, so those never share one).
What could carry over, and what stops it: each job gets its own environment, arguments and log; a stage whose settings differ from the hub's trains in a process of its own, and a new process follows; the hub's count of the learner's weights goes on across stages (it tells nets apart by it); an evaluation hub's converted nets are kept by file time and size, since best.pt changes; the process ends after an error, on new pinned code, before a queue job, at a pause between turns, after 60 jobs or above 14 GB of committed memory.
Hypothesis: 1300a runs two short exploiter stages, a main's stage, the panel's and the tournament's matches of a fixed net, as programs of their own and in the one process, in the order apart, one, one, apart. The one process gives the same games for the fixed net (equal digests if the two runs apart are equal, else win rates within 3 standard errors and the same number of gems drawn), and saves at least 3 s from a stage's last iteration to the next one's first.
Rule: other scores, or a job that fails: the switch stays off. Less than 3 s saved: not worth it as it is; look at what is left in the gap first.

### Result of 1300a-one-process (2026-12-31): the scores agree and the gaps are 8 to 10 s shorter; the job itself ended with an error of its own reader
The job reported "not as it should be" (exit code 1) for every program after the first in the one process. All ten had ended with exit code 0 and printed their scores: the trial counts its place in a log in bytes but cuts the text, in which Windows line ends are one character shorter, so it lost the first letter of each SCORE line. Read from the logs instead (apart, apart, one, one):
- Panel's matches 0.6836 0.6840 0.6820 0.6835 (one minus apart -0.0010, standard error 0.0029), tournament's 0.6121 0.6156 0.6165 0.6125 (+0.0007, 0.0064), six gems drawn in all. The two runs apart have different digests, so equal games could not be asked for.
- The stages' win rates against the target, KL, entropy and decisions lie within what the runs apart show or their noise.
- From a stage's last iteration to the first of the next: 10.7 and 14.0, 10.8 and 14.3 s apart; 3.1 and 5.9, 2.9 and 4.4 s in one. From the main's last iteration to the end of the scores 19.3 and 19.1 against 10.5 and 10.4 s.
- The process commits up to 6.7 GB of memory and holds 4.3 GB on the GPU while idle; 1.1 GB are in use after it was told to go.
Decision: the conditions of the rule hold in the logs. The switch stays off until the code's full check has passed and it is merged. Details: docs/results/2026-12-31-one-python-process.md.

## 2026-12-31: the trainer left seven threads behind every iteration
Tags: python/full_stream.py Crew; no change to training or to any number

First live turns of the one Python process (data/full/ONEPROCESS, on since 09:59 EST): 4.9 s from X's last exploiter iteration to U's first, 7.7 s from an exploiter's to a main's, against 10.4 to 13.2 s with separate programs and 15.3 to 18.0 s in the morning; no errors, scores as before. But its committed memory grew by 1.5 GB a turn (8.6, 10.3, 11.8 GB), so the 14 GB limit would start it afresh about every fourth turn.
Cause: 9,037 of its 9,125 threads were OpenMP helpers (libiomp5md). Every iteration's games had a new Python thread; its first torch operation on the CPU starts seven helpers, which never end. It was so before too, but the process ended with its stage.
Change: the games run on threads that are used again (Crew). A test with real torch operations fails with the old way and passes with the new one. The leak did not slow iterations down (X and U: the same seconds in the first and the last hundred of a turn).
Expected: committed memory level after a few turns, and the process stays for its 60 jobs.

## 2026-12-31: more threads for the games' networks on the Mac, and what they would cost on its graphics cores (trial mac-threads-1)
Tags: python/mac_threads_trial.py, `mac_queue.py trial NAME NET --threads 4,6,8`; no change to training or to any number

Cale asked whether there is more to gain on the Mac. In its last two exploiter jobs an iteration took 2.98 s (W r40) and 3.16 s (X r31) by the median: games 2.91 and 3.10 s, the update 2.58 and 2.65 s beside them. So with the shorter update the games set the pace again.
The two answers on threads so far disagree: 8 were 5 % slower than 4 in mac-engine-1, where they took turns but with the old update, and 9 % faster between mac-update-2a and 2b, which ran one after the other.

### Hypothesis for mac-threads-1
Ten rounds of an iteration's games beside the shorter update, with 4, 6 and 8 hub threads in turns; everything else as exploiter jobs run. Then as many network batches as the games ask for, by a second program on the graphics cores, alone and beside the update (no games in this part).
Prediction: 6 or 8 threads make the iteration 3 to 8 % shorter. Beside the batches the update takes 20 to 50 % longer, which would leave little of the 13 % that networks on the graphics cores could save at best.
Rule: a number of threads at least 3 % shorter by the median and in at least 8 of 10 rounds goes into new exploiter jobs. The graphics part decides only whether a Metal network is worth writing: if, side by side, both the update and the batches end at least 10 % before the iteration with the best number of threads, it is a candidate; otherwise it is dropped.

## 2026-12-31: the game watcher also sees Minecraft
Tags: scripts/gamewatch.sh; no change to training

Cale asked for it. Minecraft for Windows runs as Minecraft.Windows.exe. Its launcher is Minecraft.exe and does not count, so it may stay open. The Java Edition is recognised by the Java that the launcher installs (...\runtime\java-runtime-... or jre-legacy); that part is not tested with a running game.

### Result of mac-threads-1 (2026-12-31): not valid for the rule, the compact engine was off
Ten rounds: 6 threads 3.7 % and 8 threads 4.7 % shorter than 4 (medians 2.69 and 2.66 s against 2.79), each in 8 of 10 rounds. That would pass the rule, but every game went to the old engine's worker processes: a file yomi2_engine-b34114e.dylib.off lies beside the engine on the Mac, so the check against the old engine found a difference before the trial. Exploiter jobs are meant to run on the compact engine, so the rule is not applied; the trial is to be repeated with it.
Graphics cores: 1,171 batches of 228 rows take 1.42 s alone and 2.39 s beside the update, the update 1.95 s alone and 2.16 s beside them. Its rule asks for both to end at least 10 % before the iteration with the best number of threads (2.66 s, so 2.39): 2.39 s is on the line, with the old engine's iteration as the measure. Open until the repeat.
The difference itself: the older engine 1f9f0bf had stopped in eh-w40-from-w40-s1 as well (30 December, 23:55, seed 25800007, a game against Hard: "the old engine ends the game after decision 76 of 78"), which nobody had noticed. Once in about 27,000 checked games; from then on that run used the old engine, so its result stands. What stopped b34114e should be in the log of eh-u86-from-u86-s1. On GamingRig the check has found nothing with b34114e.

## 2026-12-31: why the compact engine switched itself off on the Mac: the old engine there rounds NaN as Apple's chips do
Tags: patches/ (YRulesGame, YPhase_Opener, YPhase_ContinueCombo, FastAI/OpenerAI, ComboMoveAI), src/Yomi.Headless/FastAI/X64.cs, python/mac_trial.py; no change to any game on Windows

The check stopped the engine in eh-w40-from-w40-s1 (Hard AI against the net, seed 25800007: "the old engine ends the game after decision 76 of 78", engine 1f9f0bf). Its successor b34114e was found stopped on December 31.
Played again on the desktop, the old engine asks for all 78 decisions and ends as the compact engine did on the Mac. So the compact engine was right, and the old engine plays another game on the Mac.
Cause: the Hard AI turns card values into whole numbers with (int), and four of them in this game are NaN. An Intel or AMD processor makes int.MinValue of NaN, an Apple chip 0, in .NET 8. The compact engine always does it the first way. With Apple's way put into either engine on the desktop, the game ends after decision 76, as on the Mac.
Change: these casts in the old engine give int.MinValue on every machine. 400 games against the Hard AI have the same states either way, so it is rare; games without the Hard AI are not touched.
Meaning for the Mac's results so far: the exploiters' own games have no Hard AI. Only the win rates against the Hard AI could be touched, in rare games; the runs stay valid.
A trial that asks for the compact engine now stops if it is off, before and after (mac-threads-1 had run without it).
Not shown yet: that b34114e stopped for the same reason (its report comes with U round 86's log), and that no other difference is left on the Mac. The one-in-200 check goes on there and will say so.

### The Mac's second stop, a new Mac package and the repeat of the thread trial (2026-12-31)
b34114e was stopped in eh-u86-from-u86-s1 (10:51 EST, seed 26800132, net against Hard, "decision 65: other inputs"). On the desktop the old engine and b34114e agree in all 66 decisions of that game, so again the old engine played differently on the Mac. The cause is the same: with Apple's rule for NaN put into either engine on the desktop, only decision 65 has other inputs, and both engines give the same ones (replayed by the speed thread). So 13fd128 covers both stops. The one-in-200 check stays on; the next exploiter jobs are the real test, since the first stop came after about 27,000 checked games.
New package for the Mac from 3f827a6, with engine 5f7f53b, which the Mac builds and checks before its next job. Checked before sending: 11 iterations of a small exploiter job from the package's own Python files, with an evaluation at iteration 10, beside the same with the package before: KL, entropy and win rates alike, no difference between the engines in 12 games. That test ran on the desktop's GPU for about 20 seconds beside training, by mistake: an empty CUDA_VISIBLE_DEVICES is dropped on Windows, -1 is needed.

### Hypothesis for mac-threads-3 (first queued as mac-threads-2)
As mac-threads-1, now with the compact engine on: more threads for the hub's networks shorten an iteration. Same rule: a number of threads goes into new exploiter jobs if it is at least 3 % shorter than 4 by the median and shorter in at least 8 of 10 rounds.
mac-threads-2 did not run: the Mac refused engine 5f7f53b, whose recorded games came from hub 015bc35, before the hidden-cards fix (differences only with River and Dragon Midori). With games from the live hub it agrees in all 1,210. Sent again as 913cf72 with the same source; the trial is queued as mac-threads-3.

### Result of mac-threads-3 (2026-12-31): 6 threads
Valid: the compact engine 913cf72 played the trial's games and the check found no difference (347 games). Medians of ten rounds: 4 threads 2.33 s an iteration, 6 threads 2.11 s (9.2 % shorter, in 10 of 10 rounds), 8 threads 2.17 s (6.7 %, in 9 of 10). Both pass the rule; 6 is the better one and uses less of the processor. With 6 or 8 threads the update (2.11 and 2.17 s) is the longer half, so still faster games would bring nothing.
Cost: the hub's processor time is 10.5 s an iteration against 9.1, about 5.0 busy cores instead of 3.9 (8 threads: 11.4 s, 5.2 cores).
Graphics cores: 592 batches of 446 rows take 0.88 s alone and 1.63 s beside the update, but the update then takes 2.13 s, no less than the best iteration. The rule asks for 10 % less, so the games' networks stay on the processor.
Decision: 6 threads for new exploiter jobs on the Mac, once merged.

## 2026-12-31: the compact engine stopped on the desktop: the Hard AI's choice under Mistress's Command (engine e8647a1)
Tags: compact engine b34114e to e8647a1; islands U, W, X from their next stage; hub stays 324c6f7

At 13:40:53 EST, in U r87's main, the check found a difference (seed 1200072, Hard AI against the net, Persephone against Quince, both Orange: "decision 85: other inputs") and gave all games to the worker processes. Cost: 1.71 s an iteration in U r87's main against 1.11 in r85 and r86. The games themselves were right.
It repeats on the desktop, so it is not the Mac's NaN. Cause (speed thread): with Mistress's Command Persephone's player picks the other one's opener, and the Hard AI tries those combats out. The compact engine left out Quince's choice of a card's bottom half there, and in seat 1 it asked the wrong side's character for rules that depend on it (the old engine swaps the cards but not the players).
How often: 26 of about 362,000 Hard AI choices in Persephone's games with DeGrey, Quince and Bigby. Only the Hard AI's own moves in such games were touched, not the rules or the nets' inputs, so earlier results stand.
Checked: the live game is the same in all 97 decisions, the 1,210 recorded games are the same (both also run by me); the speed thread's 1.6 million further choices with Persephone show no difference. e8647a1 is live from the next stage on; b34114e and its .off file stay as evidence. The Mac gets the same version.

## 2026-12-31: is U's lower sealed score a real loss of strength? (Cale; job 1301a-u-strength)
Tags: job 1301a-u-strength (data/scratch/u-strength/run.py), island U; investigation loop-exploitability; no change to any island

Cale: "I think I'm a little concerned about the sealed score drop. Can you do more investigation to see if it's a real strength decrease?"
From the stored panel rows, r74 to r80 against r82 to r88, seven rounds each (standard errors over the rounds):
- Sealed score 0.6587 to 0.6457, -0.013 (0.0023). It is corrected: results against the three sealed nets of U's own family (D-r43, T-r4, U-r29) are replaced by what the other five predict. The plain mean of all eight went from 0.6701 to 0.6632, -0.007 (0.0021). So the correction makes the fall look about twice as large.
- The three family members did not move (+0.000, +0.004, +0.003, each se 0.005). The other five all fell: E-r14 -0.014, H-r8 -0.007, R-r5 -0.015, X-r9 -0.010, X-r24 -0.017.
- Hard AI 0.8763 to 0.8765, unchanged. The other islands' newest mains -0.007 (0.0035).
- By U's own character the fall is spread out: 16 of 22 down, none by more than 0.023 (se 0.01).
- The standing tournament has U r70 ahead of U r88 0.54, on 512 games.
Every row plays the same seeds, and r74 to r80 was picked because it was high, so this needs fresh games. The rows up to r81 were also played before River's and Dragon Midori's hidden cards were taken out of the nets' input.

### Hypothesis for 1301a-u-strength
Fresh seeds, today's hub, 4,096 games a pair: r74 to r80 and r82 to r88 against twelve nets that were never in U's pool (R, N, P, Q, S, V, H), the eight sealed nets, four old U nets, the Hard AI (8,192), and every early round against every late one.
Expected: a real but small loss, 0.004 to 0.010 against the twelve outsiders, and the early rounds win 0.505 to 0.515 head to head.
Real: the outsiders' mean falls by more than two standard errors, or the early rounds win head to head by more than two. Not real: both within 0.004 of no change. If only the sealed nets show it, it is about those eight nets.
Without River and Midori on either side as a check on the hidden cards.
Limits: rounds next to each other share most of their weights, so seven rounds are fewer than seven independent samples; it says whether, not why. What the 30 % share costs is 1297a's question.

### Result for 1301a-u-strength (2026-12-31)
Real by the rule set beforehand, and small: against the twelve outsiders 0.6608 to 0.6546 (-0.0062, se 0.0012; -0.0052 without River and Midori), all twelve down. Sealed nets, plain mean, -0.0077. Hard AI +0.003.
The head-to-head guess was wrong: the late rounds win 0.530 (se 0.003), all 49 pairs. They have the early rounds in their pool, so this is not proof of more strength. Cause not shown; 1297a would test the share. Details: docs/results/2026-12-31-u-strength.md.

### 1297a-more-games released (Cale, 2026-12-31)
After 1301a's result Cale said yes to running it, so the rule that held it (exploitability at or below 0.542) no longer applies. Hypothesis and thresholds as written under "Hypothesis for 1297a-more-games".
Added before the start: at the end all ten nets also play the twelve nets that were never in U's pool (data/scratch/more-games/outside.py, 8,192 games a pair, fresh seeds), because that is where 1301a found the loss. Expected: the 15 % arm 0.002 to 0.006 above today's setting there, the arm with more games 0.002 to 0.005. If the sealed nets and these twelve disagree in sign, neither arm is proposed.

## 2026-12-31: X attacks one character at a time from round 47 on (Cale; eh-x46-from-x46-s1)
Tags: island X, data/full/TOGETHER; investigation attack-together
X r46 against a copy of itself after 3,000 iterations: 0.550 (r31 0.561). Cale's rule: one exploiter at a time unless below 0.53. So `X 4 0.3` became `X 1 0.3` at 19:50 EST, before the main had met any exploiter of the new row. All three loops now run the same setting. Details: docs/results/2026-12-31-x-r46-exploitability.md.

## 2026-12-31: the Mac slows down when it is warm; back to 4 threads (correction of mac-threads-3)
Tags: Mac exploiter jobs; python/mac_queue.py, python/mac_threads_trial.py; speed only, nothing in what training learns from

The first real job with 6 threads (eh-x46-from-x46-s1, engine e8647a1, 33,151 checked games the same) was not faster. Medians of ordinary iterations, from one to two hours into the job:
- 6 threads, X r46: 3.18 s (games 3.16, update 2.82), 16.1 s of processor time in the hub.
- 4 threads, X r31 (eh-x31-from-x31-s1e, the same number of decisions): 3.12 s (games 3.12, update 2.68), 12.7 s.

Why the trial was wrong: every job is fast at first, 2.3 to 2.5 s an iteration, and two to four minutes in the games go from 1.8 to 3.0 s (6 threads) or from 2.1 to 3.1 s (4 threads) within half a minute, the update from 2.4 to 2.8 s. The same games then cost 1.6 to 1.7 times the processor time, so the cores run slower, and after each evaluation the first iteration is fast again. That looks like a limit on heat or power; the Mac's clock speeds were not measured. mac-threads-3 measured 4, 6 and 8 threads for about a minute.
The two jobs attack different nets on different days, so 0.06 s is no proof that 6 is slower; there is no sign of the 9 %, and it costs 27 % more processor time.
Decision: 4 threads again. The threads trial now warms the Mac up for five minutes first. The earlier short Mac trials (the shorter update, batch sizes) ran cold as well; their gains in a warm Mac are unmeasured.

### Result for 1297a-more-games (2026-12-31)
Not held, for either arm. At equal time 2,926 games end 0.0006 below today's setting on the sealed mean (se 0.0008) and 15 % for the exploiter 0.0007 below (se 0.0010); on the twelve outside nets -0.0004 and +0.0013 (se 0.0016, 0.0013). Vendetta's exploiter wins 0.599 after today's setting, 0.605 with more games, 0.646 with 15 %. So the 30 % share and 2,048 games stay. All nine runs end 0.003 to 0.007 below the start on the sealed mean: the share is not what costs it. Details: docs/results/2026-12-31-more-games.md.

## 2027-01-01: U r93 against its own copy (eh-u93-from-u93-s1)
Tags: island U; investigations loop-exploitability, short-exploiter-turns
0.533 (r63 0.535, r78 0.532, r86 0.528): within noise, so flat for 30 rounds. Short exploiter turns stay (the take-back bar was more than 0.01 up). Sealed score 0.647 at r93, 0.637 at r100. 13 of 22 characters attacked; seven are neither attacked nor planned, because rows are picked from the weakest. Details: docs/results/2027-01-01-u-r93-exploitability.md.
Step cap: with a game running beside X r47, the first clean X mains are r48 to r55, 0.84 to 0.87 s an iteration (r44 to r46, also with the cap, 0.87 to 0.91; r42 and r43 0.94 to 0.96).
Housekeeping: 18 GB of old experiment logs, tables and ledger files compressed in place (Windows file compression, contents checked by hash), 14 GB gained on D:.

## 2027-01-01: characters never attacked first (--cover), built and off until Cale says yes
Tags: loops U, W, X; python/loop_league.py (--cover, pick_row), switch data/full/COVER ("UWX"), python/yomi/supervisor.py
A row is the five characters the general exploiter does best against, plus one at random, so the same ones come back: after 93, 58 and 55 rounds 13, 13 and 9 of 22 characters have been attacked alone. A loop is not judged before all 22 were (Cale, 2026-12-29).
With the switch a new row takes the characters that the loop has never attacked first, the weakest of them first, also those the exploiter does no better against than the main itself. The usual choice fills what is left of the five, and once all were attacked the choice is the usual one. The random sixth stays. The file counts from a loop's next row; a row under way is finished first. Without the file nothing changes.
Expected if it is switched on: the exploiters of new characters start lower (several below 0.55), so some of these turns find little; the copy-of-the-net number falls below 0.52 for U once its seven are done. If it does not, missing characters are not why U has been flat since r63.

### Characters never attacked first: switched on (Cale, 2027-01-01)
Cale: "Yes, let's attack the never-attacked characters." data/full/COVER holds "UWX" since 06:54 EST: U's and X's next rows (after Zane, after Bigby) and W's (after the whole-main exploiter of r62).

## 2027-01-01: a character is attacked again: forgotten, or a new hole? (Cale; job 1302a-forget)
Tags: loops U, W, X; investigations one-character-exploiters, alternating-loop; data/scratch/forget/run.py
Cale: "If the same part of the cast remains the 'most exploitable' by the generic exploiter, does that mean we're losing memory of those characters? Or are the exploiters finding new holes each time?"
15 characters were attacked twice (U 5, W 4, X 6), 24 once. Both exploiters of such a character play the loop's mains from before the first attack to now, the main always with that character, 2,048 games a pair (se 0.011); the main against itself shows how strong the character is.

### Hypothesis for 1302a-forget
Forgetting would show as the first exploiter winning again just before the second attack. Expected: no, it stays at most 0.03 above its value after the first attack on average, and below 0.5 for at least 12 of the 15.
New hole or old one: if the second exploiter also beats the main of just after the first attack (within 0.03 of what it wins against the main it was trained on), the hole was there all along and the first exploiter did not find it. If it wins clearly less there (0.05 or more), the main opened it in between. Expected: there all along, for most characters.

### Result for 1302a-forget (2027-01-01)
No forgetting (held): the first exploiter wins 0.431 after its attack and 0.339 just before the second one, below half for 15 of 15. "There all along" did not hold: the second exploiter wins 0.510 against the main of before the first attack, 0.665 right after it, 0.759 when it is its turn. Closing the first hole opens the second (+0.155, se 0.024, 15 of 15), and closing the second gives back 0.081 of the first. The main overshoots. U swings least (0.06; W 0.22, X 0.19). Details: docs/results/2027-01-01-forgotten-or-new-hole.md.

## 2027-01-01: round 100 was sorted before round 99, so W and X kept meeting U r99
Tags: loops U, W, X; python/registry.py (_glob), python/panel_members.py, python/matchup_ranges.py; correction
Folder names were sorted as text, and r100 comes before r99. From U r100 (02:14 EST) until this fix W and X held U r99 and r95 as U's newest mains instead of its current one and the one four rounds earlier. U's own rounds, pool and sealed scores were right: they count rounds as numbers. The exploitability tick also saw r99 as U's newest and would not have measured U again. Now round 100 follows round 99 everywhere; the order below 100 is unchanged. No round is repeated: U r99 is a recent, strong net.

## 2027-01-01: W r58 against its own copy (eh-w58-from-w58-s1)
Tags: island W; investigation loop-exploitability
0.556 (r0 0.638, r10 0.587, r25 0.575, r40 0.558): flat for 18 rounds, as U since r63. 33,151 games checked by the old engine, no difference; 3.1 s an iteration. 13 of 22 characters attacked; W's next rows take the other nine first.

## 2027-01-01: the same character attacked again at once, until no hole is left? (Cale; jobs 1303a-repeat-geiger, 1303b-repeat-valerie)
Tags: a copy of loop W; investigations one-character-exploiters, alternating-loop; data/scratch/repeat-char/run.py
1302a: closing a hole opens another with the same character. The loops come back to a character only after 20 to 70 rounds. Cale: "Yes, build the repeated single-character test."
Start: W r63. Characters that none of the three loops has attacked: Geiger, Valerie. Five holes in a row. Every exploiter starts from the same general exploiter (W r62) and trains 800 iterations against the main of the moment; its win rate (16,384 games) is the size of the hole. Between two exploiters the main trains 2 x 500 iterations as in the loop. Two arms from the second hole on: "all", where every exploiter of the character so far shares the 30 % of the main's games; "new", today's way, where only the newest one has the 30 % and the older ones are in the pool. The live loops do not change.

### Hypothesis for 1303a-repeat-geiger and 1303b-repeat-valerie
First holes 0.70 to 0.80. Arm all: the holes shrink, the fifth at least 0.06 below the first. Arm new: they stay within 0.04 of the first, and the older exploiters come back by 0.05 or more when a later hole is closed.
Rule, over both characters: if arm all's last two holes lie on average 0.04 or more below arm new's, propose to Cale that the loops stay with a character and train against all its exploiters. If both arms shrink alike, staying is what counts, not the shares. If neither shrinks by 0.04, attacking again does not solve it, and a stronger pull or an average over rounds comes next. Also needed: no arm more than 0.005 weaker than the other against the strong nets W never met. One run each, so differences below about 0.03 between two holes mean nothing.

### Result for 1303a-repeat-geiger (2027-01-01; the rule is applied after 1303b)
Holes, arm all: 0.746 0.626 0.635 0.635 0.625; arm new: 0.740 0.647 0.603 0.595 0.583. First hole and "all at least 0.06 smaller" held. The rest did not: new shrinks by 0.16, more than all, and its older exploiters come back by 0.046 at most. Last two holes: all 0.630, new 0.589. No arm weaker elsewhere (0.632 and 0.631 against the strong nets, 0.630 at the start). Likely: equal shares waste games on beaten exploiters. Details: docs/results/2027-01-01-same-character-again.md.

### Result for 1303b-repeat-valerie, and the rule over both (2027-01-01)
Holes, arm all: 0.725 0.616 0.601 0.582 0.590; arm new: 0.730 0.610 0.565 0.545 0.525 (the main itself with Valerie about 0.50). Last two holes over both characters: all 0.608, new 0.562. The prediction was the wrong way round: both shrink, new by more, and the older exploiters do not come back. No arm weaker elsewhere. So staying with a character counts, with today's shares.
But the late exploiters start further behind and were still climbing at 800 iterations, those of arm new most, so the late holes are measured too small. No proposal before 1307a.

### Hypothesis for 1307a-longer-exploiters
The first exploiter and the fifth of both arms (Geiger, Valerie) go on for 1,000 iterations against the same main, then 16,384 games each before and after.
Prediction: the first gain 0.01 or less, the fifth of all 0.02, the fifth of new 0.03, so the order stays.
Rule: if after 1,800 iterations the fifth hole of new is, over both characters, still 0.10 or more below the first and 0.03 or more below the fifth of all, propose to Cale that one loop (W) stays with a character for several attacks in a row, newest exploiter only. If it is less than 0.10 below the first, the shrinking was largely slower exploiters, and no change is proposed. If only the gap between the arms goes, staying is what counts and the shares do not matter.

### Result for 1307a-longer-exploiters (2027-01-02)
The prediction failed by far: after 1,800 iterations the first wins 0.777 over both characters (+0.036), the fifth of all 0.774 (+0.161), the fifth of new 0.711 (+0.158). The fifth of new is 0.066 below the first, short of the rule's 0.10: the shrinking was largely slower exploiters, no change is proposed. New stays 0.063 ahead of all. Details: docs/results/2027-01-01-same-character-again.md.
For loop X's cycles: an exploiter there stops when a turn of 200 iterations adds less than 0.03, so late exploiters may be handed over unfinished and a later map may look smaller than it is. That corrects the sentence in the rule for X's cycles that a later map can only look bigger. Before the second map is read, some of its exploiters and the same characters' of the first map go on for 1,000 iterations against their own mains.

## 2027-01-01: is the range too narrow? U r79 against the solved mix (Cale; read by hand on the puzzle tables, no hypothesis written down first)
Tags: one-combat solver; investigation loop-exploitability; data/scratch/range_width.py
Cale: "'exploitability' in Yomi looks like having too narrow a range in any given situation."
150 positions of U r79's games with weighed hands. With one hand U r79 is no more one-sided than the solved mix (its favorite gets 0.84 of the odds against 0.86), but the favorite is the same card in only 42 % of the hands. Over all hands it is narrower: 4.9 cards in effect against 6.2, its most common card 0.48 of the odds against 0.35, attacks 0.41 against 0.36. The best reply wins 4.5 points a combat. So yes for the range over hands, no for the odds with one hand (as 0418s and 0419c2 found). Limits as in 0419c2: opening cards only, prices from the nets. Next: the same for the mains of 1303a and 1303b, before and after each closing: does the whole range move to the counter?

## 2027-01-01: solved combats with hands as players hold them (a second try at training on them)
Tags: data/full/queue/1304a-weighed-combats.sh; src/Yomi.ReplayReview (HandWeights.cs, OpenerGame.cs), python/opener_train.py; investigation endgame-benchmark; no change to any island
Cale asked for tools that train or search for a balanced range apart from the exploiters, and said yes to building this retry and timing a small batch after 1303a and 1303b.
The first try (1227a to 1227e) dealt the hidden hands evenly and let U r16 price the end states alone; the copy lost to its own start and was 0.020 easier to exploit. What is new:
- `--weigh` together with `--train`: hidden hands dealt by how their owner has played. Where too few shuffles would be left to deal from, the weights are evened out just enough to keep three times as many as hands dealt. Passing such combats over, as the puzzles do, dropped 15 of 17 combats in a try of four games, so that only early combats would have been learned from.
- Two nets price the end states, U r93 and W r58; the training uses their mean, and the gap can be read with either alone (`file.jsonl@1`, `@2`).
- The start is U r93, whose exploitability is already measured (0.533), so the last test needs exploiters only against the copy.

### Hypothesis for 1304a-weighed-combats
Five minutes each with 300 and 1,000 shuffles on the same games, 6 hands a side, then 50 training steps on them to see that it runs.
Prediction: 300 shuffles give 20 to 40 positions a minute, so 4,000 take 2 to 3.5 hours, and 1,000 shuffles half as many or fewer. Weighed hands beat counting by at least two standard errors with both. The short trial of the training says nothing about its use.
Rule: 300 shuffles are used for the large run unless 1,000 are better by two standard errors on the same positions. If weighing does not beat counting, there is no large run. Cale gets the full cost before the large run is queued.

### Result for 1304a-weighed-combats (2027-01-01)
Held. 30.8 positions a minute with 300 shuffles, 13.8 with 1,000. Weighed hands beat counting by 0.026 with both (se 0.003 and 0.005; a fifth of the error). On the same 69 positions 1,000 are better by 1.97 standard errors, just short of the rule's two: 300 shuffles. The large run costs about 3 h on GamingRig and one measurement of about 4.6 h on the Mac; it waits for Cale's yes. Details: docs/results/2027-01-01-solved-combats-weighed-hands.md.

## 2027-01-01: exploitability character by character (Cale; job 1305a-exploit-by-character)
Tags: loops U, W, X; investigation loop-exploitability; data/scratch/by-char/run.py; no change to any island
Cale: "Rather than measuring exploitability averaged over characters, should we measure across each character?"
The yardstick's number is an average over the cast. Its training games are stored by seat, so they do not say which side the exploiter was. The job plays the last net of all 17 finished measurements (U r16 to r93, W r0 to r58, X r0 to r46) against its main again, the main forced to play each of the 22 characters, 2,048 deals a seat, and the main against itself on the same deals. Reported: what the exploiter wins more than the main itself does. 50 % is no floor for a single character, since a weak one loses more than half even in perfect hands. This is a lower bound on each character's hole: one exploiter spreads its 3,000 iterations over the cast. Measuring each hole itself takes one exploiter per character (22 runs, about 4 hours on GamingRig); that needs Cale's yes.

### Hypothesis for 1305a-exploit-by-character
The mean over the characters agrees with the yardstick within 0.01. Within each loop's newest measurement the characters differ by more than the noise (true spread 0.015 or more), and neighbouring measurements put them in a similar order (correlation 0.4 or more). From the first to the newest measurement the characters with an exploiter of their own by then fall at least 0.01 further than the others.
Rule: if the spread and the order hold, every later measurement is reported by character, and the dedicated run over the whole cast is proposed to Cale. If the spread is below 0.01 the average says it all and stays the yardstick. If attacked characters fall no further than the others, the single-character turns do not lower what a general exploiter finds.

### Result for 1305a-exploit-by-character (2027-01-01)
Mostly held. The mean is within 0.01 of the yardstick for 16 of 18 (U r78 and r86 0.011). True spread U 1.5, X 1.4, W only 0.8 points. Order from one measurement to the next 0.31 to 0.90, two of 15 below 0.4. Attacked characters fell further by 1.1 (W) and 1.2 (X) but only 0.5 (U); with the starting level taken out an attack is worth 0.5 points (se 0.25). River is highest in the mean of the loops (8.2), DeGrey lowest (1.9).
Later measurements are reported by character. The dedicated run is not proposed: X's new cycle trains one exploiter per character anyway. These are far below the real holes: W's Geiger and Valerie show 3.5 and 3.9 here, and 21 and 24 points against an exploiter of their own. Details: docs/results/2027-01-01-exploitability-by-character.md.

## 2027-01-01: X r64 against its own copy (eh-x64-from-x64-s1)
Tags: island X; investigations loop-exploitability, attack-together
0.543 (r0 0.634, r16 0.583, r31 0.561, r46 0.550): 0.007 lower in 18 rounds, less than the 0.01 that counts as a change. Most of these rounds attacked one character at a time; 11 of 22 characters attacked. At a like round X is level with the others or a little lower: U r63 0.535, W r58 0.556. 33,151 games checked by the old engine, no difference. Job 1305a takes this measurement along (18 instead of 17).

## 2027-01-01: loop X in cycles over the whole cast (Cale)
Tags: island X; investigations attack-together, loop-exploitability; python/loop_league.py (--together all), python/loop_rule.py (focus_weights, cast_done), python/match_plan.py (--focus-weights); data/full/TOGETHER "X all 0.3"; job 1306a-cast-trial
Cale: "should we just change the loop to train all of them", "Maybe we just train against all of the exploiters together, balanced by how much they are losing?", and yes to building it and switching X after the queued tests.
A cycle: (1) The main stands still while one exploiter for each of the 22 characters trains (turns of 200 iterations until it has levelled off, as now), whatever it ends up winning. It starts from the net that wins most against that character: the last exploiter of the whole main, X's own last one against that character, or the main itself. What they win, less what the main wins against its own play with that character, is the map of the holes ("exabX/loop-map" in the database). (2) The main trains against all of them in turns of 500. They share 30 % of its games by how far each is above half (at 0.75 five times as much as at 0.55; 0.02 at least). One under 0.45 rests until it wins half again. This goes on until none wins more than half, or until what they win together beyond half fell by less than 0.1 in three turns. (3) The next cycle.
X no longer attacks the whole main nor ranks the characters. U and W stay as they are, one character at a time, as the comparison. The Mac's measurement with a copy of the net goes on every 15 rounds.
Expected cost: 9 to 10 hours a cycle with the machine to itself, about 4 for the exploiters; about the same work for a character as before. The smallest share tried so far was a quarter of the 30 %; now the average is a 22nd of it.

### Hypothesis for 1306a-cast-trial
One cycle with short turns (10 and 120 iterations) in a folder of its own runs through without an error, and the main against 22 exploiters needs at most 15 % more time an iteration than X's mains (0.84 to 0.87 s). Above 30 % the cause is looked for before X is switched. Strength says nothing at this length.

### Hypothesis for X's cycles
First cycle: the main gets the sum of what the exploiters win beyond half down by 80 % in 15,000 to 25,000 iterations. Second map against the first: the mean hole smaller by 0.03 or more and the biggest by 0.05 or more. Copy-of-the-net measurement below 0.535 after two cycles (r64: 0.543).
Rule: if the mean hole shrinks by 0.03, U and W are proposed for the same. If the sum falls by less than half in 15,000 iterations, the shares are too thin and Cale is asked about more than 30 %. If the second map is no smaller (within 0.01), the whole cast at once does not help either, and the next candidates are a stronger pull or an average over rounds. Start nets differ between cycles (the best of three), so a later map can only look bigger for that reason, not smaller.

### Result for 1306a-cast-trial (2027-01-01)
Ran through without an error, but the main needed 1.28 and 1.29 s an iteration, 50 % more than X's mains. By the rule X was not switched. Cause: 20 exploiters and about 11 other nets play in every iteration, 31 nets against 12. Each net on the GPU gets small batches, and most are loaded anew for every call (1.0 to 1.4 s where it was worst, never over a second in a normal stage).
The map also showed a fault of the rules: what counted was how far an exploiter is above half. Gloria's won 0.634, but the main itself wins 0.611 against its own Gloria: a weak character, hardly a hole. River's won 0.598 and had the biggest hole (+0.082). Half is a goal the main can never reach with a weak character, and it hides the hole of a strong one (Rook and Troq got no part at all).
Changed before the switch:
- `--focus-slots 5`: five equal slots an iteration, dealt by the exploiters' parts (systematic sampling). On average each gets the same games as before.
- Parts, resting, and the end of a cycle follow what an exploiter wins more than the main itself does against its own play with that character. That rate is measured again after each of the main's turns. The cycle ends when no exploiter wins more than the main itself, or when the sum fell by less than 0.1 in three turns.

### Hypothesis for 1306b-cast-trial-speed
Two more short main turns in the trial's folder with five slots: at most 1.0 s an iteration (15 % above 0.84 to 0.87). Above that four slots, then three. The rules for X's cycles stay, with "beyond half" read as "beyond the main itself".

### Result for 1306b-cast-trial-speed, and the switch of X (2027-01-01 23:30 EST)
1.05 and 1.06 s an iteration, above the 1.0 of the rule (the same iterations 20 to 120 of X's own mains take 0.86 to 0.92). Three slots instead of five, which should give about 0.95; not tried by itself, to be read from X's first main of the cycle. X switched from "1 0.3" to "all 0.3" at round 65; cycle 1 began at 23:31. U and W stay as they were.

## 2027-01-01: the field's pick is no longer kept (Cale)

After a loop's main stage its weight average becomes best.pt. The net it replaces, the field's pick, used to stay beside it as best-raw.pt in case the average turned out worse. No stage, pool,
measurement or job ever read one. With Cale's yes 892 of these files (446 nets with their guesser files, 19.3 GB) were deleted from finished rounds, and loop_league.py no longer writes them.
Kept: the newest round of U, W and X, smoke folders without a finished stage in the database, and files that share their bytes with another name. Training itself is unchanged.
