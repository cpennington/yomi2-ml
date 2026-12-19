# Stage 2: mini-game, exact CFR+ and exploitability

`src/Yomi.Mini` is a stand-alone reduced game with an exact solver. It is the answer key that later
agents (neural blueprint, belief model, decision-time search) are graded against: their policies are
exported as policy files and scored here by exact best response.

It does **not** call the game's rules DLL. Card stats (type, speed, damage, block damage, high/low,
Normal combo property) come from `dumps/cards.csv`, but combat is a simplified rule set written
from `YPhase_CombatReveal.ResolveCombat`. Its values describe the mini-game, not real Yomi 2
matchups. Its job is to test algorithms where the exact answer is known.

## Rules

- Each player has a small deck of named cards, e.g. Grave's `A,C,E,T,L,H,G` (A/C/E normals, T throw,
  L/H low/high block, G dodge), optionally with copies (`Tx2`). Life is shared, default 12.
- Deal `--hand` cards to each player (one chance outcome per multiset). After every combat each player
  draws `--draw` cards. Hands and deck order are hidden. Played cards are public.
- Each turn both players pick a card face down (P0 first, then P1 without seeing it), then reveal.
  The active player alternates, starting with P0, and wins speed ties.
- Combat:
  - Attack vs attack and throw vs throw: the faster card hits; on a speed tie the active player hits.
  - Attack beats throw. Throw beats block and dodge.
  - A block stops an attack, except a high attack through a low block or a low attack through a
    high block. Chip damage is the attack's block damage (0 for normals).
  - A dodge beats an attack: the dodger wins the combat but deals no damage.
  - Defence vs defence does nothing. A player with an empty hand passes and is hit by any attack or throw.
- The combat winner may add up to `--combo` Normal attacks from hand, each dealing its damage.
- A player at 0 life loses. If both hands are empty, or after `--maxturns` combats, higher life wins.
  Payoff to P0 is +1 / 0 / -1.

Left out for now: supers, specials (X/Y/Z), gems, abilities, the main phase (exchange, power up),
knockdown and edge, pumps, combo points and linkers/enders, `LosesToThrows` and armor, projectiles,
and the reward a block or dodge earns in the real game (`--blockdraws` is a stand-in: a successful
block draws a card). The plan is to add these one at a time and track how much each changes the value.

## Solver

- Explicit game tree. Info-set key = player | own private history (dealt multiset, draws) | public
  history (reveals, combo cards). `size` and `selftest` check perfect recall.
- CFR+ with alternating updates, regret floor at zero, linear averaging (`--vanilla` for plain CFR).
- Exact best response per player against a fixed strategy. Exploitability = NashConv / 2, payoff
  range 2. The 1% gate in the design doc is exploitability < 0.02.
- `selftest` checks: a 3×3 matrix game against fictitious play, best response to uniform against hand
  values, chance probabilities, perfect recall, CFR+ convergence with hidden hands and draws, and that
  each best-response value is achieved by its own policy.

Bug found and fixed while building it: the average strategy summed `piI * sigma` at every visited node
of an info set, while zero-probability opponent branches were pruned. That made an info set's weight
change from one iteration to the next, so the average was not the true average of the iterates. On
games with draws, CFR stalled at about 2% exploitability while every local regret was near zero.
The tree walk now visits a zero-probability opponent branch whenever the updating player can still
reach it.

## Commands

```
Yomi.Mini size     --deck0 A,C,E,T,L,H,G --hand 4               # tree size, perfect-recall check
Yomi.Mini combat   --deck0 A,C,E,T,L,H,G                        # opener-vs-opener table
Yomi.Mini solve    --deck0 A,C,E,T,L,H,G --hand 4 --iters 2000 --target 0.0005 --out data/mini/<name>
Yomi.Mini eval     --deck0 A,C,E,T,L,H,G --hand 4 --policy <file> [--ref data/mini/<name>/policy.tsv]
Yomi.Mini selftest
```
Game options: `--c0/--c1` character, `--deck0/--deck1`, `--life`, `--hand`, `--draw`, `--combo`,
`--maxturns`, `--blockdraws`. `--deck1` defaults to `--deck0` and `--c1` to `--c0`.

Policy file (`policy.tsv`, written by `solve`, read by `eval`): one line per info set,
`key<TAB>actions<TAB>probabilities`, with comma-separated actions and probabilities. Info sets a file
leaves out are played uniformly. This is the interface for grading learned agents.

## Results (2026-12-02, one thread)

| Variant | Nodes | Info sets | Iterations | Time | Value to P0 | Exploitability | Uniform random |
|---|---|---|---|---|---|---|---|
| v0: Grave mirror, `A,C,E,T,L,H,G`, hand 3, no draw, combo 1 | 124k | 6.6k | 500 | 1 s | +0.039 | 1.1e-4 | 0.221 |
| v1: as v0, hand 4 | 2.16M | 167k | 400 | 16 s | +0.029 | 4.2e-4 | 0.323 |
| v2: Grave mirror, `A,C,T,H,G`, hand 3, draw 1, combo 1 | 3.71M | 238k | 1,400 | 54 s | +0.041 | 4.7e-4 | 0.576 |

All are far inside the 1% gate (0.02). The positive values are the first player's advantage
(winning speed ties on odd turns). Grave vs Jaina gives exactly the v1 value: their normals,
throw, blocks and dodge have identical stats, so asymmetric matchups need specials or other
characters' cards. A 7-card deck with a draw every turn exceeds the 60M-node cap; growing the game
past about 10M nodes will need Monte Carlo CFR or a more compact tree.

## Stage 4a: warm-start network (`python/mini_supervised.py`)

`Yomi.Mini export --policy <policy.tsv> --out <dir>` writes every info set as numpy arrays: 98 features
of what the acting player sees (`Features.Names`: own hand/deck/discards, opponent discards and unseen
cards, last reveal, life, hand and deck sizes, active player, turn, combo state), the legal-action mask
over 13 actions (12 card ids plus `-`), the CFR+ policy, and the info set's value under it.
`selftest` checks that every node of an info set gives the same features.

`mini_supervised.py` trains an MLP (3 hidden layers, masked policy head, tanh value head) to imitate the
CFR+ policy, writes the network's policy for every info set, and grades it with `Yomi.Mini eval`.

First results on v1 (Grave mirror, hand 4; 167k info sets, 10% held out; CPU, 2026-12-02):

| Run | Epochs | Hidden | Loss weighting | Holdout KL | Exploitability |
|---|---|---|---|---|---|
| uniform random | | | | | 0.323 |
| net | 20 | 256 | uniform | 0.088 | 0.143 |
| net | 60 | 512 | uniform | 0.106 | 0.116 |
| net | 60 | 512 | half reach-weighted | 0.105 | 0.084 |
| CFR+ (target) | | | | | 0.0004 |

Imitating the equilibrium closely is not enough to be hard to exploit: a 4% exploitable policy has
holdout KL of 0.1, and the larger net overfits (train KL 0.04). This is the expected gap the
self-play and search stages have to close, and it is now measurable exactly.


## Feature fixes (2026-12-03)

The first feature set aliased info sets: 167k info sets of v1 mapped to only 98k distinct feature
vectors, because it held only the current state, not the order of plays. Two changes:
- **Per-turn history** for the first 8 turns: both reveals, combo cards, own draws, and whether I
  declined a combo (602 features in all).
- **Declining a combo is now private.** The public history used to record "declined", which told the
  opponent the winner had held a Normal attack. Only the decliner's own history keeps it now. This changes
  the game slightly, so v0-v2 were re-solved (`data/mini/v0`, `v1`, `v2`; same exploitability range).

Features are now one-to-one with info sets on v0, v1 and v2. Warm start on v1 improves from 4.2% to 2.4%
of the payoff range (exploitability 0.084 to 0.047).

## Stage 4b: regularized self-play (`python/mini_selfplay.py`)

`Yomi.Mini export` also writes the game tree (`tree_*.npy`) and each info set's action order
(`actmap.npy`). Self-play samples games by walking that tree with vectorized numpy, so the simulator is
the C# game exactly and nothing is ported. One network plays both seats. The update is a simple version
of the Ataraxos / magnetic mirror descent recipe: a PPO-clipped policy gradient (the pull toward the
previous policy), plus alpha * KL(pi || magnet), with the magnet reset to the current network every N
iterations, and a value-head baseline. Every evaluation grades the last iterate and the sequence-form
average of the evaluated snapshots (own-reach weighted, like CFR's average) by exact best response.

v0 results (Grave mirror, hand 3; 5,761 info sets; RTX 5070; exploitability, uniform random 0.218,
1% gate 0.02):

| Run | Settings | Time | Last iterate | Average |
|---|---|---|---|---|
| first try | 4k games/iter, lr 3e-4, alpha 0.05, magnet every 20 | 45 s | 0.106 best, drifting up | 0.071 |
| tuned, cold start | 16k games/iter, lr 3e-4, alpha 0.1, magnet every 100, 1,000 iters | 180 s | 0.034 best (0.042 at end) | **0.030**, still falling |
| tuned, warm start | same, from the supervised net (0.058) | 177 s | 0.046 best | **0.027**, still falling |

Self-play runs at about 300k decisions/s including training. Small batches and a magnet that moves too
often make the last iterate cycle. The average policy is the more reliable output, as with CFR. Neither
run has reached the 1% gate yet. Longer runs, annealing alpha, and the larger v1 come next.

## Where the time goes, and the plan for the full game

Only the network needs PyTorch. On the mini-game, Python is fast enough because the tree is enumerated and
walked with numpy. On the full game:
- The rules DLL runs headless at about 8k decisions/s per process (about 128k/s on 16 processes with
  random play; 20k/s with the built-in AI deciding).
- The JSON-lines bridge to Python (`serve`) manages about 1.3k steps/s, so it would be the bottleneck.
  Self-play and search should run in .NET worker processes, which send positions to the network in large
  batches (ONNX Runtime in .NET, or a shared-memory batch to a PyTorch server) instead of one JSON
  round trip per step.
- A rules rewrite is only worth it if profiling shows the DLL is the limit and the time saved over the
  rest of the project exceeds the time to build it.


## Stage 4c: toward the 1% gate (2026-12-03)

- **The network can represent the answer.** Fitting the v0 CFR+ policy with no holdout (400 epochs) gives
  exploitability 0.00016 (0.008%). So self-play is limited by gradient noise and regularization, not
  by network size.
- **Annealing alpha down hurts.** Going from 0.1 to 0.02 while lowering the learning rate made the last
  iterate drift from 0.041 to 0.086. The average stalled around 0.028.
- **Bigger batches help most.** With 65,536 games per iteration (about 270k decisions), alpha 0.1, a magnet
  every 50 iterations and a linearly weighted average, v0 reaches:

| Iteration | Time | Last iterate | Average |
|---|---|---|---|
| 200 | 80 s | 0.034 | 0.032 |
| 500 | 196 s | 0.037 | 0.021 |
| 700 | 274 s | 0.037 | **0.0184 (0.92%, under the gate)** |
| 1,000 | 390 s | 0.039 | 0.019 |
| 1,500 | 583 s | 0.056 | 0.025 |

  The last iterate levels off near 0.037 (the alpha = 0.1 bias plus noise), then drifts up after about
  1,000 iterations and drags the average with it. Stop at the best average, as measured, or add
  decision-time search.

Open item for decision-time planning: filling the per-turn opener payoff matrix by averaging over
sampled opponent hands assumes the opponent's mix does not depend on their hand. A hand-aware
version (one row per sampled hand) still fits in a small LP. Test both against the exact answer here.

v1 (hand 4, 137,868 info sets; same settings, 700 iterations, about 7.5 min each; uniform 0.319):

| Start | Iter 0 | Iter 200 | Iter 700 last | Iter 700 average |
|---|---|---|---|---|
| warm (supervised net, 0.047) | 0.047 | 0.089 / avg 0.073 | 0.103 | 0.061 |
| cold | 0.319 | 0.089 / avg 0.077 | 0.102 | **0.058 (2.9%)** |

On the larger game, self-play levels off near 3% (average) and 5% (last iterate), and it unlearns most of
the warm start within 100 iterations. The likely causes are the alpha = 0.1 regularization bias, which
grows with the number of info sets, and outcome-only policy-gradient noise. Next levers, in order:
decision-time search on top of the blueprint (the Ataraxos step, measurable here exactly), a magnet
anchored to the warm start, and lower-variance advantages (value-head bootstrapping, more games).

## Stage 5: decision-time search, graded exactly (2026-12-03)

Command: `Yomi.Mini search --policy <blueprint> --subgame <iters> [--safe] [--handavg] [--depth N] [--floor x] [--flat]`.
Code: `Eval.SearchStep` (one-step mirror descent) and `Eval.SubgameSolve` (per-turn re-solve) in `Solver.cs`.

- **One-step search** (exact Q values, beliefs consistent with the blueprint): no gain. v0 average blueprint
  0.0196 to 0.0200; v1 0.0579 to 0.0583.
- **Per-turn subgame solve**: for every public state at the start of a turn, take every hand combination
  weighted by the blueprint's reach and re-solve that turn with CFR+. The start of turn T+depth is valued
  with the blueprint. Turns are re-solved in order (nested), so each turn sees the ranges of the re-solved
  earlier turns, and only the current turn's strategy is kept.
  - *Unsafe*: both ranges fixed, one solve.
  - *Safe*: one solve per player with the re-solve gadget; each opponent hand may take its blueprint value
    instead of entering.
  - *Hand-averaged*: one opener mix per player over card names, shared by every hand (renormalized over the
    cards held). This is the "matrix averaged over sampled opponent hands" shortcut.

v0 has only two turns of decisions, so depth 2 there is the whole game. v1 (three turns, 300 iterations per
subgame, 17 to 67 s per run on one core):

| Blueprint | Blueprint | Depth 1 unsafe | Depth 1 safe | Depth 1 hand-averaged (safe) | Depth 2 unsafe | Depth 2 safe |
|---|---|---|---|---|---|---|
| exact CFR+ | 0.0003 | 0.083 | 0.038 | 0.192 | 0.027 | 0.017 |
| self-play average | 0.058 | 0.146 | 0.093 | 0.190 | 0.037 | **0.036** |
| supervised net | 0.047 | 0.157 | 0.080 | 0.192 | 0.033 | **0.027** |

v0, depth 1 safe: exact 0.00006 to 0.0075; self-play average 0.0196 to 0.026; net 0.058 to 0.031.

Findings:

1. **Hand-averaging is wrong, by a lot.** Sharing one mix across hands gives 0.13 (v0) and 0.19 (v1)
   from any blueprint, including the exact one: 4 to 10 times worse than the hand-aware solve. The
   per-turn solve has to keep one strategy per hand (one row per hand in the LP or CFR).
2. **Safe beats unsafe** everywhere except one tie, roughly halving the damage at depth 1.
3. **Depth-1 search with blueprint leaf values makes good blueprints worse.** Even from the exact
   equilibrium it lands at 0.038 on v1. Fixed blueprint values at the next turn let the opponent's later
   deviation go unpunished (the known depth-limited solving problem). With one more turn of lookahead,
   search improves the weak blueprints by 35 to 45% (0.058 to 0.036, 0.047 to 0.027), but it is still far
   from exact, and the full game cannot look ahead to the end.
4. So the leaf values are the bottleneck, not the re-solver. The full game needs leaf values that react to
   the opponent's play: either several continuation strategies the opponent chooses between at each leaf
   (Brown, Sandholm and Amos 2018, multi-valued states) or a value network conditioned on both players'
   ranges (DeepStack, ReBeL). Both can be graded exactly here before building them for the full game.

### Multi-valued leaves (2026-12-03)

`--safe --multi [--bias 5]`. At the search horizon, the opponent of the player being re-solved chooses,
per info set, one of several continuation strategies for the rest of the game; the re-solved player keeps
the blueprint. Options: the blueprint, the opponent's exact best response to the blueprint, and the
blueprint biased 5x toward each action label (8 labels), so 10 in all. This follows Brown, Sandholm and
Amos 2018.

| Variant | Blueprint | Safe, single value | Safe, multi-valued |
|---|---|---|---|
| v0 depth 1, exact | 0.00006 | 0.0075 | 0.0089 |
| v0 depth 1, self-play average | 0.0196 | 0.026 | **0.0162** |
| v0 depth 1, supervised net | 0.058 | 0.031 | **0.0199** |
| v1 depth 1, exact | 0.0003 | 0.038 | 0.023 |
| v1 depth 1, self-play average | 0.058 | 0.093 | **0.053** |
| v1 depth 1, supervised net | 0.047 | 0.080 | **0.037** |
| v1 depth 2, exact | 0.0003 | 0.017 | 0.016 |
| v1 depth 2, self-play average | 0.058 | 0.036 | 0.034 |
| v1 depth 2, supervised net | 0.047 | 0.027 | **0.024** |

Multi-valued leaves turn one-turn search from harmful into helpful: it now beats every approximate
blueprint at depth 1 (v0 self-play average 0.0196 to 0.0162, 0.81% of range). The gain on v1 at depth 1
is smaller (9% and 22%), and search still costs an exact blueprint 0.016 to 0.023, so there is error left
in the re-solve itself (300 iterations, nested ranges, gadget values taken from the blueprint). Runtime is
about 3.5 times single-valued, because each option needs its own leaf values. In the full game those
would come from rollouts or a value net per option.

### Re-solve error found and fixed (2026-12-03)

The tables above predate this fix; use these numbers instead.

Bug: the safe gadget gives each opponent information state at the start of a subgame the option to take
its blueprint value. It found those states through the opponent's first decision in the turn, so an
opponent with no choice that turn (for example, after a combo emptied their hand) got no gadget entry.
Its strategy then optimized only against the blueprint's ranges, and the opponent could deviate on the
previous turn (for example, by privately declining a combo) to reach those states. Fix: such opponents now
get a bucket of their own, keyed by their last info set, the action taken there, and the public history
since. Re-solving turn 1 of v0 from the exact blueprint now keeps it exact (0.0040 unsafe, 0.0014 safe
before the fix, 0.00006 after with best-response gadget values).

Diagnostics added: `--turns 0,1` (re-solve only those turns), `--cbv` (gadget values are the opponent's
best response to the blueprint rather than the blueprint's own value), and `--floor x` (minimum gadget weight
for opponent hands). The environment variables `YOMI_TARGET=0|1` (re-solve one player only) and
`YOMI_DIAG=1` (per-info-set opponent best-response values, before and after) are also available. With
approximate blueprints, the blueprint's own values (the default) beat `--cbv --floor 1`; for example, the
v0 self-play average lands at 0.010 vs 0.016 with multi-valued leaves.

Results after the fix (safe, nested; exploitability, gate 0.02):

| Blueprint | Blueprint | Depth 1 | Depth 1 multi | Depth 2 | Depth 2 multi |
|---|---|---|---|---|---|
| v0 exact | 0.00006 | 0.0003 | 0.0004 | (depth 2 = whole game) | |
| v0 self-play average | 0.0196 | 0.022 | **0.0101** | | |
| v0 supervised net | 0.058 | 0.030 | **0.016** | | |
| v1 exact | 0.0003 | 0.013 | 0.005 | 0.004 | 0.003 |
| v1 self-play average | 0.058 | 0.081 | 0.038 | 0.027 | **0.022** |
| v1 supervised net | 0.047 | 0.073 | 0.025 | 0.018 | **0.015** |

v0 runs use 1,000 CFR+ iterations per subgame and v1 runs use 500. A v1 depth-1 run with multi-valued
leaves takes about 100 s single-threaded for every public state of the game; at play time, only the
states actually reached would need solving.

Conclusions:
- Safe, hand-aware, nested re-solving with multi-valued leaves is the decision-time search to carry forward.
- With one turn of lookahead, it halves the exploitability of both approximate blueprints on v0 and roughly
  halves it on v1.
- With two turns, the v1 supervised net plus search clears the 1% gate (0.015). Self-play alone stalled at
  0.058.
- Remaining error from an exact v1 blueprint (0.003 to 0.013) comes from the horizon values, not from the
  re-solver: on v0, where the last turn's re-solve reaches the end of the game, an exact blueprint stays at 0.0003.

### Range-conditioned value net (2026-12-03)

The DeepStack / ReBeL alternative to multi-valued leaves: one network gives every dealt hand's value at the
search horizon as a function of the public state and both players' ranges.

- `Yomi.Mini vdata --hand 4 --policies <a,b,c> --turns 1,2 --samples N --iters 500 --out <dir>`: for every
  turn-start public state, draw ranges (75% from a blueprint with log-normal noise and some hands zeroed,
  25% random), solve the rest of the game from them with CFR+, and record each hand's counterfactual
  best-response value against the other player's equilibrium strategy. `ValueNet.RangeSolve` /
  `ExactValues`. On v1: 4,390 turn-2 states x 40 + 102 turn-1 states x 400 = 216,400 rows in 14 min.
  Zero-sum check: r0.v0 + r1.v1 has a median of 5e-4.
- `python/mini_value.py`: MLP (public features + two 35-hand ranges to two 35-hand value vectors), masked
  MSE, DeepStack zero-sum correction, weights exported as text for `ValueNet.Mlp`. Value standard deviation
  is 0.73, and a range-blind per-(state, hand) mean gets an RMSE of 0.27 in-sample.
  - 256 wide, 10% of public states held out: train 0.127, held-out 0.198.
  - 512 wide, all states: train 0.089.
- `search --net <value_net.txt>`: the horizon is valued by the net from the ranges reaching it, re-queried
  every `YOMI_NETEVERY` iterations (default 10). For a later turn, the safe gadget's values come from the net
  at that state (continual re-solving); `YOMI_BPALT=1` restores the blueprint's. `YOMI_ORACLE=1` uses exact
  values (`ExactValues`, 200 iterations) instead of the net.

Results on v1, depth 1, safe, 300 iterations. Exploitability; the unsafe version does not depend on the
blueprint at all:

| Horizon values | Exact blueprint | Self-play average | Supervised net |
|---|---|---|---|
| none (blueprint) | 0.0003 | 0.058 | 0.047 |
| multi-valued leaves (above) | **0.005** | **0.038** | **0.025** |
| value net, held-out states, every 10 | 0.050 | | 0.050 |
| value net, all states, every 10 | 0.039 | | 0.038 |
| value net, all states, every iteration | 0.039 | 0.040 | 0.040 |
| exact values, every 10 | 0.041 | | 0.040 |

Findings:
- The value net doesn't help here yet. It lands near 0.04 whatever the blueprint, so it only beats the
  weakest blueprint, and multi-valued leaves beat it everywhere.
- Re-query frequency matters. With exact values, re-solving turn 0 alone gives 0.039 when re-querying
  every 10 iterations and 0.012 when re-querying every iteration.
- The net's error (RMSE 0.09 on its own training states, 0.20 on unseen ones) is too large to see that
  gain: with every-iteration queries it stays at 0.039.
- What the net would need: far more public states (the full game has vastly more), features that make the
  current hand and life explicit, and ReBeL-style training on the ranges the search actually visits.
- Until then, multi-valued leaves remain the horizon method to carry forward. They also scale with K
  rollouts/value heads instead of a range input.

Ceiling: with exact horizon values re-queried every iteration, unsafe nested search reaches 0.0174
(0.87% of range) on v1 without using any blueprint (21 min single-threaded). A value net accurate enough
to match it would clear the gate on its own, so a better net remains worth pursuing once more data exists.

## Test bed for the full-game trainer (2026-12-07)

The mini-game is the A/B bench for changes to the full-game trainer: the update is the same code, and the answer is
known exactly, so an option can be judged without match noise. Plan and status: docs/future-tests/minigame-testbed.md.

### Shared update

`python/ppo_update.py` holds the update both trainers run: PPO clipped policy gradient, alpha * KL(pi || magnet),
0.5 * value MSE, GAE(lambda) (`gae`), the oracle-critic step (`critic=`, columns from `hide_from` zeroed for the
policy), an aux-loss hook (the full game's hand guesser), gradient clipping at 1, autocast precision
(`set_precision`/`autocast`: fp32, tf32, bf16, bf16-critic), the weight EMA (`Ema`) and the magnet refresh
(`refresh_magnet`, skips `bel.*`).

- `full_stream.py` calls it with no change in behaviour: the old loop and `ppo_update` give bitwise-identical weights,
  kl and entropy on synthetic buffers for fp32, tf32, tf32+GAE, bf16 + oracle critic + belief aux + adapters + GAE,
  bf16-critic, and `--adapters-only --adapter-keys mine` (`python/ppo_update_check.py`; rerun it after any change to the update).
- `mini_selfplay.py` calls it too. With the old flags it reproduces the old runs exactly. New options:
  `--gae-lambda` (values recorded from the value head at play time, per decision), `--ema` (default 0.99; the EMA
  policy is graded exactly at every eval as `ema_exploitability`, beside last and average; saved as `ema.pt`),
  `--magnet <net.pt>` (fixed), `--magnet-best` (best last-iterate exploitability so far), `--precision`,
  `--save-evals` (keeps `net-<it>.pt` and `policy_avg-<it>.tsv`), and it now waits while a game runs on the PC
  (`--no-pause` to disable), like full_stream.
- Ceilings from the exact tree (`--adv`, recomputed every iteration for the current policy, ~1.7 s/iteration on v1):
  `exact-v` uses the true on-policy V as the value baseline/bootstrap (a perfect critic); `exact-q` runs the
  all-actions update with the true advantages Q(I,a) - V(I) (a perfect Q head, the limit of Q-boosting) through
  ppo_update's all-actions surrogate (`QA`, `PO`: the PPO surrogate in expectation over the playing policy).
  Queued as `data/full/queue/0128-mini-ceilings.sh`. A 40-iteration v0 check: exact-q is a little faster than sampled
  at lr 1e-4 and slower at 3e-4 (exact gradients let Adam take full steps), so the job also runs lr 1e-4.
- Still different from the full game: no oracle critic (the mini features have no hidden part to add; an exact
  critic is studied in `mini_diag.py` instead), no hand-guesser aux loss, adapters, league or opponent pool; one net
  plays both seats; games are sampled from the exact tree (no engine, no dead-end pruning).

### How to run an A/B

```
.venv/Scripts/python.exe python/mini_selfplay.py --data data/mini/v1/dataset --game "--deck0 A,C,E,T,L,H,G --hand 4" \
    --init data/mini/v1/net/net.pt --iters 700 --games 65536 --alpha 0.1 --magnet-every 50 --avg-linear \
    --eval-every 50 --walkers 16384 --seed 1 --out data/mini/<arm>-s1  [option under test]
```
Use 3 seeds per arm (seeds share nothing), compare `curve.json`: `exploitability` (last iterate), `avg_exploitability`
(sequence-form average), `ema_exploitability`. A yes is a 20%+ drop on all 3 seeds. One run is ~10-15 min with the
GPU to itself (about 3 s/iteration while the league trains); runs are light, so a job can run the 3 seeds in parallel
(see `data/full/queue/0127-mini-transfer.sh`). Variants: v0 (hand 3, small), v1 (hand 4, the main bench), v3
(non-mirror, below). The data lives on the Pi when archived (`mini.tar`; queue jobs restore it).

### What each script reports

- `mini_exploit_check.py`: the full game's exploiter proxy (arm.sh EXPLOIT=1 recipe: init and fixed magnet = the
  target, alpha 0.02, GAE 0.95, 150 iterations, half the training batch, best result over evals every 25) against
  targets of known exploitability; a table of exact exploitability vs the exploiter's best exact payoff, best
  sampled win rate and payoff (1,024 games per eval, as the full game samples), and their Spearman correlations.
  `data/mini/exploit-check-<variant>/report.md`, `results.json`.
- `mini_diag.py --net <net.pt>`: exact diagnostics of one net: value-head error against the true on-policy info-set
  values; bias, variance and correlation of advantage estimators (GAE 0 / 0.95 / 1 on the value head and on the exact
  V, and Expected-SARSA with exact Q) against the true advantages Q(I,a) - V(I); the old exploiter-side split by decision
  type (where the best responder deviates); and the target-side attribution by turn (below, "Where the target errs").
  `--skip-adv` skips the value/advantage part, `--policy <file>` grades a policy file. `<net dir>/diag-<name>.txt/.json`
  (or `--out`). `mini_attr_table.py` tabulates the attribution over the short and long robustness sets.
- `mini_exact.py`: the numpy tools behind both (node values, reach, info-set Q, best response with per-info-set gains;
  matches `Yomi.Mini eval` on v1: CFR 0.000283, uniform 0.3213).

### Exploiter proxy calibration (v1, `mini_exploit_check.py`)

The full game's exploiter recipe (150 iterations, 32,768 games per iteration, alpha 0.02 to the target, GAE 0.95,
seed 7; best over evals every 25) against 10 policies of known exploitability:

| Target | Exploitability | Exploiter best payoff (exact) | Share found | Best sampled win rate (1,024 games) | Best sampled payoff |
|---|---|---|---|---|---|
| CFR+ | 0.0003 | -0.0005 | | 0.503 | +0.067 |
| supervised | 0.0472 | +0.0267 | 56% | 0.504 | +0.067 |
| self-play 700, average | 0.0579 | +0.0202 | 35% | 0.499 | +0.050 |
| self-play 100, average | 0.0839 | +0.0687 | 82% | 0.517 | +0.099 |
| self-play 700, last | 0.1024 | +0.0431 | 42% | 0.510 | +0.077 |
| warm self-play 700, last | 0.1025 | +0.0385 | 38% | 0.515 | +0.088 |
| self-play 100, last | 0.1208 | +0.1046 | 87% | 0.538 | +0.136 |
| self-play 20, average | 0.1839 | +0.1713 | 93% | 0.565 | +0.195 |
| self-play 20, last | 0.1845 | +0.1700 | 92% | 0.576 | +0.215 |
| uniform | 0.3213 | +0.3094 | 96% | 0.632 | +0.345 |

Spearman rank correlation with exploitability over all 10: 0.93 for the exploiter's exact payoff, its sampled win rate
and its sampled payoff alike.

- **Broadly the proxy ranks correctly**, but most of that comes from the weak policies. Among the 7 policies under 0.13 it
  is 0.82 (exact payoff) and 0.79 (sampled win rate).
- **It misses most of a long-trained self-play net's exploitability.** It found 35-42% for the 700-iteration self-play
  policies, against 82-87% for 100-iteration ones and 56% for the supervised net. So it ranks the 0.084 policy as
  worse than the 0.102 ones. Weaknesses that self-play leaves are harder for a 150-iteration PPO exploiter to find.
  Expect the full-game exploiter to understate how exploitable the league's nets are, and to flatter longer-trained
  nets.
- **Sampled scores cannot separate good policies.** Policies from 0.0003 to 0.10 all score between 0.499 and 0.517
  in sampled win rate at 1,024 games per eval. The best-of-6-evals maximum is biased upward: CFR+ shows +0.067
  sampled payoff for an exact -0.0005. Use more eval games or the exploiter's final eval, not the max, when
  comparing arms.

### First diagnostics (v1)

| Net | Exploitability | Value-head RMSE (reach-weighted) | Corr(estimate, true A): GAE 0.95 head / GAE 0.95 exact V / Expected-SARSA exact Q | Largest exploitability share (old exploiter-side split, withdrawn) |
|---|---|---|---|---|
| supervised (CFR imitation) | 0.047 | 0.057 | 0.042 / 0.042 / 0.059 | turn 2 active 20%, turn 2 defending 17%, turn 1 defending 18% |
| self-play 700 (last) | 0.102 | 0.047 | 0.044 / 0.045 / 0.062 | turn 1 defending 27% |

- **Advantages are almost all noise.** The true advantage of a sampled action has a standard deviation of about 0.03,
  while every sampled estimator has an error variance of 0.3 to 0.65: correlation with the truth is 0.04 to 0.06.
- **A perfect critic barely helps GAE 0.95/1**: exact V instead of the value head changes the error variance by under
  1%. The noise is the rest of the game (opponent's hidden hand and later choices), not the baseline. This matches the
  full-game result that the oracle critic did not move the panel.
- **One-step targets halve the noise**: GAE 0 (or Expected-SARSA on exact Q) has half the error variance of GAE 0.95,
  at the cost of relying on the value head. Next step suggested by this: an all-actions update from a learned Q
  (Q-boosting), which removes the sampling noise of the action itself; on the mini it can be tried with the exact Q
  as a ceiling first.
- ~~The first two turns' card choices hold 60-70% of the exploitability~~ (withdrawn 2026-12-07). That split credited
  the info set where the best responder deviates, not where the target errs: an exploiter that profits from a late
  mistake is credited at its own early deviation, and early info sets are reached in every game. v1 also has only 3
  decision turns. Redone with a target-side attribution below ("Where the target errs").

### Where the target errs: target-side attribution by turn (2026-12-07)

`mini_diag.py` section 4. Each seat of the target is attributed separately against its exploiter, the opponent's
exact best response, and the two seats are averaged like the exploitability.

- **Performance-difference split (main measure).** D = u(CFR+ target, exploiter) - u(target, exploiter), split exactly
  over the target's info sets as reach(target's own play, exploiter) x (V_CFR+(h) - sum_a pi(a|I) Q_CFR+(h, a)). It is
  the value lost at I by the target's own choice there, with CFR+ play afterwards. A later mistake is therefore not
  credited to an earlier turn, and the reach is that of the games the exploiter actually gets. D >= the exploitability:
  the gap is how much CFR+ itself beats the pure exploiter, 10-25% of D here.
- **Shapley over turns (cross-check).** e(S) = exploitability with the turns in S replaced by CFR+ (both seats); the
  Shapley value of each turn, which sums to e(target) - e(CFR+). Also fix-one-turn: the drop from replacing one turn
  alone. These drops sum to only about 50-75% of the total, because turns interact: CFR+ at one turn is not a best reply to
  the net's other turns.
- **Per decision.** A turn's total divided by its reach mass (expected target decisions per game at that turn: about
  1.3 / 1.0 / 0.6 / 0.4 at turns 1-4), relative to the all-turn rate. 1.00 = an average decision.
- **Also reported.** Local regret: the best single-info-set fix, the target's own play after, full reach. Against the
  exploiter it sums to 0.85 on v1 (exploitability 0.047): it mostly measures how to punish the exploiter's pure
  replies, not the target's mistakes. Counterfactual (CFR immediate) regret: opponent and chance reach only, so it
  weights late info sets the target rarely reaches like early ones (53-58% on the last turn at hand 4). The same
  quantities against the target's own policy as opponent (self-play). The old exploiter-side split.

Perf-diff and Shapley agree within about 6 points per turn on every net. Fix-one-turn ranks the turns the same way.

| Matchup | Length | Net | Exploitability | Perf-diff share by turn (per decision) | Shapley share by turn (per decision) | Old exploiter-side share |
|---|---|---|---|---|---|---|
| Grave mirror | hand 4 (3 decision turns) | supervised | 0.0472 | 29% (0.64) / 55% (1.60) / 17% (0.80) | 30% (0.66) / 51% (1.50) / 19% (0.92) | 1 31% / 2 37% / 3 23% |
| Grave mirror | hand 4 (3 decision turns) | self-play 700 (last) | 0.1025 | 15% (0.34) / 38% (1.11) / 47% (2.22) | 21% (0.47) / 39% (1.13) / 40% (1.91) | 1 42% / 2 31% / 3 19% |
| Grave mirror | hand 5 (4 decision turns) | supervised | 0.0810 | 24% (0.63) / 31% (1.04) / 33% (1.65) / 12% (1.04) | 22% (0.57) / 32% (1.07) / 31% (1.55) / 15% (1.35) | 1 29% / 2 28% / 3 34% |
| Grave mirror | hand 5 (4 decision turns) | self-play 700 (last) | 0.2161 | 12% (0.31) / 23% (0.79) / 42% (2.04) / 24% (1.86) | 16% (0.43) / 27% (0.95) / 37% (1.82) / 19% (1.50) | 1 28% / 2 33% / 3 30% |
| Gwen vs Rook | hand 4 (3 decision turns) | supervised | 0.0683 | 20% (0.43) / 56% (1.64) / 25% (1.19) | 23% (0.51) / 49% (1.46) / 27% (1.32) | 1 29% / 2 44% / 3 23% |
| Gwen vs Rook | hand 4 (3 decision turns) | self-play 700 (last) | 0.1290 | 3% (0.06) / 47% (1.39) / 50% (2.36) | 12% (0.27) / 45% (1.32) / 43% (2.04) | 1 37% / 2 30% / 3 28% |
| Gwen vs Rook | hand 5 (4 decision turns) | supervised | 0.0626 | 2% (0.06) / 41% (1.40) / 44% (2.41) / 12% (1.08) | 3% (0.07) / 39% (1.32) / 41% (2.26) / 17% (1.50) | 1 31% / 2 27% / 3 36% |
| Gwen vs Rook | hand 5 (4 decision turns) | self-play 700 (last) | 0.1849 | 2% (0.06) / 17% (0.58) / 40% (1.98) / 40% (3.29) | 6% (0.17) / 23% (0.79) / 35% (1.72) / 35% (2.86) | 1 26% / 2 29% / 3 40% |
| Grave vs Valerie | hand 4 (3 decision turns) | supervised | 0.0429 | 27% (0.59) / 50% (1.45) / 22% (1.15) | 24% (0.51) / 51% (1.48) / 25% (1.29) | 1 35% / 2 41% / 3 18% |
| Grave vs Valerie | hand 4 (3 decision turns) | self-play 700 (last) | 0.1018 | 13% (0.27) / 45% (1.39) / 42% (2.07) | 16% (0.33) / 46% (1.42) / 38% (1.88) | 1 38% / 2 33% / 3 19% |
| Grave vs Valerie | hand 5 (4 decision turns) | supervised | 0.0988 | 40% (1.00) / 24% (0.83) / 27% (1.32) / 9% (0.85) | 37% (0.93) / 31% (1.06) / 22% (1.09) / 10% (0.93) | 1 38% / 2 29% / 3 26% |
| Valerie vs Zane | hand 4 (3 decision turns) | supervised | 0.0554 | 37% (0.80) / 51% (1.53) / 13% (0.61) | 41% (0.89) / 45% (1.34) / 14% (0.69) | 1 41% / 2 33% / 3 18% |
| Valerie vs Zane | hand 4 (3 decision turns) | self-play 700 (last) | 0.1129 | 10% (0.23) / 49% (1.47) / 40% (1.90) | 19% (0.43) / 44% (1.31) / 37% (1.74) | 1 45% / 2 27% / 3 16% |
| Valerie vs Zane | hand 5 (4 decision turns) | supervised | 0.1273 | 34% (0.90) / 29% (1.07) / 28% (1.28) / 9% (0.69) | 36% (0.93) / 29% (1.06) / 25% (1.14) / 11% (0.86) | 1 40% / 2 31% / 3 20% |

(Old exploiter-side "3" is turn 3 and later. Hand-5 self-play for Grave vs Valerie and Valerie vs Zane is queued as
`data/full/queue/0136.sh`, which also rewrites the table to `data/mini/m-h5/attr-table.md`.)

- **The early-game concentration does not survive.** Per decision, turn 1 is below average in every net (0.06-1.00).
  The old split credited turn 1 with 26-45% because the exploiter deviates there in every game, even where the
  target's own turn-1 loss is 2-3% (Gwen vs Rook).
- **Self-play nets err late.** Turn 3 is the worst per decision at hand 4 (1.9-2.4x the average). At hand 5, turns 3-4
  hold 66-80% of the loss, at 1.9-3.3x per decision. Self-play from the supervised net moves the error toward the
  end of the game.
- **Supervised nets err mid-game.** At hand 4 turn 2 holds about half (1.45-1.64x per decision). At hand 5 the loss is
  spread across turns 1-3 (Grave vs Valerie and Valerie vs Zane put about 35-40% on turn 1, at about 0.9-1.0x per
  decision).
- **Longer games are harder for the same recipes.** The hand-5 supervised nets are 0.06-0.13 against 0.04-0.07 at
  hand 4. The base self-play recipe from them ends at 0.18-0.22 (last iterate; average 0.12-0.14), worse than its
  warm start, as it is at hand 4.

### Non-mirror variant v3

Grave (P0) vs Valerie (P1), both `A,C,E,T,L,H,G`, hand 4: 2,224,789 nodes, 145,790 info sets, solved by CFR+ to
0.00041 in 26 s (`data/mini/v3`, dataset exported, supervised net `data/mini/v3/net`, 0.043). Value to Grave -0.142:
Valerie's faster normals and different high/low profile make it a clearly uneven matchup, unlike Grave vs Jaina (same
stats). Game options: `--c0 Grave --c1 Valerie --deck0 A,C,E,T,L,H,G --hand 4`. Run the transfer job on it with
`VARIANT=v3 bash data/full/queue/0127-mini-transfer.sh`.

## Matchup variants (2026-12-07)

`python/mini_variant.py` makes a matchup in one command: `make --c0 Gwen --c1 Rook --hand 4 [--export] [--net]` solves it
with CFR+ into `data/mini/m-h<hand>/<c0>-<c1>/` (policy.tsv, summary.json, variant.json with the game options), and
optionally exports the dataset and trains the supervised warm-start net. `batch --chars ... [--ordered]` makes every
pairing; `list` prints the table (`matchups.md` in the folder). Decks are chosen automatically: three normals (A; C,
else B, else D; E) plus throw, low block, high block and dodge where the character has them, so every character loads
(Rook has no dodge, a 6-card deck; Argagarg, Geiger, Troq, Zane, Vendetta have no C).

Distinct in the mini (only speed, damage, block damage and high/low differ): Grave, Valerie, Gwen, Midori, Vendetta,
Zane, Geiger, Rook, Troq. Clones here: Jaina = Grave, and Setsuki = Gwen (every Setsuki matchup has exactly Gwen's
value).

- Hand 4: the 55 unordered pairings (mirrors included) of Grave, Valerie, Setsuki, Gwen, Midori, Vendetta, Zane,
  Geiger, Rook, Troq, solved to under 0.0005 in 4-47 s each: `data/mini/m-h4/matchups.md`. Values to P0 range from -0.28
  (Gwen or Setsuki vs Rook) to +0.24 (Vendetta vs Geiger); mirrors are +0.02 to +0.14 (the first player's edge).
  Solved only (6 MB each); export or train a net with `make ... --export --net` (about 400 MB per hand-4 dataset).
- Hand 3: all 100 ordered pairings of the 10 characters, solved (about 1 s each) and exported (`data/mini/m-h3`).

### Robustness set (fixed gate for A/Bs)

`python/mini_sweep.py` runs arms x variants x seeds and reports exact exploitability per matchup and the mean, with
the change vs the first arm. `--variants robust` is the fixed set of four hand-4 matchups, each with a supervised net
for warm starts:

| Variant | Matchup | Value to P0 | Why | Supervised net |
|---|---|---|---|---|
| v1 | Grave mirror | +0.029 | mirror, the original bench | 0.047 |
| m-h4/Gwen-Rook | Gwen vs Rook | -0.286 | most lopsided; Rook has a 6-card deck | 0.068 |
| v3 | Grave vs Valerie | -0.142 | clear asymmetry | 0.043 |
| m-h4/Valerie-Zane | Valerie vs Zane | +0.076 | mild asymmetry the other way | 0.055 |

```
.venv/Scripts/python.exe python/mini_sweep.py --out data/mini/sweep-<name> --variants robust --seeds 1,2,3 --parallel 3 \
    --arm "base:" --arm "<name>:<flags>"
```
Gate: a yes needs the matchup mean to drop 20%+ on every seed with no matchup worse on average. `--ema 0.99,0.995,0.999` grades
several EMA decays in one run (each its own row in the summary); `data/full/queue/0135.sh` runs that on this set. Cost: about 20 min per
run with the GPU to itself, 12 runs per arm (4 matchups x 3 seeds), 3 in parallel.

### Long variants: robust-long (hand 5)

The same four matchups made longer. Draws are what lengthen a hand-limited game, but every draw option exceeds the
60M-node cap: hand 4 or hand 3 with `--draw 1` at `--maxturns` 4-6. `--blockdraws` at hand 4 is 29.6M nodes with
hidden draws. `--life` does not lengthen the game, which ends when the cards run out. So the long set is hand 5:
5 combats, of which 4 have a card decision (the last card is forced; hand 4 has 3). Made with
`python/mini_variant.py make --c0 .. --c1 .. --hand 5 --export --net --fp16` into `data/mini/m-h5/<c0>-<c1>`:

| Matchup | Nodes | Info sets | CFR+ solve (one thread) | Exploitability | Value to P0 (hand 4) | Dataset | Supervised net |
|---|---|---|---|---|---|---|---|
| Grave mirror | 19,491,229 | 1,755,120 | 369 s (650 it.) | 0.00048 | +0.034 (+0.029) | 2.7 GB | 0.081 |
| Gwen vs Rook | 3,987,307 | 438,568 | 63 s (700 it.) | 0.00049 | -0.256 (-0.286) | 0.7 GB | 0.063 |
| Grave vs Valerie | 20,658,790 | 1,902,715 | 387 s (700 it.) | 0.00046 | -0.170 (-0.142) | 3.0 GB | 0.099 |
| Valerie vs Zane | 21,299,027 | 1,990,233 | 358 s (650 it.) | 0.00045 | +0.107 (+0.076) | 3.1 GB | 0.127 |

- **Size.** 9-14x the hand-4 info sets, except Gwen vs Rook (Rook's 6-card deck).
- **Features are stored as float16** (`Yomi.Mini export --fp16`). The values are k/n fractions, so the error is under
  2e-4. This halves disk and GPU memory (a float32 hand-5 feature array is 4.2-4.8 GB); `Net.forward` casts to
  float32.
- **Exporter bug fixed.** The old exporter wrapped the byte count above 2 GB. It crashed on the Grave mirror and wrote
  a silently truncated features file for Valerie vs Zane. It now streams in chunks. Exports earlier than this were all
  far under 2 GB and are fine.
- **Grading.** `mini_selfplay.py --grade auto` grades in Python on the loaded tree above 5M nodes (25 s per policy on
  19.5M nodes), instead of rebuilding the tree in `Yomi.Mini eval` each time (70 s).
- **Speed.** Self-play is about 3 s per 65,536-game iteration with the GPU shared, about 45 min for 700 iterations.
  Two at a time fit beside the league; don't run three, as GPU memory reaches 11.7 of 12.2 GB.
- **Use.** `mini_sweep.py --variants robust-long`. Base recipe, seed 1, 700 iterations (last / average / EMA): Grave
  mirror 0.216 / 0.141 / 0.179, Gwen vs Rook 0.185 / 0.118 / 0.141. Both are worse than the supervised start. The
  other two are queued (`data/full/queue/0136.sh`).

### Multi-matchup game (`python/mini_combine.py`)

`data/mini/multi-h3`: all 64 ordered pairings of Grave, Valerie, Gwen, Midori, Vendetta, Zane, Geiger, Rook at hand 3
(Setsuki left out as Gwen's clone) in one game: the root deals a matchup uniformly, then the matchup's own tree
(7,067,861 nodes, 335,912 info sets). One net plays every matchup and both seats; the features start with one-hots of
my character and the opponent's (the layout `char_adapter.py` masks on). `mini_selfplay.py` detects a combined
dataset and grades it exactly in Python (mean over matchups, plus `matchups`, `avg_matchups`, `ema_matchups` per
eval row). Options there: `--adapters` (character adapters on the shared net, rank 16 per character key, B zero-init)
and `--separate` (a separate net per my-character/opponent pair, all run as one batched matmul: the no-sharing
baseline). Speed: about 3 s per 65,536-game iteration shared, 7 s separate; an eval of last, average and EMA about 40 s.
Queued: `data/full/queue/0130-mini-multi-adapters.sh` (shared vs adapters vs separate, 3 seeds, 700 iterations).
