# Interpreting the Yomi 2 network: plan

Dec 10, 2026

## Goal and questions

We want to know what the parts of island D's network are for, so we can explain its play and decide how to change it (width, adapters, recipe). The net is a 3-layer LayerNorm MLP body (1,024 units per layer) feeding a policy head and a belief head. All experiments run on frozen checkpoints, mostly on D's latest round, with r01, r08 and r16 for comparison over training.

Questions, in order of payoff:

1. **Where is game knowledge stored?** Which layer first encodes life totals, hand size, the opponent's likely hand, combo availability and the move the opponent will pick? Does that change as D trains?
2. **Which units drive which moves?** Do last-layer units map cleanly to move types (block, dodge, throw, attack, combo), or does every move draw on many units?
3. **What features does the last layer use?** A sparse autoencoder should split the 1,024 units into more readable features than raw units do, including character- and gem-specific ones.
4. **Which features cause the choice?** Activation patching tests whether a feature that correlates with a move actually changes the policy when swapped in.
5. **Is the net oversized?** Combined with the specialists check (job 0170), this tells us whether nearly silent units are unused capacity or rare specialists.

What we'd do with the answers: shrink the net if much of it is unused; target adapters at the layers that hold character-specific features; and write explanations of individual decisions ("blocked because it expected a throw from a 3-card hand").

## Experiment 1: linear probes per layer

**Method.** Play games between the net and a mixed field (self, Hard AI, r31), recording every decision. For each decision save the input, the post-ReLU activations of each body layer, and labels read from the engine state. Fit a regularized linear (or logistic) probe per layer and label on 80% of games, score it on the held-out 20%. Compare against a probe on the raw input as the baseline, so we only credit what the layer computes beyond what is already in the input.

**Labels.**

- Visible state (sanity checks): own and opponent life, hand sizes, turn number, character and gem.
- Hidden state: each card the opponent holds (binary per rank and suit group), opponent hand strength.
- Derived game concepts: whether the opponent can kill this turn, whether we can, combo length available.
- Future: the opponent's next move type, and the game outcome.

**Readout.** A table of held-out accuracy (or R²) by layer and label, minus the input baseline, for r01, r08, r16 and latest. Hidden-state and future labels are the interesting ones: they show where the net builds its read of the opponent.

**Cost.** About 20k decisions per checkpoint, collected via the hub, then CPU/GPU fitting. Roughly 15 minutes per checkpoint, one queue job.

## Experiment 2: direct attribution plus specialists

**Method.** The policy logit for move m is a sum over last-layer units: activation × pi weight for that unit and move. For each decision, compute each unit's contribution to the chosen move's logit relative to the mean logit. Aggregate per move type: which units carry most of the push, and how concentrated is it (share from the top 10 and top 50 units)?

**Readout.**

- A unit-by-move-type contribution matrix, clustered to find unit groups that act as "block units", "throw units" and so on.
- The concentration per move type: a few units means readable circuitry; hundreds means distributed.
- Joined with job 0170: do the specialist units (quiet overall, active in one matchup) carry large contributions when they fire? If yes, they matter despite being quiet. If they contribute nothing, they are candidates to prune.

**Cost.** Uses the activations saved by experiment 1, so it adds only minutes. It runs in the same queue job.

## Experiment 3: sparse autoencoder on the last layer

**Method.** Collect about 2 million last-layer activation vectors from games over all character pairs and gems. Train a sparse autoencoder: 1,024 inputs to a dictionary of 8,192 features (8× expansion), ReLU encoder, L1 penalty tuned so each decision uses about 20-40 active features, and reconstruction loss checked by how much replacing activations with the reconstruction changes the policy (KL and win rate vs Hard).

**Labelling features.** For each feature, list the decisions that activate it most, with the engine state summarized (characters, life, hand, the move chosen and the opponent's move). Tag features automatically where they line up with a probe label, a character, a gem or a move type. A short report lists the top features by frequency and by effect on the policy.

**Readout.** Fraction of features that are character-specific, gem-specific, or general; features that line up with hidden-state concepts; and dead features (a sign the dictionary is bigger than the layer needs).

**Cost.** About 30 minutes for collection plus 30-60 minutes of GPU training. One queue job, run after experiments 1 and 2.

## Experiment 4: activation patching

**Method.** Take recorded positions and edit one public input to make a counterfactual: opponent's life −20, my life −20, opponent's hand +2, the edge flipped, opponent knockdown flipped, or a Throw revealed in the opponent's hand. The edits are synthetic, so other inputs that would change with the fact in a real game are left alone. On positions where the edit moves the policy (KL > 0.02), copy the clean activations of the k units that changed most in one layer into the edited run, and let the rest of the net run from there. Restoration = 1 − KL(clean ‖ patched) / KL(clean ‖ edited).

- In an MLP, patching a whole layer always restores 100%, so the test is **how few units it takes**: k = 5, 20, 50 and 200 per layer.
- On the last layer, the same test with k SAE features instead of k units. If a few features restore more than the same number of units, the SAE is the better basis for explanations.
- The opponent's hidden hand can't be patched this way, because the net never sees it. Probes (experiment 1) cover it.

**Readout.** For each fact and layer, the median restoration at each k. A fact that 5-20 units restore is stored locally; one that needs 200 is spread out.

**Cost.** A few thousand pairs, forward passes only. About 20 minutes; one queue job after the SAE.

## Schedule, compute and reporting

All jobs go through the experiment queue, which alternates one job with one D round, so training keeps going.

| Job | Contents | Est. time |
| --- | --- | --- |
| interp-1 | Collect activations and labels for r01, r08, r16, latest; probes; direct attribution | \~60 min |
| interp-2 | SAE on the latest checkpoint's last layer, feature labels | \~60-90 min |
| interp-3 | Activation patching on layers, unit groups and SAE features | \~20-30 min |

The specialists job (0170) already runs ahead of these. Each job writes a text report under data/full/exp/interp/ and calls back to this thread. Results go into a new results section of this doc as each job lands, with a short summary in the thread.

**Caveats.** Probes show what is decodable, not what is used, so experiments 2 and 4 check use. The engine state labels must come from the same decision the net saw. The SAE's features depend on the L1 setting, so we report two sparsity levels.

## Results (2026-12-10, D r17 unless noted)

**Summary.** The first two layers hold the game situation in small, local groups of units. The last layer is organised mostly by matchup: about three-quarters of its SAE features are tied to a character or gem. Its quiet units do nothing. The net adds little to what its card-counting inputs already say about the opponent's hidden hand. The same move runs through about half-different units for different characters.

### Specialists check (job 0170, r08 and r16)

- Layers 0 and 1: at most 4% of units nearly silent, and most of those fire for one character.
- Last layer: about 20% nearly silent. Character specialists among them fell from 45 to 17 between r08 and r16, while unused units rose from 160 to 195.

### Probes (job 0171r, r01 / r08 / r16 / r17)

- Visible state (life, turn, hand size): fully readable in layer 0, fading by layer 2. For example, life goes from 0.98 to 0.91 explained, and opponent hand size from 0.95 to 0.80.
- Opponent's hidden hand: a linear read of the inputs already gets most of it. The best layer adds 3-5 points over the input. The opponent holding a block is easy (0.96). Holding a throw, dodge, ability or super is hard (0.25-0.40).
- Opponent's face-down card this combat: 17% explained entropy, 4 points over the input.
- From r01 to r17, these gains grew by only a few points.

### Direct attribution (jobs 0171, 0171r)

- The 215 nearly silent last-layer units contribute 0% of the push behind any move type.
- Unit 784 dominates committing a card (play or click of an attack, throw or ability, push +1 to +3.4).
- Otherwise the push is distributed. The top 10 units carry 11-33% per move type, and the top 50 carry 35-54%. Move types share about 20% of their top-50 units.
- Per character, for the same output: play Throw has 48% top-50 overlap between characters, against 86% between two halves of one character's data. Play Dodge has 45% against 87%. Gloria is the most distinct.

### Sparse autoencoder (job 0172r, last layer, 8,192 features)

- At L1 0.1: 46 active features per position, 80% of variance explained, and the same top move as the net 88% of the time. At L1 0.3 it lost too much to use.
- 6,050 of 7,951 live features are tied mainly to one value: my character 2,622, opponent's character 2,309, opponent's gem 522, my gem 479. Only 78 are tied to the life lead, 39 to my move type, and 1 to the opponent's face-down card.

### Activation patching (job 0173)

The table shows median restoration from patching the k most-changed units of one layer (or k SAE features on the last layer) into a run with one public input edited.

| Fact | Moved | L0 k=5 | L1 k=5 | L2 k=5 | L2 k=50 | SAE k=5 | SAE k=50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opp life −20 | 23% | 0.58 | 0.43 | 0.12 | 0.82 | 0.32 | 0.65 |
| my life −20 | 26% | 0.65 | 0.53 | 0.16 | 0.83 | 0.30 | 0.67 |
| opp hand +2 | 22% | 0.25 | 0.33 | 0.03 | 0.70 | 0.32 | 0.65 |
| edge flipped | 35% | 0.71 | 0.75 | 0.35 | 0.93 | 0.40 | 0.70 |
| opp knockdown flipped | 43% | 0.72 | 0.71 | 0.31 | 0.92 | 0.47 | 0.81 |
| opp reveals a Throw | 13% | 0.67 | 0.50 | 0.06 | 0.78 | 0.28 | 0.60 |

- In layers 0 and 1, 5 units carry 43-75% of a fact's effect on the move. Opponent hand size is the exception (25-33%).
- In the last layer, the same facts are spread out: 5 units give 3-35%, and it takes about 50 for 70-93%.
- At small k, SAE features beat raw units on the last layer (0.28-0.47 vs 0.03-0.35 at k=5). They cap at 0.60-0.81 because the reconstruction is lossy.
- Edge and knockdown move the policy most: mean KL 1.06 and 2.18 on the positions they move.

### What it suggests

- Per-character capacity is where the net spends its last layer. This supports the adapter and character-expert arms (0180-0185), and the move-feature head as a follow-up.
- The quiet last-layer units are dead weight. Pruning or resetting them is safe.
- Opponent modelling is thin. The body barely improves on card counting. A dedicated belief input or search, rather than more width, is the likelier fix.
