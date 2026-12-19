# Future tests

Ideas worth testing that are not queued yet, one file each. A test moves out of here when it is queued (data/full/queue)
or run; leave a line in its file with where the result is. Write a new idea as `<short-name>.md` with: the question, the
design, the cost, what would count as a yes, and what it depends on.

| Idea | Question | Depends on |
|---|---|---|
| [in-context-opponent](in-context-opponent.md) | Can a net reading the whole best-of-N set infer and exploit a predictably flawed opponent? | minigame-testbed |
| [opponent-adapters](opponent-adapters.md) | Do adapters keyed by the opponent's character (alone) help? | frozen-base specialist results |
| [matchup-adapters](matchup-adapters.md) | Does a dedicated my-character x opponent-character correction beat the sum of the two? | opponent-adapters |
| [gem-adapters](gem-adapters.md) | Do gem-keyed adapters carry knowledge, or is gem play too sparse to learn from? | frozen-base specialist results |
| [patch-league](patch-league.md) | Generalist self-play alternating with frozen-base per-character patches | frozen-base specialist results |
| [character-islands](character-islands.md) | One island per character group, each owning its patches | patch-league |
| [island-crossover](island-crossover.md) | Aligned crossover of B and C nets; mutation on the weakest island | none |
| [island-pressures](island-pressures.md) | Different training pressure per island, so they stay different | measured island differences |
| [balanced-matchups](balanced-matchups.md) | Deal characters and gems evenly across matchups each iteration | a small change to the deal |
| [mixture-of-experts](mixture-of-experts.md) | Per-character or per-matchup expert layers instead of adapters | adapter results |
| [ema-policy](ema-policy.md) | Does an EMA of the weights play stronger than the last iterate? | none |
| [minigame-testbed](minigame-testbed.md) | Which algorithm changes lower exact exploitability on the mini-game? | none |
| [eval-power](eval-power.md) | Seeds, exploiter score and ladder so full-game arms can see 1-2 point effects | none |
| [q-boosting](q-boosting.md) | Do Q-critic (VRPO) advantages beat GAE? | minigame-testbed |
| [schedules](schedules.md) | Clip 0.02, bigger batches, power-law LR and alpha annealing | minigame-testbed |
| [regularized-search](regularized-search.md) | KL-regularized search at combat openers vs the raw net | none |
| [rnad-magnet](rnad-magnet.md) | Refresh the magnet to the converged net (R-NaD) to remove the alpha bias | minigame-testbed |
| [net-body](net-body.md) | Residual + LayerNorm body and HL-Gauss value loss; re-test width | none |
| [plasticity](plasticity.md) | Dormant-unit check; reset-and-distill if the net stopped learning | none |
| [nash-league](nash-league.md) | Meta-Nash opponent sampling and a mixture agent | eval-power |
| [augmented-starts](augmented-starts.md) | Start some games from logged mid-game positions | replay support in the engine |
| [endgame-benchmark](endgame-benchmark.md) | How far is the net from a solved 1-2 turn endgame, by character and matchup? | none (after the queued tests) |

Already queued or run (for reference, not here): specialist tests with and without adapters (Gwen, Bigby, Rook) and the
frozen-base variant, the slow-magnet and long-stage arms, the revert A/B arms, bf16 (adopted for league stages). Results
are in data/full/exp and data/full/panel.log (tags `exp-...`).

Ideas from the 2026-12-07 literature review (ema-policy through augmented-starts) are ranked in https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy.
