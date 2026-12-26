# Future tests

Ideas worth testing that are not queued yet, one file each. A test moves out of here when it is queued (data/full/queue)
or run; leave a line in its file with where the result is. What is still worth doing is tracked in the investigation list (docs/investigations.md, `yomi inv`), not here. Write a new idea as `<short-name>.md` with: the question, the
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

Ideas from the 2026-12-07 literature review (ema-policy through augmented-starts) are ranked in [plateau literature review](../design/2026-12-07-plateau-literature-review.md).

## Where each one stands (gone through 2026-12-22)

Judged from docs/research-log.md and the finished queue jobs.

| Idea | Status |
|---|---|
| augmented-starts, plasticity, schedules, rnad-magnet, mixture-of-experts | Run as arms (log 2026-12-07 to 12-10): augmented starts and shrink-and-perturb flat and dropped; slow magnet worse against Hard; LR decay adopted; clip arms, character experts and the wider net no gain. The dormant-unit reset was adopted |
| q-boosting | Tested on the mini-game with perfect advantages, worse than GAE, dropped (its file) |
| ema-policy | Adopted: league stages keep an average of the weights |
| minigame-testbed | Built and used (docs/mini-game.md) |
| eval-power | Superseded by the sealed score, the tournament and the exploiter jobs |
| balanced-matchups | The engine deals characters and gems evenly (python/deal.py reproduces the deal) |
| gem-adapters, opponent-adapters, matchup-adapters | Run as islands and as adapters on frozen D (2026-12-15, 12-18, 12-19); notes for 0370 to 0374 still to be written: investigation missing-results-notes |
| patch-league, character-islands | Dropped: per-character specialists gained about 4 points against Hard but little head to head (docs/results/2026-12-18-adapters-on-frozen-d.md) |
| island-pressures | Covered by islands P, Q, R and S, which train under different exploiters and opponents |
| island-crossover | Dropped: no result since asks for it, and averaging nets with different histories is unlikely to work |
| nash-league | The mixture half was tested (jobs 0320, 0321); drawing opponents from the Nash mixture was not: investigation nash-opponents |
| net-body | LayerNorm nets are in use and a wider net gave nothing; the HL-Gauss value loss was not tried and is dropped, because no critic is trained now |
| in-context-opponent, tendency-bots | Mini-game and stage 0 run, the full-game exploiter that reads tendencies not built: investigation tendency-exploiter |
| regularized-search | Not run: investigation regularized-search |
| endgame-benchmark | Not run: investigation endgame-benchmark |
