# How many combats ahead should the branch score look? Horizon check
Date: 2026-12-20
Jobs: none (run by hand: python/cf_horizon.py on net games with YOMI_CF_OUT)

## Setup
Same branching as 2026-12-20-counterfactual-net-choices.md (E r25 and D r43, 1,024 games each against Hard, 6% of the net's in-between decisions, every option played forward 6 times, builtin-AI continuation with 10% random moves), but each rollout now runs on through the next four combats and records the cumulative damage balance (dealt minus taken) after 1, 2, 3 and 4 combats and whether the net's seat won the rollout game. 1,529 branched decisions; correlations use the 6,080 (decision, option) points where the rollout finished the game, with the decision mean removed.

## Result
| Horizon (combats) | Correlation of option score with rollout win | Between-option variance | Noise variance | Signal / noise |
|---|---|---|---|---|
| 1 | +0.21 | 21.0 | 3.4 | 5.2 |
| 2 | +0.31 | 68.0 | 16.4 | 3.1 |
| 3 | +0.39 | 108.3 | 33.5 | 2.2 |
| 4 | +0.44 | 133.3 | 53.2 | 1.5 |

Regression of the rollout win on the damage balance of each combat: weights 0.0079, 0.0070, 0.0070, 0.0082 (ratios to combat 1: 1.00, 0.88, 0.88, 1.04), R^2 0.195.

## Read
Longer horizons predict winning better (0.21 to 0.44) and damage from later combats counts about as much as damage from the next one, so a discount is not needed up to four combats. The price is noise: signal over noise falls from 5.2 to 1.5, which more repeats per option would buy back (noise falls with 1/repeats). A horizon of 3 combats with 8 or more repeats looks like the balance. Caveat: the higher correlation at long horizons is partly because the score covers more of the rollout that decides its win, and the rollouts use Hard-style continuation, not the net.
