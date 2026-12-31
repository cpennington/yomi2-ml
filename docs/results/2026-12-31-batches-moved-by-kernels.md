# A batch's inputs and answers moved by kernels, not by the copy engine
Date: 2026-12-31
Jobs: 1295a

## Setup
Beside the update, the hub's copies to and from the card waited in the copy engine's queue. Now small kernels read the batch from pinned host memory and write the answers back. `up` does this for the inputs only, `both` for the answers too. First seven fixed-seed calls with each setting, then copies of U round 81's main and W round 38's fourth league exploiter, 50 iterations an arm: off, up, both, both, up, off each.

## Result
The check passed: 672 games and 43,392 rows, the same with every setting.

| | off | up | both |
|---|---|---|---|
| main, seconds an iteration | 1.326, 1.267 | 1.247, 1.256 (-3.5 %) | 1.180, 1.218 (-7.5 %) |
| exploiter, seconds an iteration | 0.942, 0.932 | 0.934, 0.925 (-0.8 %) | 0.899, 0.901 (-4.0 %) |
| main, hub's wait a batch, ms | 1.28 | 1.49 | 0.82 |
| exploiter, hub's wait a batch, ms | 1.17 | 1.12 | 0.47 |
| main, games beside the update, s | 1.19 | 1.16 | 0.75 |
| exploiter, games beside the update, s | 0.85 | 0.80 | 0.41 |
| main, KL | 0.0152, 0.0151 | 0.0178, 0.0151 | 0.0151, 0.0151 |
| exploiter, KL | 0.0440, 0.0443 | 0.0441, 0.0453 | 0.0435, 0.0447 |

## Read
The hypothesis held, and `both` went live for U, W and X with a newly published hub. The games now end well before the update, so the update alone decides how long an iteration takes. More speed in the games gains little from here; the update is the next place to look, or using the free time for more games.
