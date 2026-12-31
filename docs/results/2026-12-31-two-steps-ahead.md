# At most two of the update's steps waiting on the GPU
Date: 2026-12-31
Jobs: 1298a

## Setup
Since the update no longer waits between its steps, its steps fill the GPU's queue and the launches of the hub, which plays the games beside it, get slow. YOMI_STEPS_CAP lets Python hand over the next step only when fewer than so many are left. Copies of U round 81's main and W round 38's fourth league exploiter with all live switches and the hub 324c6f7, 50 iterations an arm: no cap, 3, 2, 2, 3, no cap each.

## Result
| | no cap | cap 3 | cap 2 |
|---|---|---|---|
| main, seconds an iteration | 1.284, 1.207 | 1.144, 1.140 (-8.3 %) | 1.122, 1.123 (-9.9 %) |
| exploiter, seconds an iteration | 0.798, 0.788 | 0.780, 0.782 (-1.5 %) | 0.781, 0.779 (-1.6 %) |
| main, games and update, s | 1.084, 0.935 | 0.787, 0.945 | 0.744, 0.958 |
| main, waiting for the games, s | 0.126 | 0.039 | 0.006 |
| main, the hub's `up` and `netq`, s | 0.229, 0.301 | 0.043, 0.099 | 0.042, 0.098 |

KL, entropy and decisions lie within the rule's bounds.

## Read
The hypothesis held. Cap 2 went live for all three loops. The update alone decides an iteration's length again, on mains too. The first two arms of the main still loaded triton, uninstalled during the job; against the one arm without a cap that ran without triton, cap 2 is 7.0 % faster.
