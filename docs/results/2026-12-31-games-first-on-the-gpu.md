# Whether the games should still go first on the GPU
Date: 2026-12-31
Jobs: 1296a

## Setup
The hub's GPU streams have the highest priority. Since the games finish before the update, normal priority was tried: copies of U round 81's main and W round 38's fourth league exploiter with the published hub 324c6f7 and all live switches, 50 iterations an arm: top, normal, normal, top each.

## Result
| | top | normal |
|---|---|---|
| main, seconds an iteration | 1.154, 1.168 | 1.213, 1.198 (+3.8 %) |
| exploiter, seconds an iteration | 0.793, 0.790 | 0.823, 0.819 (+3.8 %) |
| main, update and games, s | 0.970, 1.015 | 0.870, 1.110 |
| exploiter, update and games, s | 0.732, 0.585 | 0.745, 0.774 |

## Read
Refuted: the prediction was 0 to 3 % shorter. With normal priority the games become the longer half again. The priority stays as it is. The top arms also show what the day's three switches do together: 11 % off this main and 15 % off this exploiter against the base arms of 1291b.
