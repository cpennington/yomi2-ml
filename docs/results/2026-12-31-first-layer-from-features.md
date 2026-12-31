# An opponent's first layer from the rows' features
Date: 2026-12-31
Jobs: 1292b

## Setup
For a net with few rows in a batch, the hub added up the first layer from the rows' own features, not with a matrix product that reads the whole layer (10 of a net's 19 MB). First a check of both ways on the same rows, then 50 iterations an arm: copies of U round 81's main (off, at most 32 rows, 64, 64, 32, off) and of W round 38's fourth league exploiter (off, 64, 64, off).

## Result
The check passed: 69,859 rows, mean KL 2.09e-7, the same first choice in 99.984 %.

| | off | at most 32 rows | at most 64 rows |
|---|---|---|---|
| main, seconds an iteration | 1.290, 1.269 | 1.289, 1.287 (+0.7 %) | 1.282, 1.298 (+0.8 %) |
| main, hub's GPU time a batch, ms | 0.647 | 0.691 | 0.711 |
| exploiter, seconds an iteration | 0.932, 0.936 | | 0.934, 0.939 (+0.3 %) |

## Read
Refuted: the prediction was 0.50 ms a batch or less and 3 to 6 % shorter iterations. The outputs are right, but the GPU takes longer. Reading the first layer's weights is not what a main's batch costs. It stays off.
