# A main's opponent nets in one pass on the GPU
Date: 2026-12-31
Jobs: 1292a

## Setup
The hub ran a batch's opponent nets (about 11, some ten rows each) in one pass over blocks of 16 or 32 rows, with one batched matrix product, instead of one pass a net. First a check against each net by itself, then copies of U round 81's main, 50 iterations an arm: off, 16, 32, 32, 16, off.

## Result
The check passed: 78,452 rows, mean KL 1.95e-7, the same first choice in 99.989 %.

| | off | blocks of 16 | blocks of 32 |
|---|---|---|---|
| seconds an iteration | 1.282, 1.275 | 1.387, 1.393 | 1.290, 1.286 |
| against off | | +8.8 % | +0.8 % |
| hub's GPU time a batch, ms | 0.641 | 0.808 | 0.669 |
| hub's CPU part, s an iteration | 0.164 | 0.146 | 0.149 |

## Read
Refuted: the prediction was 5 to 12 % shorter iterations and at most 0.40 ms a batch. The outputs are right, but the pass takes the GPU longer, not shorter, with either block size. It stays off.
