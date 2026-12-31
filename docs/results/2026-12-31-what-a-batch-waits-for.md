# What a batch waits for on the GPU
Date: 2026-12-31
Jobs: 1293a

## Setup
Every 16th batch ran without its recorded graphs, with a GPU clock after each kernel, beside the update and alone (the iterations after an evaluation), in copies of U round 81's main and W round 38's fourth league exploiter. Then the main untraced with 4 lanes (today), 12, 2, 2, 12, 4, 50 iterations an arm.

## Result
| main | 4 lanes | 12 lanes | 2 lanes |
|---|---|---|---|
| seconds an iteration | 1.273, 1.265 | 1.270, 1.268 (0.0 %) | 1.294, 1.327 (+3.3 %) |

Traced batches, ms:

| | main, beside | main, alone | exploiter, beside | exploiter, alone |
|---|---|---|---|---|
| until the last lane ends | 1.36 | 1.02 | 0.85 | 0.44 |
| whole batch | 1.71 | 1.07 | 1.76 | 0.50 |
| an opponent's first layer | 0.082 | 0.059 | 0.134 | 0.079 |
| an opponent's norm | 0.026 | 0.013 | 0.022 | 0.010 |

"Alone" rests on 4 calls, "beside" on 36.

## Read
12 lanes gain nothing, so 4 stay. The idea that each kernel waits for one of the update's fits the main's opponents roughly (0.009 to 0.023 ms more each, whatever their size) but not its prediction for 12 lanes. The largest unexplained piece is after the last lane: 0.91 ms of an exploiter's batch and 0.35 of a main's beside the update, 0.06 alone. That is where packing and the download wait. The traced batches run without graphs, so their times are longer than real ones.
