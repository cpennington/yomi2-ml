# How the hub learns that a batch is done
Date: 2026-12-31
Jobs: 1294a

## Setup
Beside the update the hub waits 0.65 to 0.73 ms a batch longer than the GPU's own clock counts. To see whether it hears late, the GPU wrote a number into host memory at a batch's end, which the hub watched without calling the driver; an event wait afterwards showed how much later the old way knows. Copies of U round 81's main and W round 38's fourth league exploiter, 50 iterations an arm: off, flag, flag, off each.

## Result
| | main | exploiter |
|---|---|---|
| off, seconds an iteration | 1.294, 1.276 | 0.934, 0.933 |
| flag | 1.293, 1.279 (+0.1 %) | 0.939, 0.937 (+0.5 %) |
| an event knows later by, ms | 0.002 | 0.002 |
| upload on the GPU's clock with the flag, beside the update, ms | 0.77, 0.68 | 0.62, 0.65 |
| the same alone, ms | 0.05, 0.05 | 0.04, 0.04 |

## Read
The hub hears in time, so the flag gains nothing and stays off. The GPU is late, and the wait seems to lie at the upload: a small kernel queued before it runs at once, but the copy to the card ends 0.6 ms later than it does alone. Whether it waits for the update's kernels or for its copies is not tested.
