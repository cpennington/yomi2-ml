# With a tenth of the pull the stuck net beats the exploiters it was stuck on

Date: 2026-12-24
Jobs: 0418qb2-looser-and-faster

## Setup
Third step of the unstick test (0418qa, 0418qb). From island U's round-1 main, 500 iterations each, seed 1: the pull toward the starting net at 0.01 with learning rates 3e-5, 1e-4 and 3e-4, and 0.03 with 3e-4. All nets played 8,192 games against each of six exploiters, the same deals for every net (standard error 0.003 over the four, 0.004 over the two).

## Result
Win rate of the net against the exploiters, and the sealed score.

| Rate | Pull | four it met | two it never met | sealed |
|---|---|---|---|---|
| 3e-5 | 0.1 (the island's) | 0.428 | 0.518 | 0.653 |
| 3e-5 | 0.03 | 0.483 | 0.537 | 0.648 |
| 3e-5 | 0.01 | 0.538 | 0.552 | 0.656 |
| 1e-4 | 0.03 | 0.482 | 0.525 | 0.651 |
| 1e-4 | 0.01 | 0.542 | 0.544 | 0.641 |
| 3e-4 | 0.03 | 0.465 | 0.511 | 0.633 |
| 3e-4 | 0.01 | 0.527 | 0.509 | 0.598 |

At 3e-5 and 0.01 the net wins 0.517 against the strongest exploiter of its pool, 0.393 with the island's settings. No move or turn caps in any arm.

## Read
The hypothesis held: at 1e-4 the pull of 0.01 gained 0.060 more than 0.03 (0.01 asked), and 3e-4 was behind 1e-4 at both pulls. The added arm with the old rate did as well against the exploiters it met (0.538 against 0.542, 0.005 apart).

The old rate with a tenth of the pull is the best of the grid. Unlike the first arms it also gains against exploiters it never met, 0.035, and its sealed score did not fall. Higher rates pay for their gains there: the sealed score drops by 0.012 at 1e-4 and 0.055 at 3e-4 with the same comparison net.

It is one seed. 0418qb3 repeats it and looks below 0.01; new exploiters (0418qc to 0418qf) test whether the net is harder to exploit.
