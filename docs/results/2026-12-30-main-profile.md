# The main's iteration after today's changes

Date: 2026-12-30

Job 1235a-main-profile: copies of U round 81's main, 60 iterations an arm, two arms each, read from iteration 8 on. Code 05af54e, hub 015bc35, rules engine 1d6bfe4.
now: as the loops run. live: the recorded step on the used input columns (`graph`, `live`). both: and the rows written behind the reply (`behind`). keep: both, with 60 opponent nets kept on the GPU. lanes: both, with 8 lanes.

| arm | all iterations, two arms, s | against now | games | update | update waited for games | time for nets | longest |
|---|---|---|---|---|---|---|---|
| now | 1.510, 1.501 | | 1.287 | 1.290 | 0.038 | 0.246 | 2.95 |
| live | 1.495, 1.530 | +0.5 % | 1.388 | 0.923 | 0.419 | 0.255 | 2.59 |
| both | 1.316, 1.444 | -8.4 % | 1.261 | 1.012 | 0.221 | 0.201 | 2.70 |
| keep | 1.413, 1.405 | -6.4 % | 1.301 | 1.036 | 0.232 | 0.242 | 2.27 |
| lanes | 1.389, 1.407 | -7.1 % | 1.282 | 1.017 | 0.227 | 0.205 | 2.27 |

KL (0.0147 to 0.0161) and entropy (0.1656 to 0.1710) overlap between the arms.

## Read

- both meets the rule: its slower arm is 3.8 % shorter than now's faster one. keep and lanes are not better than both in both pairs and stay out. live alone gains nothing, as predicted: the update gets 0.37 s shorter and then waits for the games.
- The size is uncertain, 4 to 12 %, because the arms were disturbed: the time for nets was 0.20 to 0.25 s, against 0.08 s in 1234a on the same afternoon.
- With both, the games set the pace: 1.26 s beside an update of 1.01 s. Of the games' 1.07 s inside the hub, 0.69 s is waiting for the GPU, about 620 batches one after another, while the GPU as a whole is busy 62 to 70 % of the time.

## Why the nets take longer

The time for nets, minute by minute, in the mains of this afternoon and evening: 0.06 to 0.07 s in W and X, 0.10 to 0.12 s in U while nothing else ran, and 0.2 to 0.5 s in minutes in which a full check (scripts/check.sh) ran beside the training, for example 0.07 to 0.27 s and back in X's round 33 while a check ran at 6:22 to 6:25 PM EST.
A main reads about 8 net files of 21 MB in every iteration, from D:. While the check ran at 7:40 PM, D: had a queue of 3.7 requests and gave 120 MB/s, and `nets` was at 0.31 s. The ledger's commit, on the same disk, took 0.079 s in this job against 0.023 s in 1234a.
What disturbed 1235a itself is not known.
In a quiet call of an earlier log the 0.074 s were 0.041 s of reading and 0.032 s of copying to the GPU. So keeping the weights in memory should save about 0.04 s in quiet minutes, and most of the 0.1 to 0.4 s more in the others (job 1235b).
