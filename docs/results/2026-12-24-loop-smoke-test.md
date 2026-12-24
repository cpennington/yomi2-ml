# The alternating loop runs: two tiny rounds, end to end

Date: 2026-12-24
Jobs: 0418o9-loop-smoke

## Setup
Two rounds of python/loop_league.py from D r56 with D's real pool, at toy size: 12 iterations a stage, 256 games an iteration, two exploiters a round. A check of the code, not of the idea.

## Result
| Round | Exploiters start from | Their last win rate | Joined the pool | Exploiters still open | Seconds |
|---|---|---|---|---|---|
| 1 | D r56; D's r49 exploiter | 0.53; 0.61 | 2 | 35 | 93 |
| 2 | D's r49 exploiter; round 1's main | 0.61; 0.47 | 1 | 34 | 104 |

## Read
The hypothesis held: both rounds finished, round 2 went on from round 1's main, and the rows carry the number of exploiters still open. The win rates and open counts mean nothing at this size (32 games an evaluation).
Island U was switched on at 10:37 EST, then T, as Cale agreed (T vs D was close, the trial passed).
