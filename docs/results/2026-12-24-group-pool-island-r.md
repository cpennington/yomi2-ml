# Does choosing the opponents by groups help? Island R against P, 16 rounds
Date: 2026-12-24
Jobs: none (islands R and P)

## Setup
R and P both continue E's round-25 main at the learning-rate floor with the same exploiter scheme. P draws its opponents from one list weighted by how hard they are, which its own recent checkpoints fill. R plays fixed shares by group: Hard 11%, strong nets of every island 44%, exploiter snapshots 15%, own recent nets 15%, itself 15% (research log, 2026-12-19). P stopped at round 10, R at 16. One seed each. Measure: the sealed score (win rate against the sealed strong nets), noise about 0.006 a round.

## Result
| rounds | R | P | difference |
|---|---|---|---|
| E r25 (start) | 0.563 | 0.563 | |
| 1 to 3 | 0.553 | 0.508 | +0.045 |
| 4 to 6 | 0.565 | 0.527 | +0.037 |
| 7 to 10 | 0.571 | 0.557 | +0.014 |
| 10 alone | 0.570 | 0.567 | +0.003 |
| 11 to 13 | 0.578 | | |
| 14 to 16 | 0.593 | | |

- Head to head: R r16 beats P r10 51.2% (512 games, standard error 2.2). E r25 loses to R r16 34:66 and to P r10 38:62.
- R's one exploiter needed 14 rounds (7,000 iterations, from a random start) to climb to 0.689 against the moving main.
- No game reached a cap in the last rounds.

## Read
- The groups avoided the drop that P had when it left E's setup, and were level with it by round 10. So the group pool is the safer start, but there is no sign of a higher end point. Six of R's 16 rounds have no control.
- R was still rising when it stopped: 0.570 at round 10, 0.598 at round 16. "Flat since round 5", noted at round 11, was too early a call.
- The elite list was picked by the old panel until round 10 and by the sealed score from round 11. R's faster rise starts about there; whether that is the cause cannot be told from one run.
- It says nothing about being harder to exploit: no new exploiter with fixed training was run against either.
