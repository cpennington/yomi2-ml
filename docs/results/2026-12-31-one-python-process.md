# One Python process for turns, training, panel and tournament
Date: 2026-12-31
Jobs: 1300a

## Setup
Two short exploiter stages, a main's stage, then the panel's and the tournament's matches of W round 45, as programs of their own and in one process that stays, in the order apart, one, one, apart. Code cd873da, hub 324c6f7, the live switches.

## Result
| | apart | one process |
|---|---|---|
| panel's matches, win rate | 0.6836, 0.6840 | 0.6820, 0.6835 |
| tournament's matches, win rate | 0.6121, 0.6156 | 0.6165, 0.6125 |
| exploiter's last iteration to the next exploiter's first, s | 10.7, 10.8 | 3.1, 2.9 |
| exploiter's last iteration to the main's first, s | 14.0, 14.3 | 5.9, 4.4 |
| main's last iteration to the end of the scores, s | 19.3, 19.1 | 10.5, 10.4 |

The differences of the win rates are -0.0010 (standard error 0.0029) and +0.0007 (0.0064). The job ended with exit code 1 because its reader lost the first letter of the score lines; the numbers here are read from the logs. Two runs apart do not play the same games either, so only win rates could be compared.

## Read
The hypothesis held: the same scores within the noise, and 8 to 10 s saved a step. The process holds 4.3 GB on the GPU while idle, so it has to end before queue jobs and pauses, as it is written to do. The switch stays off until the code is checked and merged.
