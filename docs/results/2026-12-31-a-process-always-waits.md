# A process with torch loaded that waits for the next program
Date: 2026-12-31
Jobs: 1299a

## Setup
W round 38's fourth league exploiter, 12 iterations with the live switches and the hub 324c6f7: started as usual, by the waiting process (python/standby.py), again by the waiting process, as usual.

## Result
| | as usual | by the waiting process |
|---|---|---|
| iteration 0 after, s | 4.94, 4.81 | 2.82, 2.78 |
| iteration 1 after, s | 6.74, 6.59 | 4.59, 4.53 |
| the whole run, s | 15.7, 15.6 | 13.5, 13.4 |

All runs ended well, with all 13 iteration lines and the hub's lines in the log.

## Read
The hypothesis held: a start is 2.0 to 2.2 s shorter. A round of a main starts three such programs besides its own, a turn of an exploiter one. The waiting process holds 537 MB, so it has to end while a game is played; it goes live with that change.
