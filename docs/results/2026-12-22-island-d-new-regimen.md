# Does S's regimen move island D? Rounds 44 to 47
Date: 2026-12-22
Jobs: none (island D r44 to r47)

## Setup
D continued from r43 with the group pool (elite set) and exploiters from strong nets (research log, 2026-12-22). Net, adapters and learning rate unchanged. D r43 is sealed: D never trained against it.

## Result
| | r43 | r44 | r45 | r46 | r47 |
|---|---|---|---|---|---|
| Sealed score, corrected | 0.648 | 0.648 | 0.654 | 0.651 | 0.651 |
| Against D r43 (2,048 games) | 0.494 | 0.529 | 0.536 | 0.560 | 0.555 |
| Against R r5 | 0.575 | 0.601 | 0.629 | 0.593 | 0.612 |
| Against Hard AI | 0.756 | 0.767 | 0.787 | 0.786 | 0.799 |

Tournament, the 12 opponents both have met (512 games each): r43 0.636, r47 0.660 (standard error of the difference about 0.009).
The exploiter that started from P r9 rose from 0.546 to 0.661 in four chunks and is still improving; the old one had stalled at 0.553.

## Read
A split verdict on the hypothesis. The sealed target (+0.01) was missed: +0.003, within the noise. The head-to-head target (above 0.52 against D r43) was met: 0.555. D gained against the strongest opponents (R r5, D r43, the current nets of the tournament) and Hard AI, and nothing against the six older sealed nets. The corrected score replaces the result against D r43, so it does not see that gain, part of which may be home advantage. Four rounds are too few to call the regimen better in general.
