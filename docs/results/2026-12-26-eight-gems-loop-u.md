# Does loop U learn Orange and Diamond?
Date: 2026-12-26
Jobs: 1226-gems8-after-u

## Setup
U r9 (last main before the new gems) and U r16 (six rounds, about 2,400 iterations of the main, with all eight gems), each with every gem against U r9 and Hard AI, 4,096 games a seat on the same deals. The other seat draws from all eight gems. Standard error of a cell about 0.006.

## Result
| net, against | Red | Green | Blue | Black | White | Purple | Orange | Diamond |
|---|---|---|---|---|---|---|---|---|
| U r9, U r9 | 0.529 | 0.529 | 0.539 | 0.534 | 0.494 | 0.515 | 0.390 | 0.462 |
| U r16, U r9 | 0.607 | 0.613 | 0.611 | 0.613 | 0.572 | 0.589 | 0.495 | 0.553 |
| U r9, Hard AI | 0.857 | 0.855 | 0.860 | 0.872 | 0.834 | 0.851 | 0.783 | 0.807 |
| U r16, Hard AI | 0.859 | 0.855 | 0.859 | 0.876 | 0.838 | 0.853 | 0.784 | 0.821 |

| mean gain, U r9 to U r16 | against U r9 | against Hard AI |
|---|---|---|
| six old gems | +0.078 | +0.002 |
| Orange | +0.105 | +0.001 |
| Diamond | +0.091 | +0.014 |
| Orange and Diamond | +0.098 | +0.008 |

The new gems gained 0.021 more than the old ones against U r9 (standard error at most 0.007), and 0.006 more against Hard AI (within the noise).
Sealed score, six gems only: U r9 0.635, U r10 0.627, U r11 to r16 between 0.637 and 0.653.

## Read
The hypothesis did not hold: 0.021 where 0.03 was asked for. The direction is right and clear of the noise, but small. The second part held: the six old gems lost nothing, neither here nor on the sealed score.
Most of the gain is shared by every gem. Some of it is likely learning to play against the new gems, which U r9 never met and the other seat holds in a quarter of the games; this check cannot separate that from general strength.
Orange is still 0.106 below the old gems (0.133 before) and Diamond 0.048 (0.061 before). Either the gems are weak or the nets are slow to learn them. If the gap stops closing over the next rounds, weak gems are the likelier answer.
Next: T r15 and T r22 the same way.
