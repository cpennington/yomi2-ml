# Does it help to show the net the odds of a block, dodge, throw or reversal in the opponent's hand?
Date: 2026-12-25
Jobs: 0419a-option-inputs-s1, 0419a-option-inputs-s2, 0419a-option-inputs-s3

## Setup
E r25 continued for 600 iterations against D r43 held fixed, three seeds, each once without and once with eight more inputs: for any block, dodge, throw and reversal the exact chance, by card counting, that the opponent holds at least one, and its log-odds. The hypothesis asked for +0.015 in win rate against D r43 over the last two fifths of the run; under 0.005 refutes.

## Result
| seed | without | with | difference |
|---|---|---|---|
| 1 | 0.475 | 0.475 | 0.000 |
| 2 | 0.474 | 0.478 | +0.004 |
| 3 | 0.471 | 0.471 | 0.000 |
| mean | 0.473 | 0.475 | +0.001 |

The earlier fifths of the runs do not differ either.

## Read
Refuted. An earlier probe (0416a) showed that these chances cannot be read off the net's last layer as well as they can be computed, but being told them does not make the net play better. Seeing the real hidden cards in the same set-up gave 0.85, so it is the cards themselves that are worth much, not a better count of the chances. The inputs stay off and no island gets a new layout for them.
Not shown: whether a net trained from the start on these inputs would use them; the new columns begin at zero weight in a finished net, and 600 iterations is short.
