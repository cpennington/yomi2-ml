# Attacking the same character again at once: the holes shrink, and training against the newest exploiter alone did better with Geiger

Date: 2027-01-01
Jobs: 1303a-repeat-geiger (1303b-repeat-valerie still to come)

## Setup
Start W r63. Five Geiger exploiters in a row, each from the same general exploiter (W r62), 800 iterations against the main of the moment; its win rate (16,384 games) is the size of the hole. After each of them the main trains 2 x 500 iterations. Two arms from the second hole on: "all", every Geiger exploiter so far shares the 30 % of the games equally; "new", only the newest has the 30 %, the older ones are in the pool. One run.

## Result
Size of each hole, and the main against itself with Geiger at that moment:

| Arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| all: hole | 0.746 | 0.626 | 0.635 | 0.635 | 0.625 |
| all: itself | 0.533 | 0.544 | 0.547 | 0.554 | 0.563 |
| new: hole | 0.740 | 0.647 | 0.603 | 0.595 | 0.583 |
| new: itself | 0.538 | 0.537 | 0.530 | 0.561 | 0.538 |

- Mean of the last two holes: all 0.630, new 0.589.
- What the newest exploiter still wins after its closing (second, third, fourth): all 0.520, 0.517, 0.603; new 0.529, 0.469, 0.452.
- Older exploiters stay beaten in both arms. Largest comeback in "new": the third, 0.469 to 0.515. The first falls to 0.232 (all) and 0.333 (new).
- W's 17 older exploiters: 0.403 (all), 0.404 (new), 0.402 at the start. Six strong nets W never met: 0.632 (all), 0.631 (new), 0.630 at the start (se about 0.004).

## Read
Staying with a character works in both arms: the fifth hole is 0.12 (all) and 0.16 (new) smaller than the first, and nothing else got weaker. Most of it comes from the first closing. After that only "new" goes on shrinking.
The prediction was the other way round. A likely reason, not tested: equal shares spend games on exploiters that are long beaten (the first wins 0.23), so the newest gets a fourth or a fifth of the 30 % and its hole is hardly closed (0.635 to 0.603).
Limits: one run, one character. 0.04 between the arms is just above what counts as a difference. The rule is applied after Valerie.
