# Does training on solved combats carry over to combats never seen?
Date: 2026-12-26
Jobs: 1227a-combat-tables-u16, 1227b-opener-train

## Setup
Copies of U r16 trained for 1,500 steps on 500 to 3,971 solved combats from its own games (6 sampled hands a side), two seeds, with two losses: what the best reply wins against its odds (reply), or the distance to the solved mix (copy). At every other choice they are held to U r16's odds in its own games. The step is picked on 397 unseen combats of the same source. The test is the two tables from before (635 positions from games of T r14 and D r56, which also priced them), never used for training or picking.
The measure is what the best reply wins above even in one combat, in points of win chance: 4.56 and 4.57 for U r16 on the two tables.

## Result
Change of that number, mean of the two seeds (standard error on the test about 0.1).

| loss, combats | trained on | unseen, same source | test (mean of the two tables) | against U r16 | against Hard AI |
|---|---|---|---|---|---|
| reply, 500 | -5.8 | -0.96 | -0.93 | 0.497 | 0.852 |
| reply, 1,000 | -4.9 | -1.21 | -1.20 | | |
| reply, 2,000 | -4.6 | -1.40 | -1.47 | | |
| reply, 3,971 | -4.0 | -1.54 | -1.76 | 0.467 | 0.831 |
| copy, 500 | -3.1 | -0.41 | -0.74 | 0.451 | 0.800 |
| copy, 1,000 | -3.0 | -0.79 | -1.13 | | |
| copy, 2,000 | -2.5 | -1.00 | -1.45 | | |
| copy, 3,971 | -2.2 | -1.22 | -1.70 | 0.426 | 0.760 |

Win rates have a standard error of 0.004 for the two seeds together. U r16 itself wins 0.857 against Hard AI (its panel run, other games).
The copy loss overfits outright: past the picked step the unseen combats get worse again, at 500 combats worse than before training. The reply loss kept improving on unseen combats to about the last step at every size.

## Read
Both, as Cale expected and not as feared: there is heavy overfitting (at 500 combats the gain on the trained ones is six times the gain on the test), but a real part carries over, to other games priced by other nets. The part that carries over grows by about 0.28 points with every doubling and shows no sign of leveling off, while the overfitting shrinks (2.2 times at 3,971).
The size: 1.76 points at 3,971 combats, where the distance between loops U and T is 0.3 and U has not moved since round 7.
The hypothesis held on that, but its last part did not: at 3,971 combats the copies lose 0.033 against U r16, more than the 0.02 allowed, and 0.026 against Hard AI. At 500 combats the reply copies lose nothing measurable.
A net that is truly harder to exploit in the whole game should not lose to its own start, so part of what is learned must be wrong for real games. Likely reasons: the tables deal hidden hands evenly, not as players really hold them; and U r16's own opinion prices the state after the combat. Matching the solved mix is the worse way to learn it.
Next: new exploiters against the reply copy of 3,971 combats (1227d, 1227e), next to those against U r16 (on the Mac). Only they can say whether it is harder to exploit in real games.
