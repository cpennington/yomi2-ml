# Does the one-combat measure keep its order when another net prices the tables?
Date: 2026-12-26
Jobs: 1225-combat-gap-d56

## Setup
The measure of 2026-12-25-one-combat-solved.md on 318 other positions (seed 1), from games of D r56 against itself, with D r56 making the combo and defence choices and pricing the states after the combat. 320 games were played: one was over before its combat and one failed. The first table is the one of T r14 (317 positions).

## Result
Best reply above even in one combat, in points of win chance (standard error of a net about 0.2), next to the new exploiters' win rate.

| net | new exploiters | T r14's table | D r56's table |
|---|---|---|---|
| U r12 | | 4.54 | 4.59 |
| U r7 | 0.470 | 4.57 | 4.60 |
| U r1 + 500 iterations, normal pull | 0.476 | 4.70 | 4.85 |
| T r17 | | 4.82 | 4.93 |
| T r8 | 0.500 | 4.88 | 4.94 |
| D r56 | 0.518 | 4.99 | 4.85 |
| U r1 + 500 iterations, no pull | 0.521 | 5.22 | 5.17 |
| E r25 | | 5.43 | 4.96 |
| solved mix | | -1.76 | -1.67 |

Paired differences (standard error); the mean is over the two tables, which share no positions.

| pair | T r14's table | D r56's table | mean |
|---|---|---|---|
| T r8 above U r7 | +0.31 (0.10) | +0.34 (0.11) | +0.32 (0.07) |
| D r56 above T r8 | +0.11 (0.10) | -0.09 (0.09) | +0.01 (0.07) |
| no pull above pull | +0.53 (0.15) | +0.32 (0.12) | +0.42 (0.10) |
| T r17 above U r12 | +0.28 (0.11) | +0.34 (0.09) | +0.31 (0.07) |
| U r7 above U r12 | +0.04 (0.07) | +0.01 (0.08) | +0.03 (0.05) |
| E r25 above T r8 | +0.55 (0.22) | +0.02 (0.19) | +0.28 (0.15) |

Correlation with the new exploiters over the five nets that have both: 0.96 on T r14's table, 0.77 on D r56's, 0.90 on the mean of the two.

## Read
In between: two of the three differences came back, both by more than two standard errors (the pull test by 2.7), and the third, D r56 above T r8, turned round. It is not refuted, since D r56 is not the hardest to exploit on its own table and only one difference turned.
D r56 above T r8 was never clear (1.2 standard errors on the first table), so it may be noise. But D r56 and E r25 both look better on D r56's table than on T r14's, which is what a judge favoring nets that think like it would do. One table cannot tell the two apart.
So: large differences can be trusted, small ones between islands cannot, and 0.96 was flattering. Loop U is about 0.3 points a combat harder to exploit than T on both tables, at rounds 7 against 8 and at 12 against 17. U has not moved between rounds 7 and 12.
From now on a net is measured on both tables and the mean is used. About 6.3 to 6.8 points to the solved mix remain for every net here on D r56's table, so the distance itself does not come from T r14's opinions alone.

Added the same day, the first rounds measured on both tables (odds only): U r16 4.56 and 4.57, T r18 4.87 and 4.98. T r18 is 0.36 (se 0.08) above U r16. Neither loop moves any more: U r16 against U r7 -0.02 (0.08), T r18 against T r8 +0.02 (0.08). On T r14's table U went from 4.77 in round 1 to 4.61 in round 5 and has stayed at 4.54 to 4.59 since. Their own cards still get a little better against the first net's (U r7 to U r16: +0.20 to +0.55 on T r14's table), so by this measure the nets still learn to beat cards and no longer get harder to exploit.
