# Do strong nets beat other strong nets the way an exploiter does?
Date: 2026-12-23
Jobs: 0418f-sweep-nets

## Setup
As 0418e (docs/results/2026-12-23-how-twelve-exploiters-win.md), for the 12 largest mismatches between the newest nets of different islands. Neither net was trained to beat the other.

## Result
| winner over loser | all choices | combat cards only | share | between combats only | combos only |
|---|---|---|---|---|---|
| E r25 over G r9 | +0.233 | +0.176 | 75% | +0.017 | +0.008 |
| E r25 over H r10 | +0.211 | +0.185 | 88% | +0.004 | -0.013 |
| Q r6 over G r9 | +0.198 | +0.152 | 77% | +0.016 | +0.014 |
| P r10 over I r19 | +0.193 | +0.102 | 53% | +0.005 | +0.009 |
| F r27 over M r30 | +0.186 | +0.124 | 67% | -0.005 | +0.010 |
| R r13 over H r10 | +0.184 | +0.147 | 80% | +0.006 | -0.006 |
| P r10 over M r30 | +0.183 | +0.142 | 78% | -0.004 | +0.013 |
| N r13 over K r36 | +0.177 | +0.098 | 56% | +0.008 | -0.001 |
| Q r6 over I r19 | +0.173 | +0.081 | 47% | -0.007 | +0.010 |
| E r25 over S r5 | +0.167 | +0.150 | 90% | -0.004 | -0.003 |
| R r13 over F r27 | +0.143 | +0.104 | 73% | -0.016 | -0.003 |
| P r10 over J r46 | +0.133 | +0.064 | 49% | +0.005 | -0.004 |

- **Weak characters.** Two winners over the same loser agree well: 0.91 (G), 0.91 (I), 0.74 (M), 0.60 (H). A winner agrees with the loser's own exploiter from 0.07 (R over F) to 0.83 (E over G), mean 0.53. Between all pairs the agreement is 0.36 (exploiters: 0.51).
- **Shared ones.** In the loser's top five: Troq and BalBasBeta 8 of 12, Bigby 7, Argagarg 6, Gloria 5, River 4. The mean profile over the 12 pairs correlates 0.63 with that of the 12 exploiters.
- **Card changes** are half as large as an exploiter's. Shared by both: fewer attacks of speed 7 and up (strong nets -0.056 in all, exploiters -0.096) and more slow throws, up to speed 6 (+0.020 and +0.019). Not shared: the low block (+0.004 against the exploiters' +0.060), the high block (+0.007 against +0.045), and fewer dodges (+0.007 against -0.029).

## Read
- Hypothesis 1 failed: the cards alone give under 70% of the gain in 5 of 12 pairs (bar 6), and no pair gets more than 0.02 from choices between combats or from combos. The largest is E over G with 0.017. A strong net's lead is also mostly in the combat cards.
- Hypothesis 2 held: all four pairs of winners over one loser agree by 0.6 or more. So the weak characters belong to the loser.
- Troq, BalBasBeta and Argagarg are weak for our nets whoever attacks. River is much less so here: that was largely the exploiters.
- The extra blocks are the exploiters' own answer. What stronger nets and exploiters have in common is that they play the fast attacks and reversals less and the slow throws more. The weaker nets may simply play too many fast attacks. (Corrected 2026-12-24: slow and fast were swapped; a higher speed is faster. The numbers were right.)
- Eleven of the 12 winners are E or grew from E, so the winners' shared style can be E's. F over M is the only pair with another winner.
