# The compact rules engine makes U's iterations 22 % shorter

Date: 2026-12-29
Jobs: 1231r-compact-engine-u

## Setup

A copy of U round 62's main stage from its own start net, 100 iterations an arm, evaluated every 20, in the order base, new, new, base. New (YOMI_ENGINE=1) plays the games of nets against nets inside the hub with the compact rules engine, all in flight at once; the Hard AI's games stay on worker processes in both. Hub build 63392b2, rules engine 99cbd2c. Means from iteration 10 on (91 iterations an arm); batches and worker time from the 9th play call on.

## Result

| | base-1 | base-2 | new-1 | new-2 |
|---|---|---|---|---|
| mean iteration, s | 2.303 | 2.135 | 1.732 | 1.715 |
| play, s | 2.167 | 1.988 | 1.323 | 1.327 |
| update, s | 1.993 | 1.904 | 1.574 | 1.576 |
| GPU batches per iteration | 2293 | 2160 | 653 | 653 |
| worker CPU per iteration, s | 11.9 | 11.3 | 1.2 | 1.2 |
| decisions per iteration | 192,217 | 192,072 | 192,533 | 191,662 |
| KL | 0.0115 | 0.0115 | 0.0121 | 0.0116 |
| entropy | 0.1647 | 0.1650 | 0.1648 | 0.1643 |
| win rate against the Hard AI in training | 0.8783 | 0.8834 | 0.8849 | 0.8887 |

The mean iteration is 22.3 % shorter (ratio 0.7765), play 36 %, the update 19 %. Both new arms beat both base arms. Decisions agree within 0.1 %. No engine errors in the logs.

KL and the win rate against the Hard AI are just above the base arms' range in both new arms. KL is 0.0003 higher (about 1.7 standard errors, iterations taken as independent). The win rate is 0.006 higher. With about 162 such games an iteration the standard error of that difference is about 0.0027, so about 2.2 standard errors. In the evaluations every 20 iterations the new arms show no such gain against the Hard AI.

## Read

The speed part of the rule is met with room to spare. The sameness part is not met to the letter: two of its three quantities lie outside the range of two base arms. Two arms make a narrow range, so this may be chance, but this run cannot tell chance from a small real difference. A comparison of many games with fixed nets, engine on against off, would settle it without training.

Of the predictions, batches (29 % of the base arms') and the iteration (at least 20 % shorter) held. Play at 1.32 s missed the 1.2 s. The update is now the longer half, as predicted, at 1.57 s rather than 1.0 to 1.2 s; it was also 1.9 to 2.0 s in the base arms.
