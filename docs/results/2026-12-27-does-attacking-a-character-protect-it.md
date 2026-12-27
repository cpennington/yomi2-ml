# Does training against a single-character exploiter protect that character?
Date: 2026-12-27
Jobs: 1228a-one-char-rook, 1228b-one-char-persephone, 1228c-one-char-onimaru, 1228d-one-char-balbasbeta

## Setup
Loop U has had exploiters that attack only Rook (r12) and only Onimaru (r19); T never had one. New exploiters from E r25, 1,000 iterations, seed 1, attack one character (`OPP_CHAR`) of U r22 and of T r22 (six-gem copies): Rook and Onimaru, and Persephone and BalBasBeta, which neither loop had attacked alone. Measure: mean win rate against the target over the last 500 iterations (50 evaluations).

## Result

| character | attacked alone in U | against U r22 | against T r22 | U minus T |
|---|---|---|---|---|
| Rook | yes | 0.462 | 0.468 | -0.006 |
| Onimaru | yes | 0.505 | 0.581 | -0.076 |
| Persephone | no | 0.573 | 0.625 | -0.053 |
| BalBasBeta | no | 0.520 | 0.565 | -0.045 |

Mean gap of the attacked characters -0.041, of the other two -0.049: the attacked ones are 0.008 worse for U, not 0.04 better. The last 250 iterations say the same (0.009 worse).

## Read
Refuted (the bar was 0.015). U is harder to exploit than T on three of the four characters, by 0.045 to 0.076, whether or not the character had been attacked alone. So U's gain at round 22 looks general, and one single-character turn is not shown to protect its character beyond that.

Limits: one seed and one start net per run, two characters per group, and the two attacked ones differ a lot from each other (-0.006 and -0.076), so a small effect could hide in this. The targets are from round 22, when a single-character turn was one in several. Since round 35 U attacks five characters in a row, chosen from what the general exploiter does best with; this test says nothing about that schedule. New exploiters against a later round do: the standing measurement (`python/yardstick.py`).
