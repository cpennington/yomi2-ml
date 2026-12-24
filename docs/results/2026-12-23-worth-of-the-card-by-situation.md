# Where are the exploiter's cards worth the most, and is its difference more than style?
Date: 2026-12-23
Jobs: 0418d-swap-situations

## Setup
`python/swap_test.py --situations`: D's net plays itself, and in one seat the exploiter picks the combat card in one situation only. 8,192 games an arm, X51 in D r50 and X50 in D r49. And `python/card_habits.py` with D r49 against D r50, as a yardstick: how far two nets of about the same strength are apart at the same position.

## Result
Gain of all combat cards: +0.206 and +0.200. Below, each part's gain over its share of the card decisions (1 = an average card decision; standard error about 0.1, for knockdowns 0.45).

| situation (exploiter's side) | X51 in D r50 | X50 in D r49 |
|---|---|---|
| hand at most 7 / 8 to 9 / 10 or more | 0.75 / 0.97 / 1.02 | 0.92 / 1.13 / 1.18 |
| target's hand at most 7 / 8 / 9 or more | 0.83 / 1.09 / 1.05 | 0.91 / 1.25 / 1.12 |
| life at most 50 / 51 to 75 / 76 or more | 1.00 / 0.89 / 1.10 | 1.05 / 1.00 / 1.21 |
| target's life at most 33 / 34 to 67 / 68 or more | 0.87 / 0.77 / 1.10 | 0.87 / 0.93 / 1.15 |
| turn at most 5 / 6 to 10 / 11 or more | 1.12 / 0.84 / 0.86 | 1.27 / 1.01 / 0.99 |
| exploiter knocked down | 0.23 | 0.97 |
| target knocked down | 0.99 | 1.02 |

How far apart at the same position:

| | D r49 and D r50 | X51 and D r50 | X50 and D r49 |
|---|---|---|---|
| odds moved to another kind | 0.06 | 0.58 | 0.57 |
| change of the mix by the target's character | 0.01 | 0.14 | 0.13 |
| the same against BalBasBeta | 0.01 | 0.33 | 0.30 |

## Read
1. The gain follows the number of decisions: held. The largest ratio is 1.27, the bar was 1.5. Early turns and full hands give slightly more. Knockdowns are too rare here to say.
2. Two D nets move at least 0.25 of the odds: refuted, 0.06. Their mix by character hardly changes: held, 0.01.

The exploiter's difference is not the noise between two nets of one strength. It can still be partly style: D r49 and r50 are neighbours of one line, and the exploiter comes from another starting net.

The yardstick shows something else: a round of training changes D's combat cards very little, also for BalBasBeta.

## Why D does not fix it (from the training record, same day)
- D no longer meets an exploiter that beats it. Its pool takes an exploiter only as a snapshot at 70%, and every third snapshot of an island is held out of all pools to measure with (registry.holdout_snapshots). D's third, of round 49, is its only recent one. In rounds 50 to 53, 32 exploiters filled 18% of the games against others, and D won over 55% against every one of them.
- When it did play one it learned slowly. In round 49 it played 36,534 games (4%) against that round's exploiter and went from 0.30 to 0.31.
- Island T keeps every exploiter. It gains about 2 points a round on an old one: 0.31 to 0.44 in eight rounds against its first. Against each round's new exploiter it still starts near 0.3 (0.31, 0.30, 0.29, 0.52, 0.44, 0.38, 0.36, 0.33; the high ones are exploiters just after a restart).

So there are two brakes: which exploiters are in the pool, and how far a round moves the net (learning rate 3e-5, pull 0.1 towards its own weights of up to 20 iterations before). The T vs D test at D r56 covers the first. The second has not been tested on a net this strong.
