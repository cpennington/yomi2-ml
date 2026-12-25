# BalBasBeta position by position: T's round 3 and round 10 exploiters
Date: 2026-12-25
Jobs: 0418qg-bbb-same-spot

## Setup
`python/same_spot.py`: T r3's exploiter (T3x) and T r10's (T10x) play T r12, which always has BalBasBeta. The odds of both are read at the same 313,480 card decisions. Then T3x plays with T10x making some of its choices, 16,384 games an arm on the same deals. The same for T's own cards as BalBasBeta against T3x: r12 against r2, the main T3x was made against.

## Result
T3x wins 0.462 against T r12's BalBasBeta, T10x 0.665.

| at the same positions | T3x | T10x |
|---|---|---|
| high block, own turn, two or more blocks and 8 or more cards in hand | 0.14 | 0.26 |
| dodge, same positions | 0.26 | 0.14 |
| high block, the other's turn, from turn 12, two or more blocks | 0.37 | 0.16 |
| fast attacks and reversals, same positions | 0.18 | 0.31 |
| high block, all positions | 0.221 | 0.219 |
| dodge, all positions | 0.224 | 0.154 |

At one position 0.415 of the odds differ; the overall mixes differ by 0.08.

| T3x plays, but | gain (se 0.005) |
|---|---|
| T10x makes all choices | +0.203 |
| T10x makes the combat cards | +0.181 |
| only from turn 11 (48% of the cards) | +0.126 |
| only against 9 or more cards (49%) | +0.115 |
| only at 50 life or less (37%) | +0.104 |
| only on turns 1 to 5 (26%) | +0.041 |
| a fifth of its high blocks taken away | +0.010 |
| a fifth of its dodges taken away | +0.013 |

T's side: as BalBasBeta T r2 wins 0.193 against T3x, T r12 0.525. With r12's combat cards alone r2 wins 0.515; from turn 11 only, 0.406; with 10 or more cards in hand only, 0.354. Its mix: slow throws 0.10 to 0.15, dodges 0.25 to 0.21, attacks above speed 10 0.11 to 0.07. With 10 or more cards on its own turn, from turn 5, slow throws go from 0.11 to 0.22. 0.253 of its odds moved.

## Read
1. It is where, not how often: held. 0.415 moved (bar 0.4), mixes 0.08 apart (bar 0.1), and thinning high blocks or dodges gains 0.010 and 0.013 (bar 0.03).
2. The cards carry it: held, 89% (bar 70%).
3. No situation stands out: failed narrowly. At 50 life or less the gain is 1.53 times what its share of the cards would give (bar 1.5), from turn 11 1.45 times. The later part of the game counts most.
4. T closed the gap the same way: held. Its cards alone bring 97%, with its mix changed by 0.08.

T3x keeps its high blocks for the other's turn and dodges on its own; T10x turns that round and attacks more late on the other's turn. T's answer to T3x was mostly more slow throws, which beat blocks and dodges, late and with full hands.

Limits: the card BalBasBeta really played is not in the records, so whether T10x meets the right card more often is inferred from its wins. T r2 to r12 is ten rounds of training against many opponents, not only against T3x. One pair of exploiters, one character.
