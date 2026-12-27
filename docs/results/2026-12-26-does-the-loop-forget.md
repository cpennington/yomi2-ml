# Does loop U forget old exploits, or go round in a circle?
Date: 2026-12-26
Jobs: 1227ja-loop-memory

## Setup
U's mains of 19 rounds, from round 0 (T r8) to 30, against 11 exploiters: seven of its own line, which stay in its opponent pool, and four that never joined it (trained against U r7 and U r16 held fixed, from E r25 and F r25). Three of its own attacked one character; those also meet mains that play only that character. Six gems, 1,024 games a pair, standard error 0.016. The numbers are the main's win rate.

## Result

| exploiter | r0 to r5 | near its target's round | r26 to r30 |
|---|---|---|---|
| own, r1 | 0.48 | 0.44 | 0.65 |
| own, r7 | 0.35 | 0.42 | 0.67 |
| own, r12 (Rook) | 0.44 | 0.48 | 0.66 |
| own, r14 | 0.36 | 0.42 | 0.62 |
| own, r19 (Onimaru) | 0.46 | 0.52 | 0.62 |
| own, r23 | 0.41 | 0.47 | 0.55 |
| own, r27 (BalBasBeta) | 0.51 | 0.51 | 0.54 |
| never practised, against r7, from E | 0.53 | 0.50 | 0.61 |
| never practised, against r7, from F | 0.56 | 0.56 | 0.63 |
| never practised, against r16, from E | 0.58 | 0.54 | 0.56 |
| never practised, against r16, from F | 0.63 | 0.56 | 0.61 |

Main playing only the attacked character:

| exploiter | r0 | r5 | r11 | r17 | r23 | r27 | r30 |
|---|---|---|---|---|---|---|---|
| r12, Rook | 0.37 | 0.39 | 0.42 | 0.63 | 0.71 | 0.72 | 0.70 |
| r19, Onimaru | 0.34 | 0.29 | 0.28 | 0.30 | 0.56 | 0.65 | 0.68 |
| r27, BalBasBeta | 0.31 | 0.29 | 0.25 | 0.24 | 0.24 | 0.33 | 0.53 |

## Read
No forgetting: against no exploiter do rounds 26 to 30 lie more than 0.011 below the best earlier stretch, also not against the four it never practised against. Against the two trained on r7 it even gained 0.07 to 0.11 without meeting them.
Not a circle: against its own later exploiters (r14, r19, r23, r27) the early mains do worse, not better, than the net each was trained against (0.06, 0.06, 0.07 and 0.01 worse). The hypothesis named two or more the other way round. This differs from island D, whose later exploiters lost to its early nets.
There is some opening of new holes: the two exploiters of r16 do 0.04 and 0.07 better against r16 than against the early mains, and with BalBasBeta U got worse from 0.31 to 0.24 before anyone attacked it. Part of the first may be the exploiter fitting the habits of the net it was trained on.
The clearest finding is another one. The weaknesses with single characters were there from the start and stayed, for 12, 19 and 27 rounds, until an exploiter attacked that character. Then they closed within 5 to 10 rounds. General training does not close them. In 30 rounds three of 22 characters had their turn. So the flat number of new exploiters from round 7 to 16 fits a net with many old holes left, of which a new exploiter always finds one.

Limits: one loop; exploiters of about this strength; single characters tested only where the loop had picked them, so nothing here says how many others are as weak.
