# How far are the nets from the best mix of opening cards in one combat?
Date: 2026-12-25
Jobs: 0419c-combat-gap, 0419c2-combat-gap

## Setup
317 positions from games of T r14 against itself, each at one combat (the 1st to the 8th). Both players' hidden cards are redrawn 24 times, evenly over what the other cannot rule out, and every pair of opening cards of every pair of hands is played out; T r14 makes the combo and defence choices and prices the state afterwards. The table is a small game of its own (`Yomi.ReplayReview --combat`, `python/combat_gap.py`).
For a net's odds on that table: what the best reply wins above even in one combat, taking both seats in turn, the reply picked on half of the opponent's hands and scored on the other half. The solved mix is attacked by hands it was not solved for. 0419c stopped at the start on a wrong setting; 0419c2 is the same job. The nets below the first five were added by hand afterwards on the same tables (their odds only, no hypothesis written down first).

## Result
In points of win chance for one combat (standard error of a net about 0.2; the differences are paired and much surer).

| net | best reply | more than against the solved mix | its cards against T r14's |
|---|---|---|---|
| U r12 | 4.54 | 6.29 | +0.44 |
| U r7 | 4.57 | 6.33 | +0.20 |
| U r1 | 4.77 | 6.53 | -0.31 |
| T r14 | 4.81 | 6.57 | 0 |
| T r17 | 4.82 | 6.57 | +0.28 |
| T r8 | 4.88 | 6.64 | -0.45 |
| D r56 | 4.99 | 6.75 | -0.56 |
| D r39 | 5.08 | 6.84 | -1.29 |
| D r30 | 5.21 | 6.97 | -1.08 |
| E r25 | 5.43 | 7.19 | -0.64 |
| E r23 | 5.52 | 7.28 | -0.57 |
| T r8 at temperature 1.5 | 4.68 | 6.44 | -0.49 |
| every card in hand equally often | 4.72 | 6.48 | -1.77 |
| T r14's favorite card every time | 4.98 | 6.74 | +0.04 |
| solved mix | -1.76 | 0 | +0.77 |

Next to the new exploiters (mean win rate of the last 500 of 3,000 iterations, from E r25 and F r25):

| net | new exploiters | best reply in one combat |
|---|---|---|
| U r7 | 0.470 | 4.57 |
| U r1 + 500 iterations, normal pull | 0.476 | 4.70 |
| T r8 | 0.500 | 4.88 |
| D r56 | 0.518 | 4.99 |
| U r1 + 500 iterations, no pull | 0.521 | 5.22 |

- The order is the same for all five (correlation 0.96). The two nets from the pull test differ by 0.53 (se 0.15), though the one without pull is the stronger one against most opponents.
- Loop U against T: U r7 is 0.31 below T r8 (se 0.10), U r12 0.28 below T r17 (se 0.11). U r12 and U r7 do not differ (-0.04, se 0.07), nor do T r17 and T r8 (-0.06, se 0.09).
- The gap to the solved mix is about the same in every combat of the game (5.4 to 7.5 for T r14) and smaller only when a player is nearly dead.
- With a given hand the solved mix is as one-sided as the nets (its favorite gets 89% of the odds, T r14's 84%), but it is often another card: 61% of the odds differ. Over all hands it plays more throws (15.7% against 13.4%), dodges (10.1 against 8.0), high blocks (11.8 against 9.5) and gem bursts (6.9 against 4.6) and fewer attacks A, Y and Z (16.3 against 22.7).

## Read
The hypothesis held: 6.6 points where 3 were asked for, and D r39 above T r8 (0.20, se 0.15, so only just), U r7 below T r8. Against new exploiters the measure gives the same order in under a minute for another net, where an exploiter pair takes three to four hours. It is a yardstick worth using, not yet a proven one: five nets, and all tables come from one net.
Training has closed little of the distance: from E r23 to U r12 the gap to the solved mix goes from 7.3 to 6.3 points. An even mix is no easier to exploit than the nets, it only loses more to them. So the nets have learned to beat each other's cards much more than to be hard to beat.
The mix that is hard to exploit comes from different cards with different hands, not from spreading the odds with one hand, which fits 0418s.
Limits: hands are redrawn evenly, not by what the player would still be holding; the price of a state is T r14's opinion, and a reply can live on its errors; only the opening card is solved; the best reply is understated (the solved mix comes out below even), so the distances between nets mean more than the levels.
Next: the same with D r56 as the net that plays and prices (1225-combat-gap-d56). Then: whether a net trained toward solved combats gets harder to exploit.
