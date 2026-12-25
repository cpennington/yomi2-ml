# Does mixing more make a net harder to exploit?
Date: 2026-12-25
Jobs: 0418s-mix-more

## Setup
T round 8 with its odds flattened (python/soften.py: every score divided by the temperature 1.25, 1.5 or 2, no training). First direct games, 4,096 a pair, against T r8 and T r14 and four exploiters: three from island T and the new one that was trained against T r8. Then a new exploiter against the net at 1.5: from E r25, 3,000 iterations, seed 1, the same run that eh-t8-from-e-s1 is against T r8 itself.

## Result
Win rate of each net (standard error 0.008):

| net | T r8 | T r14 | T8x | T10x | T14x | the new exploiter of T r8 |
|---|---|---|---|---|---|---|
| T r8 | 0.498 | 0.406 | 0.349 | 0.283 | 0.365 | 0.488 |
| 1.25 | 0.502 | 0.395 | 0.354 | 0.293 | 0.372 | 0.500 |
| 1.5 | 0.493 | 0.395 | 0.348 | 0.289 | 0.354 | 0.478 |
| 2 | 0.478 | 0.374 | 0.348 | 0.283 | 0.348 | 0.464 |

New exploiter, mean win rate per 500 iterations:

| target | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| T r8 | 0.438 | 0.469 | 0.487 | 0.506 | 0.514 | 0.524 |
| T r8 at 1.5 | 0.447 | 0.480 | 0.493 | 0.501 | 0.510 | 0.524 |

## Read
The hypothesis failed: the exploiter ends at 0.524 against both. Flattening every choice costs little up to 1.5 (0.493 against T r8, where 0.45 to 0.49 was expected) and hides nothing. Exploiters that already existed do no worse against the flatter nets either, so they do not live on the net's most predictable picks.
A guess at why: flattening keeps the order of the options and moves odds toward all of them alike, the bad ones too. It cannot repair a position where the net values the options wrongly, and that is what is left to explain what exploiters win. It does not rule out that a mix aimed at particular positions helps.
Limits: one pair of runs, one net, one strength; differences under 0.02 would not show.
What follows: no higher entropy bonus for the mains. The one-combat solver is next: it shows in which positions the mix is wrong, and by how much.
