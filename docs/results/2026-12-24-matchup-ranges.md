# How far do exploiters open each matchup?

Date: 2026-12-24
Jobs: 0418q-matchup-limits

## Setup
T r8 and D r56, each against four exploiters (two new ones of 3,000 iterations, the island's newest, D's strong one of round 49), 196,608 deals an exploiter, about 400 a matchup (standard error 0.025). A matchup's range for A against B: from what our net still wins with A when an exploiter plays B, to what an exploiter wins with A against our net. The strongest exploiter counts cell by cell, and the tighter of the two nets. With gems: a fitted model over all 17,424 cells (about 11 deals each), and the value of the 6x6 gem game.

## Result
| | Mean width | 10th to 90th percentile | Lopsided in self-play (over 60:40) | Favorite holds over the range, 2 standard errors to spare |
|---|---|---|---|---|
| T r8 | 0.347 | 0.229 to 0.479 | 75 of 231 | 5 |
| D r56 | 0.318 | 0.214 to 0.436 | 68 | 8 |
| Both | 0.292 | 0.187 to 0.397 | 71 | 10 |
| Both, best gems (model) | 0.280 | | | 26 of 231 without a margin, 3 with 0.05 to spare |

- Best gems, 0.05 to spare: Rook over Gwen (0.63 to 0.81), Midori over Gwen (0.56 to 0.74), Troq over Gwen (0.56 to 0.79).
- Widest by character, best gems: BalBasBeta 0.40, River 0.36, Gloria 0.33. Narrowest: DeGrey 0.20.
- Which exploiter sets the limit (of 484 cells): the island's own newest 463 for T and 341 for D; round 49's 20 and 141; the two new ones of 3,000 iterations 1 and 2.
- Gem pairs lower the held-out log-loss from 0.6764 to 0.6744; the gem moves a matchup's middle by 0.038 (standard deviation).

## Read
- Held: the widths (0.25 to 0.45); a tenth of the lopsided matchups keep their favorite with both nets together (10 of 71; T alone 5 of 75 does not); BalBasBeta is widest; both gem predictions.
- Did not hold: combining the nets should narrow a range by at most 0.05. For T it is 0.055 (D 0.026).
- New exploiters of 3,000 iterations are too weak for this use. The islands' long-running ones set nearly every limit.
- These are ranges against our exploiters, not proven limits: a stronger exploiter widens them. A favorite that holds here holds only so far.
- Corrected on the way: the job's own summary said 16 matchups with best gems. The gem game's solver had stopped too early, up to 0.04 low. matchup_limits.py now uses more steps; the numbers here are from the rerun on the same games.
