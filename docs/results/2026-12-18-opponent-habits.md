# Can an opponent's habits be learned within a set and exploited?
Date: 2026-12-18
Jobs: 0296, 0297, 0310, 0330

## Setup
Written up on 2026-12-23 from the stored job logs. Three jobs are on the mini-game, where the exact equilibrium and best response are known; the score is the share of the possible gain over the equilibrium that is captured, in sets of 12 games.
- 0296: the in-context transformer again, with 600 randomly tilted training opponents (0254 had 200).
- 0297: no network; after 3, 6 or 11 observed games (random samples) an estimate of the opponent, then the best response. Either one weight per action ("tilt") or free per situation ("free").
- 0330: opponents that play yomi levels; the learner infers the level from the observed moves.
- 0310, full game: 18 nets with tilted policy heads (the then latest mains of E, F and J, six each) and their untilted sources; a 100-iteration exploiter against each.

## Result
0296: nothing captured by the end, on training opponents (-0.17 to +0.08 over the 12 games) or held-out ones (-0.05 to +0.07).

0297, share captured:

| opponents | tilt, 3 games | 6 | 11 | free, 11 games |
|---|---|---|---|---|
| training | +0.21 | +0.23 | +0.40 | +0.05 |
| held out | +0.16 | +0.30 | +0.38 | +0.23 |

0330, share captured after 11 games:

| opponents | counting moves | inferring the level | both |
|---|---|---|---|
| on the learner's list | +0.27 | +0.97 | +0.97 |
| flawed, not on the list | +0.19 | +0.08 | +0.18 |
| other held-out bases | +0.28 | +0.22 | +0.31 |

0310: exploiters gained 0.069 on average against the tilted nets and 0.058 against the three untilted ones (single runs, noise about 0.03 each). The tilted nets stayed within 0.04 of even against their sources.

## Read
A set of 12 games holds enough information to exploit habits that were never seen in training (0297), but the transformer does not learn to do it, and a wider training family does not help (0296). Inferring which known type the opponent is works almost perfectly when the type is on the list and poorly when it is not (0330).

In the full game stage 0 missed its bar: tilted nets had to give exploiters at least 0.05 more than untilted ones, and gave 0.011. The tilts hardly changed how the nets play, so this says that logit tilts are a poor way to make opponents with habits, not that habits can not be exploited.

Since then the planner has shown what predicting the opponent is worth in the full game: +0.16 to +0.18 against F round 25 with its net known, +0.05 with the planner's own net as the guess (0412a, 0413a). Proposed next: no new network, but a library of our nets, the one that explains the opponent's moves best playing the opponent's seat in the planner's copies, tested on nets left out of the library.
