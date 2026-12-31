# The passes before the learning steps in one, and an epoch's sizes read once
Date: 2026-12-31
Jobs: 1291b, 1291b2

## Setup
`onepass` works out the critic's values, the magnet's log-probabilities and the hand guesser's targets in one sweep over the used input columns. `steps` reads an epoch's minibatch sizes back once, not in every step. First a check on stored rows, then copies of W round 38's fourth league exploiter and U round 81's main, 50 iterations an arm, in the order base, steps, both, both, steps, base. The first job stopped after five arms; the second ran the other seven.

## Result
Seconds an iteration, first and second arm:

| | exploiter | main |
|---|---|---|
| base | 0.924, 0.934 | 1.322, 1.298 |
| steps | 0.925, 0.923 | 1.303, 1.299 |
| both | 0.876, 0.875 | 1.269, 1.259 |
| both against base | -5.8 % | -3.5 % |
| KL base | 0.0439, 0.0433 | 0.0146, 0.0153 |
| KL both | 0.0441, 0.0449 | 0.0151, 0.0146 |

The check passed: the magnet's KL from fp32 is the same as before, `steps` gives the same weights, and both together change an update no more than another order of the rows does.

## Read
The hypothesis held for onepass. steps alone gains nothing measurable and misses the rule by about a millisecond. Both went live, because onepass was only timed with steps and steps does not change the weights. The exploiter's KL in one arm sits at the edge of the 3 % bound, so it is worth a look in the live rounds.
