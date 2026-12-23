# How much would seeing the hidden cards be worth?
Date: 2026-12-21
Jobs: 0391-0392

## Setup
Written up on 2026-12-23 from the stored results.

E round 25 trains on for 600 iterations against D round 43 held fixed, with the exploiter recipe, seeds 1 and 2 (`scripts/oracle_control.sh`). Hidden: the inputs of every real run. Seen: the net also gets the hidden columns, which are the opponent's hand, their face-down card, and the next three cards of both decks. Win rate against the target every 10 iterations (1,024 games each), averaged per window.

## Result
| Arm, seed | start | 1-100 | 101-200 | 201-300 | 301-400 | 401-500 | 501-600 |
|---|---|---|---|---|---|---|---|
| Hidden, 1 | 0.372 | 0.424 | 0.443 | 0.463 | 0.462 | 0.477 | 0.473 |
| Hidden, 2 | 0.387 | 0.434 | 0.440 | 0.459 | 0.466 | 0.471 | 0.474 |
| Seen, 1 | 0.358 | 0.725 | 0.819 | 0.830 | 0.845 | 0.843 | 0.858 |
| Seen, 2 | 0.395 | 0.731 | 0.815 | 0.825 | 0.842 | 0.845 | 0.850 |

Against Hard AI over the last ten readings: hidden 0.733 and 0.740, seen 0.954 and 0.948.

## Read
The log entry set no number to beat; it asked for the gap. The gap is 0.38 for both seeds, and most of it is there after 100 iterations.

This is a ceiling, and a loose one. The seen net knows the card already chosen face down and the coming draws, which no amount of inference gives, so it can answer a choice that a real player has to guess. The test shows that hidden cards decide most of what is left to win against D, and that the training setup finds an advantage quickly when the inputs contain one. It does not show how much of the 0.38 better reading of the opponent's hand could recover. An arm that sees the hand but not the face-down card or the decks would bound that more tightly; it has not been run.
