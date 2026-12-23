# Does the in-game bot's planner mode help against Hard?
Date: 2026-12-23
Jobs: 0415a-planner-vs-hard

## Setup
D round 39, the net packaged with the bot, against Hard AI, with its own choices and with the planner as the bot runs it: two combats, 16 copies a move, two standard errors, its own net on both seats of the copies. 2,048 games an arm, paired on the same deals.

## Result
| arm | win rate | gain | standard error |
|---|---|---|---|
| own choices | 0.764 | | |
| planner | 0.763 | -0.001 | 0.012 |

The planner was at work: the size of the paired error means that about three games in ten ended differently.

## Read
The hypothesis (+0.03 to +0.08) failed: no gain, and a true gain above about +0.02 is unlikely. It is not clearly below zero either.

The gain shrinks with the distance between the opponent and the net that stands in for it: +0.11 to +0.17 against D round 43, +0.05 against F round 25 (own net as the model, 0412a), nothing against Hard. A person is also unlike the net, so there is no evidence that the mode makes the bot stronger against people. It stays off by default, and the how-to no longer calls it stronger.

One doubt is left: this is the first run with a built-in opponent replaced by a net in the copies, so a fault there would look the same. Job 0417a runs the same games with Hard itself playing its seat in the copies.
