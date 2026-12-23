# Does the in-game bot's planner mode help against Hard?
Date: 2026-12-23
Jobs: 0415a-planner-vs-hard, 0417a-planner-knows-hard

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

One doubt was left: this was the first run with a built-in opponent replaced by a net in the copies, so a fault there would look the same. Job 0417a ran the same set-up with Hard itself playing its seat in the copies:

| arm | win rate | gain | standard error |
|---|---|---|---|
| own choices | 0.755 | | |
| planner, Hard known | 0.856 | +0.101 | 0.011 |

Its hypothesis (at least +0.08) held. The planner works with a built-in opponent, there was a lot to gain, and the zero comes from expecting the net's play from an opponent that plays otherwise. The arm knows its opponent exactly, so it is no estimate of the bot's strength. What it shows is the price of a wrong model: about ten points against Hard. (The arms without the planner differ by 0.009 between the two runs, which is within chance.)
