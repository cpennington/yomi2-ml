# Does a planner that keeps an answer of each kind play better?
Date: 2026-12-23
Jobs: 0418a-planner-tools

## Setup
The look-ahead planner values the hand that is left after two combats. Three ways to price it: the ledger's prices, one refitted flat price a card, and prices by kind of card, where holding at least one block, dodge, throw or reversal has a value of its own. D round 47 with its own net as the model of the opponent, 16 copies a move, two standard errors, 2,048 games an arm and opponent, paired on the same deals.

## Result
Win rate, with the gain over the net's own choices (standard errors 0.012 to 0.015):

| opponent | own choices | ledger prices | flat price | prices by kind |
|---|---|---|---|---|
| Hard | 0.789 | 0.792 (+0.003) | 0.791 (+0.002) | 0.795 (+0.007) |
| F round 25 | 0.647 | 0.683 (+0.036) | 0.667 (+0.020) | 0.690 (+0.043) |
| R round 13 | 0.555 | 0.608 (+0.053) | 0.632 (+0.077) | 0.621 (+0.066) |

Against the ledger's prices, over the three opponents: prices by kind +0.008 (standard error 0.008), flat price +0.002 (0.008).

## Read
The hypothesis (prices by kind at least +0.02 over the ledger's) failed: +0.008 is below the 0.01 that was set to refute it. It is within one standard error of zero, and a true gain of 0.02 is unlikely but not excluded. The lead over the flat price is about 0.005, so there is no sign that variety matters to the planner beyond the price level.

This does not say that keeping answers is worthless. It says that a fixed price for each kind adds little on top of two combats of look-ahead. The prices are also associations, not effects, and they do not know the situation.

Against Hard the planner again gains nothing with any prices (+0.002 to +0.007), as in 0415a; with Hard itself in the copies it gained +0.101 (0417a). The model of the opponent matters far more than the prices. Against the two league nets the planner gains 0.02 to 0.08 with any of them.

Decision: the in-game planner keeps the ledger's prices.

The log has many "capped turn budget" lines, from two deals against Persephone where a turn passed 50 moves; the built-in AI finished those turns.
