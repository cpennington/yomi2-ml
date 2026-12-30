# The compact rules engine plays the Hard AI's games too: iterations 10 % shorter

Date: 2026-12-30 (run 2026-12-29)
Jobs: 1231u-engine-hard-ai

## Setup

A copy of U round 62's main stage from its own start net, 100 iterations an arm, evaluated every 20, in the order base, new, new, base. Hub 015bc35, rules engine 1d6bfe4 (interface version 2), engine on in all arms with one game in 200 played again by the old engine. In base the Hard AI's games (8 %) go to worker processes (`YOMI_ENGINE_HARD=0`); in new the engine plays them.

## Result

Means over iterations 10 to 100.

| | base 1 | base 2 | new 1 | new 2 |
|---|---|---|---|---|
| mean iteration, s | 1.870 | 1.839 | 1.665 | 1.660 |
| median iteration, s | 1.713 | 1.689 | 1.602 | 1.609 |
| play, s | 1.509 | 1.463 | 1.251 | 1.257 |
| update, s | 1.643 | 1.647 | 1.551 | 1.545 |
| decisions per iteration | 192,213 | 192,555 | 192,502 | 192,526 |
| KL | 0.0119 | 0.0116 | 0.0117 | 0.0116 |
| entropy | 0.1664 | 0.1645 | 0.1662 | 0.1648 |
| win rate against the Hard AI (running average) | 0.8848 | 0.8847 | 0.8812 | 0.8808 |

The mean iteration is 10.3 % shorter, play 15.6 %, update 5.9 %. Both new arms are faster than both base arms. No engine error, and no difference in the games played again.

## Read

The hypothesis holds on the rule: the iteration is not longer, decisions are within 0.1 %, and KL, entropy and the Hard AI win rate are within 3 standard errors. Play is inside the predicted 5 to 20 %. The iteration gained more than the predicted 5 % at most, because the update got shorter too; probably the worker processes competed with it for the CPU, which was not measured.

The Hard AI win rate is the closest call: 0.004 lower, 2.6 standard errors. It is a running average, so its values are not independent and that number of errors is only rough. The same games from the same seeds end the same in both engines (python/hub_engine_same.py, 1,536 games with a Hard AI seat), so a weaker or stronger Hard AI is not a likely cause. Watch this number in the first live round.
