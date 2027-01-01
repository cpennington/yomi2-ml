# Neither a smaller exploiter share nor more games stops U's small loss

Date: 2026-12-31
Jobs: 1297a-more-games

## Setup
U round 85's main again from round 84's net, with Vendetta's exploiter, three seeds for each arm:
- base: 2,048 games an iteration, 30 % for the exploiter, 1,000 iterations (today's setting)
- more: 2,926 games, 30 %, 780 iterations (an iteration took 29 % longer in the pilot, so equal time)
- less: 2,048 games, 15 %, 1,000 iterations

Then the sealed panel (plain mean, 4,096 games a seat), U's 14 exploiters, and the twelve nets that were never in U's pool (8,192 games a pair).

## Result
| | start | base | more | less |
|---|---|---|---|---|
| sealed, plain mean | 0.6693 | 0.6653 | 0.6647 | 0.6646 |
| twelve outside nets | 0.6575 | 0.6540 | 0.6536 | 0.6553 |
| Hard AI | 0.875 | 0.875 | 0.870 | 0.876 |
| Vendetta's exploiter wins | 0.784 | 0.599 | 0.605 | 0.646 |
| the 13 older exploiters win | 0.354 | 0.350 | 0.354 | 0.349 |

Differences from base, standard errors over the three seeds:
- more: sealed -0.0006 (0.0008), outside -0.0004 (0.0016), Vendetta's exploiter +0.007 (0.007)
- less: sealed -0.0007 (0.0010), outside +0.0013 (0.0013), Vendetta's exploiter +0.047 (0.006)

## Read
The hypothesis did not hold for either arm: both were expected to end at least 0.002 higher on the sealed mean. Neither reaches the 0.006 needed to be proposed, so U keeps 2,048 games and 30 %.
The smaller share has a clear price, as expected (0.03 to 0.08): the exploiter falls by 0.138 instead of 0.185 in the same time.
All nine runs end below the start on the sealed mean, by 0.003 to 0.007, and on the outside nets by 0.000 to 0.006. So the small loss comes with this stretch of training at either share. Part of it can be selection: the start is a round's picked net.
Limits: one stretch, one exploiter, three seeds, 15 % as the lowest share. It does not say what causes the loss, and it does not test a main without any exploiter.
