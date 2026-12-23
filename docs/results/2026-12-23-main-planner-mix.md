# The look-ahead planner with four nets standing in for the opponent

Date: 2026-12-23
Jobs: 0414a-main-planner-mix

## Setup
Two combats ahead, 16 copies per move, two standard errors, as in jobs 0411a to 0413a. In the copies the opponent's seat is played by I round 18, J round 45, H round 8 and R round 13, four copies each (YOMI_MAIN_PLANNER=net:2,16,2,3,4), so the planner never uses the real opponent's net. 2,048 games per arm, paired with the net's own choices. Before it, a check with F's own net as the only stand-in, 512 games.

## Result
| player | opponent | own choices | planner, four stand-ins | gain | player's own net as the model (0412a) | opponent's net known (0411a, 0413a) |
|---|---|---|---|---|---|---|
| D r47 | D r43 | 0.571 | 0.587 | +0.017 | +0.165 | +0.192 |
| D r47 | F r25 | 0.659 | 0.706 | +0.047 | +0.051 | +0.163 |
| E r25 | D r43 | 0.401 | 0.452 | +0.051 | +0.106 | +0.197 |
| E r25 | F r25 | 0.588 | 0.662 | +0.073 | +0.046 | +0.178 |

Standard error of each gain about 0.014. The check gave D r47 against F r25 +0.102 (standard error 0.025), where 0413a had +0.163 (0.013): 2.2 standard errors apart. The win rates with the planner agree (0.803 and 0.824); the own-choice baseline of the 512 games was high (0.701 against 0.661). The first run of the job stopped before any result on a missing counter and is not used.

## Read
The hypothesis (+0.10 in every pairing) failed; no pairing reached it. Four stand-ins gain 0.047 on average, less than the player's own net as the model (0.092) and far less than the real net (0.183). Against F the two gains lie on both sides of the +0.07 line set beforehand (0.047 and 0.073, mean 0.060).

So about three quarters of the planner's gain comes from predicting the particular opponent, and mixing other nets does not recover it. What holds against any opponent is about 0.05. By the rule set before the run the planner is dropped as a teacher: its choices would mostly teach answers to whichever nets play the copies. It stays usable at play time, where about 0.05 is the gain to expect against an opponent it does not know.

Limits: two opponents, one set of four stand-ins, and 16 copies per move; more copies might raise the part that does not depend on the opponent. A person is not a net, so the gain against people is not measured.
