# The look-ahead planner against F with F's net known

Date: 2026-12-22
Jobs: 0413a-main-planner-known-f

## Setup
Job 0412a gained only 0.05 against F round 25 when the player's own net stood in for the opponent in the simulated games. This job repeats those pairings with F's own net in its seat of the copies (YOMI_MAIN_PLANNER=net:2,16,2, two combats, 16 copies per move, two standard errors), 2,048 games per arm, paired with the net's own choices.

## Result
| player | opponent | own choices | planner, opponent's net known | gain | gain with the player's own net as the model (0412a) |
|---|---|---|---|---|---|
| D r47 | F r25 | 0.661 | 0.824 | +0.163 | +0.051 |
| E r25 | F r25 | 0.587 | 0.765 | +0.178 | +0.046 |

Standard error of each gain 0.013 to 0.014. The two jobs' own-choice baselines are 0.630 and 0.661 for D, 0.578 and 0.587 for E.

## Read
The hypothesis (at least +0.10 for both nets) held. F leaves as much to gain as D round 43 does (+0.19 to +0.20 with the net known, job 0411a); a wrong model of the opponent costs about 70% of the gain against F. For E against D round 43 it cost about half, and for D against its own earlier round about a seventh.

So most of the planner's gain against an unrelated net comes from predicting that net. What is left without it, about 0.05, is the part that could be called better play in general. A teacher built on the player's own net would teach that part plus answers to its own habits. The next test draws the simulated opponent from several nets, none of them the real one.
