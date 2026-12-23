# The look-ahead planner without knowing the opponent's net

Date: 2026-12-22
Jobs: 0412a-main-planner-self

## Setup
As job 0411a with two combats (16 copies per move, unseen cards redrawn, two standard errors), but the player's own net plays both seats of the copies, so the planner knows nothing about the opponent's net (YOMI_MAIN_PLANNER=net:2,16,2,2). D round 47 and E round 25 against D round 43 and F round 25, 2,048 games per arm, paired with the net's own choices.

## Result
| player | opponent | own choices | planner | gain | gain with the opponent's net known (0411a) |
|---|---|---|---|---|---|
| D r47 | D r43 | 0.571 | 0.736 | +0.165 | +0.192 |
| D r47 | F r25 | 0.630 | 0.681 | +0.051 | not run |
| E r25 | D r43 | 0.380 | 0.486 | +0.106 | +0.197 |
| E r25 | F r25 | 0.578 | 0.625 | +0.046 | not run |

Standard error of each gain about 0.014. The job ran twice by mistake (the supervisor could not move a finished job over an older file of the same name); the figures are from the second run, and the first run's were overwritten.

## Read
The hypothesis (+0.10 in every pairing) failed: only the two pairings against D round 43 reached it. All four gains are more than three standard errors above zero, so the planner improves play without knowing the opponent, but by an amount that depends on the opponent. The two gains against F round 25 sit at the +0.05 line under which the planner was to count as mostly exploiting a known opponent; that reading is neither confirmed nor excluded here.

Knowing the net was worth about 0.09 to E against D round 43 and about 0.03 to D, whose own net is a later version of that opponent. Against F the known-opponent gain was never measured, so the small gains there may come from a wrong model of F or from F leaving less to gain. Job 0413a measures it.

Before the planner's choices are used as a teacher, that question should be settled. The planner at play time does not depend on it.
