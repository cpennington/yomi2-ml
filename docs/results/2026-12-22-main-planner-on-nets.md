# Does the look-ahead planner improve the nets' choices between combats?

Date: 2026-12-22
Jobs: 0410a-main-planner-nets

## Setup
The planner of 0409c (two combats ahead, 16 repeats, both simulated players the built-in AI, a move replaced only when another is better by two standard errors) makes the choices between combats for E round 25 and D round 47 against D round 43: 2,048 games each, paired with the nets' own choices. Then the planner on Hard against Hard again, 800 games, after two changes: the simulated games no longer share the real game's random number state, and the planner may not pick moves that only step back (cancel, undo, toggle).

## Result
| player | opponent | own choices | with the planner | gain | standard error |
|---|---|---|---|---|---|
| E r25 | D r43 | 0.407 | 0.411 | +0.003 | 0.015 |
| D r47 | D r43 | 0.553 | 0.546 | -0.007 | 0.014 |
| Hard, both changes | Hard | | 0.684 | +0.184 | 0.021 |
| Hard, 0409c, before them | Hard | | 0.810 | +0.310 | 0.014 |

## Read
Refuted: +0.03 was expected for each net and neither gains. A true gain of 0.03 is about two standard errors away for E and more for D.

The planner does help Hard against Hard, but by 0.18, not 0.31, so 0409c was inflated. Knowing the coming random draws is the likely cause; the step-back rule changed at the same time, so the two are not separated. 0409c's comparison of two combats against one (+0.039) came from the same flawed version and has to be measured again before it counts.

So playing options forward with the built-in AI predicts that AI well and nets badly. This fits the earlier attempt to teach the nets from such rollouts (2026-12-20-cf-det-distill.md): more agreement with the "best" option, and a lower panel score. Rollouts by the built-in AI should not be used as a teacher for the nets.
