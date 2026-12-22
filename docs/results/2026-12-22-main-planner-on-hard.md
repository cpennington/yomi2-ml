# Does looking ahead improve the choices between combats? On top of Hard

Date: 2026-12-22
Jobs: 0409c-main-planner

**Superseded (2026-12-22, job 0410a): these gains are inflated. With the random stream fixed the two-combat planner gains 0.184, not 0.310 (2026-12-22-main-planner-on-nets.md).**

## Setup
For every legal move between combats, 16 copies of the game with the unseen cards redrawn are played on by the built-in AI for both sides (a tenth of the moves random) through the next one or two combats, and the state after them is scored with the ledger's prices (src/Yomi.Headless/MainPlanner.cs). Hard's own move is replaced only when another beats it by two standard errors. Openers and combos stay Hard's. 1,600 games an arm against Hard, paired with Hard against Hard on the same deals.

## Result
| looks ahead | win rate | gain | standard error |
|---|---|---|---|
| two combats | 0.810 | +0.310 | 0.014 |
| one combat | 0.771 | +0.271 | 0.015 |

About 0.76 s a game on 16 processes for two combats, 0.41 s for one.

## Read
The hypothesis held: far above 0.03, and two combats beat one, by 0.039 (Cale's point about resources refreshing at the turn change). Hard's choices between combats are weak, and planning there alone is worth as much against Hard as all of a net's training (E r25 0.768, D r47 0.802 on other deals).

Two reasons not to read this as strength in general. The simulated opponent is the built-in AI, which is also the real one here, so the planner predicts it almost perfectly. And the copies kept the real game's random number state, so a few random effects (random discards, reshuffles) could be known in advance. The second is fixed for the next job, which also reruns this arm.
