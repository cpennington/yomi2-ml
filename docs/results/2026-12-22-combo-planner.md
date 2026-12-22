# Does an exact combo planner beat the nets' own combos?

Date: 2026-12-22
Jobs: 0409b-combo-planner

## Setup
E round 25 and D round 47 play 16,384 games each against Hard and against D round 43 (python/combo_eval.py). In the combo phases the net's choice is kept, or replaced by the planner's (src/Yomi.Headless/ComboPlanner.cs) counting life only, or by the planner with the ledger's prices for cards, meter, knockdown and the edge. The same deals in every arm; gains are paired differences.

## Result
| net | opponent | own combos | life only | ledger prices |
|---|---|---|---|---|
| E r25 | Hard | 0.768 | -0.014 (0.004) | -0.008 (0.004) |
| E r25 | D r43 | 0.387 | -0.002 (0.005) | +0.007 (0.005) |
| D r47 | Hard | 0.802 | -0.014 (0.004) | -0.007 (0.004) |
| D r47 | D r43 | 0.561 | -0.009 (0.005) | +0.003 (0.005) |

Standard errors in brackets. Mean of the four: life only -0.010, ledger prices -0.001.

## Read
The hypothesis held for the ledger arm (within 0.01 in all four) and in three of four pairs for life only (worse by 0.005 or more; E against D r43 was -0.002). The planner misses its bar of +0.01, so it is not used as a teacher for the combo head: the nets' combos are about as good as this planner's.

Ledger prices beat life only by 0.005 to 0.012 in all four pairs, so what a combo leaves behind (cards, meter, knockdown) matters and the prices point the right way. The planner uses one set of average prices; a better plan would need prices that depend on the state, and this does not rule out a gain from those.
