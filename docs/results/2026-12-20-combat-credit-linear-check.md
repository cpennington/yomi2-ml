# Do the in-between decisions show up in the next combat's result? A linear check
Date: 2026-12-20
Jobs: none (run by hand: python/combat_credit.py, python/combat_credit_analyse.py)

## Setup
E's round-25 main and D's round-43 main each played 1,024 games against Hard AI (512 per seat), every decision recorded (about 60,000 each, 58 per game). A combat boundary is where the newest history slot of the encoder changes. For each combat: A = the inputs at the first decision after the previous combat, B = the inputs at the last decision before the opener (after the in-between decisions); the targets are the damage dealt minus taken (change of both life columns) and the result (won +1, lost -1). Ridge regression on the 2,515 public inputs, fitted on 70% of the games and scored on the rest.

## Result
| Net | Combats | In-between decisions per combat | Damage R^2: A / B / A+B | Result R^2: A / B / A+B |
|---|---|---|---|---|
| E r25 | 13,041 | 3.4 (none 36%, 1 to 2 15%, 3 or more 49%) | 0.229 / 0.151 / 0.244 | 0.011 / 0.015 / -0.001 |
| D r43 | 13,226 | 3.3 (none 37%, 1 to 2 16%, 3 or more 47%) | 0.224 / 0.162 / 0.230 | 0.015 / 0.020 / 0.005 |

Combats with 3 or more in-between decisions: damage R^2 0.30 / 0.23 / 0.31 (E), 0.27 / 0.17 / 0.28 (D); result R^2 0.02 to 0.03 for A and B.

## Read
About half of the combats follow a main phase (3 or more in-between decisions); 36 to 37% have none, which fits the rule that a main phase comes only every other combat. The combat's result (won or lost) is almost unpredictable from either state with a linear model (R^2 0.01 to 0.03), so a result-based reward for the in-between decisions would carry very little signal per decision. Damage is partly predictable (0.23), but from the state before the choices (A) at least as well as after them (B), so this check does not show the in-between choices improving the prediction. That does not show they don't matter: a linear model on correlational data cannot see a choice's effect, and the damage is mostly set by life, meter and the cards held before the choices. The counterfactual test (branch each option from the same hidden hand and roll out to the next reveal) is the one that answers it.
