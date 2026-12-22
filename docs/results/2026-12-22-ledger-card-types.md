# Do card types have their own prices in the resource ledger?

Date: 2026-12-22
Jobs: none (CPU fits on recorded games: the rows of 0007-ledger, and training's ledger_rows)

## Setup
342,800 combat boundaries from 23,995 games of E round 25 against Hard and D round 43, and the newest 500,000 rows training logged. Logistic models of the game's winner, five held-out splits by game (by training step for the logged rows). Cards in my hand by type and speed; a reversal is an attack or throw above speed 10. A price is the coefficient over that of a point of life; the terms for the first, second and later copies are separate. The plus-minus is about one standard error, from the spread over the splits.

## Result
| type in my hand | E's games, 1st | 2nd | training rows, 1st | 2nd |
|---|---|---|---|---|
| full block | +6.0 (1.4) | +2.9 (5.9) | +7.8 (0.4) | -0.2 (1.3) |
| reversal | +3.4 (0.9) | +1.7 (0.7) | +4.5 (0.2) | +2.9 (0.2) |
| attack, speed 6 to 10 | +3.3 (0.5) | +3.3 (0.6) | not logged | |
| block | +2.9 (0.2) | +0.2 (0.4) | +0.7 (0.3) | +0.1 (0.1) |
| dodge | +2.4 (0.2) | +0.5 (0.6) | +4.0 (0.1) | +2.5 (0.2) |
| throw, speed 10 or less | +1.5 (0.4) | +0.6 (0.5) | not logged | |
| attack, speed 5 or less | +0.2 (0.2) | +0.5 (0.2) | not logged | |

Held-out log-loss on E's games: the ledger's 34 quantities 0.51830, with attacks and throws by type 0.51787, with copy terms too 0.51780; better in all five splits. On the training rows the copy terms alone gain 0.00007, also in all five splits. In the refit's own situation model, both additions gain 0.0010 (0.0007 to 0.0013 over three splits).

## Read
Types differ: a second block is worth about nothing, slow attacks close to nothing, attacks of speed 6 to 10 and reversals more than the average card. The gain in prediction is real but small next to the ledger's own over life alone (0.010 to 0.021). The two data sets disagree on the first block and on dodges, so the prices depend on who plays. These are associations: a player who still holds a block may not have needed it.

Training now logs the six new counts and the refit has the copy terms. The planners still use one price per card (investigation ledger-type-prices).
