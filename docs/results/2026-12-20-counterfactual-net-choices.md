# How good are a net's in-between choices against the other options?
Date: 2026-12-20
Jobs: none (run by hand: python/combat_credit.py collect with YOMI_CF_OUT, python/cf_net_analyse.py)

## Setup
E's round-25 main and D's round-43 main each played 1,024 games against Hard AI. At 8% of the net's in-between decisions (everything outside the combat openers) every legal option was played forward from the real game state (hidden hands included) to the end of the next combat, 6 repeats per option, builtin-AI continuation with 10% random moves (src/Yomi.Headless/Counterfactual.cs, `selfplay-serve --cf-out`; hub switches YOMI_CF_OUT, YOMI_CF_P, YOMI_CF_REPS, off by default). Score: damage dealt minus taken in that combat (life points), and the blocks plus dodges left in the net's hand at the next reveal. 1,578 decisions for E and 1,471 for D with a chosen option and 2 or more options.

## Result
| Net | Chosen vs average option (life) | Shortfall to best option | Chose the best | Random would | Blodge cards in hand, chosen vs average |
|---|---|---|---|---|---|
| E r25 | +0.61 | 2.76 | 50% | 30% | +0.02 |
| D r43 | +0.48 | 2.85 | 47% | 31% | +0.02 |

Main phase (12: done, exchange, power-up, gem storm, ability), the largest group (670 and 645 decisions): chosen vs average -0.14 (E) and -0.05 (D) life, shortfall 3.3 to 3.4, chose the best option 39% and 38% (random 33%). Other phases (card plays and selections, 21 to 31): chose the best 42% to 65% against 19% to 46% for random; phase 31 (card play after a combat result) is +3.6 / +3.0 life over average, mostly combo damage. Options differ by 0.5 blocks plus dodges between best and worst, and the nets' choices do not keep more of them than average.

## Read
The nets are well above random in card plays and selections, but in the main phase they are close to random by this measure: they pick the best of the main-phase options only a little more often than chance and give up about 3.4 life against the best branch, and they do not choose to keep blocks and dodges in hand more than average even though options differ in that. That matches the player feedback (poor choices between combat reveals, little exchanging for blodge). Caveats: damage to the end of the next combat under builtin-AI continuation is a short-horizon yardstick (it undervalues options kept for later), noise is about 2 life per option mean, and "chose the best" is inflated by ties. It supports training the main phase specifically (auxiliary head on branch outcomes, or search targets) and not changing the rest.
