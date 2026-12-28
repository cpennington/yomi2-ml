# How alike the three loops play
Date: 2026-12-28
Jobs: 1230d-loop-similarity

## Setup
Cale: "Can we estimate how similar play is between the three looping islands?" `python/loop_similarity.py` puts U r50, W r13 and X r13 (and U r46, U r30, W r10, W r0, X r0), all as six-gem copies, to the same 246,003 positions with a choice from 4,608 games, 67,063 of them combat cards. "Odds moved" is the part of one net's choice odds that must move to give the other's. Then eight exploiters play the current net of every loop: three general ones and five trained on one character.

## Result
Combat cards:

| pair | odds moved | same favorite | the starting nets of the two loops | head to head (1,536 games) |
|---|---|---|---|---|
| U r50, W r13 | 0.438 | 54% | 0.475 (U r30, W r0) | 0.610 |
| W r13, X r13 | 0.497 | 48% | 0.528 (W r0, X r0) | 0.627 |
| U r50, X r13 | 0.528 | 45% | 0.550 (U r30, X r0) | 0.665 |
| U r50, U r46 | 0.085 | 91% | | |

Over all positions: 0.260, 0.408, 0.412 and 0.038. The use of each kind of card is nearly the same in the three: no kind differs by more than 0.02 of the choices. Between characters the difference hardly varies (U and W: 0.41 to 0.48).

General exploiters against the current nets: U r31's 0.400 (U), 0.367 (W), 0.416 (X); W r1's 0.328, 0.418, 0.518; X r1's 0.278, 0.326, 0.409.

Single-character exploiters, win rate minus the net's own with that character:

| exploiter | its victim | U r50 | W r13 | X r13 |
|---|---|---|---|---|
| U r44, Argagarg | +0.382 | -0.069 | +0.024 | +0.003 |
| U r48, Menelker | +0.261 | +0.042 | -0.038 | -0.026 |
| W r4, Setsuki | +0.246 | -0.056 | -0.107 | +0.086 |
| W r11, River | +0.358 | -0.070 | +0.019 | +0.129 |
| X r7, Persephone | +0.311 | -0.238 | -0.137 | -0.050 |

## Read
The hypothesis held but for one cell: every pair differs by more than 0.25 and by more than twice as much as U r46 from U r50; the pairs are 0.030 closer than their starting nets on average; no single-character exploiter keeps half its gain on another loop. W r1's general exploiter still wins 0.518 against X r13, over the 0.50 expected.

The loops play the same mix of kinds but choose differently position by position, so they give each other varied opponents. A hole found in one loop is mostly that loop's own. Against the current net of their own loop the five gain 0.042 at most, up to nine rounds later: no sign that a closed hole opens again, on few rounds.

Limit: the other loops' nets have trained on since the exploiters were made, and their elite pool holds some of these exploiters' snapshots, so part of the missing gain may be learned rather than never there. Two nets can also move many odds between choices of nearly equal worth.
