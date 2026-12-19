# Weight drift on every island's plateau: cycling or drifting?
Date: 2026-12-19
Jobs: none (run by hand, python/weight_drift.py)

## Setup
**Question (Cale):** on the plateau, do the weights cycle, or move slowly one way? The 12-10 analysis of D (`python/interp_drift.py`) found distance growing with the round gap and no cycling.

**Setup:** `python/weight_drift.py` (weight space only, CPU, no training load). Each round's main EMA, row-normalized body and head weights as one vector; last 20 finished rounds of each island, and all rounds. N has only 2 mains and G, H only 8, so they are not meaningful.

## Result

| Island | Rounds | Straightness | Step cosine | Step size (first half / second half) | Distance at gap 1 / 8 | Closer to an older round |
|---|---|---|---|---|---|---|
| D | 24-43 | 0.22 | -0.20 | 2.56 / 2.37 | 2.46 / 6.03 | 2 of 18 |
| E | 6-25 | 0.30 | -0.14 | 6.87 / 2.61 | 4.63 / 10.77 | 5 of 18 |
| F | 6-25 | 0.31 | -0.01 | 10.39 / 2.18 | 6.07 / 15.56 | 1 of 18 |
| I | 1-18 | 0.25 | -0.12 | 24.44 / 6.89 | 15.15 / 34.87 | 2 of 16 |
| J | 16-35 | 0.27 | -0.11 | 2.52 / 2.27 | 2.39 / 6.57 | 2 of 18 |
| K | 16-35 | 0.28 | -0.06 | 2.85 / 2.43 | 2.63 / 7.64 | 1 of 18 |
| M | 10-29 | 0.29 | -0.04 | 2.49 / 1.66 | 2.05 / 6.12 | 0 of 18 |

Straightness is the distance between the first and last round divided by the path length (1 is a straight line). A random walk of 20 equal steps gives about 0.22. The distance at gap 8 over gap 1 is 8 for a straight line, about 2.8 for a random walk, below 2 for a cycle.

## Read
**What it means:** no island cycles (almost no round is closer to an older round than to the previous one), but none drifts in a straight line either. Distance at gap 8 is 2.5 to 3 times the distance at gap 1, straightness is 0.22 to 0.31 and consecutive steps point slightly away from each other. That is a diffusive random walk with a weak drift, not a steady march. Step size does not shrink on the plateau (D 2.56 then 2.37), so the weights keep moving at the same rate while the scores do not improve. The 12-10 D numbers have the same ratio (0.137 at gap 1, 0.352 at gap 8, 2.6), so "steady drift" there was probably a random walk too. Function-space drift (policy KL) is not measured here: it needs games and would compete with training.
