# More branched data: does a small model learn the option scores? (learning curve)
Date: 2026-12-20
Jobs: 0003-cf-data

## Setup
Four chunks of 6,000 games per seat from E round 25 (seeds 101 to 104), branching at 15% of in-between decisions with 8 repeats and the fast settings (YOMI_CF_SHORT=1, YOMI_CF_PRUNE=6), 227,738 decision lines (123,426 main-phase or combo rows; the first file, data-E.tsv, had 33,523 lines and 18,168 such rows). `python/cf_small.py` fits, on the CPU, per phase a linear model and a 128-unit MLP to each measured option's three-combat damage balance relative to the decision's mean, split by game id (the last 10% of game ids held out, 7 of 64 ids), 30 epochs, weight decay 1e-3. R² is over measured options and 0 means no better than predicting every option equal. Rows: first run (13,700 train rows of the 18,168 on the original file, 60 epochs), a quarter of the new file, all of it.

## Result
| model | train rows | held-out R² | picks the best option (random) |
|---|---|---|---|
| main linear | 12,197 / 20,672 / 83,216 | -1.90 / -0.39 / -0.11 | 36.3% / 35.4% / 37.8% (33.4-33.9%) |
| main MLP | 12,197 / 20,672 / 83,216 | -0.97 / -0.83 / -0.38 | 37.1% / 35.9% / 36.5% |
| combo linear | 3,959 / 6,952 / 27,451 | -5.79 / -1.79 / -1.46 | 37.7% / 38.2% / 43.1% (31-32%) |
| combo MLP | 3,959 / 6,952 / 27,451 | -2.15 / -0.87 / -0.51 | 37.9% / 39.9% / 39.6% |
The first run used 60 epochs and the others 30, so the first column is only roughly comparable.

## Read
Hypothesis (research log, 0003-cf-data): with about four times the rows the main-phase MLP's held-out R² rises above -0.3 and its best-option rate to at least 40%; refuted if R² stays below -0.5 and the rate within 2 points of 37%. Neither side held cleanly. R² improved with every step (main MLP -0.97, -0.83, -0.38; main linear -1.90, -0.39, -0.11), so the heads' failure is largely too few noisy rows, but it is still negative at 83,000 rows and the main-phase best-option rate did not move (36.5% against 37.1%), so more rows alone are not yet showing a usable ranking there. The combo phase does: the linear model reaches 43.1% against 31.3% random, though its R² is still -1.46 (it ranks better than it scores). The train/held-out gap stays huge for the MLP (train R² 0.50 against -0.38), the signature of noise being memorised. Next: cleaner labels (more repeats per option, or a net continuation) in the same learning curve, and the same data through a trunk-sharing head with regularisation; a held-out set of only 7 game ids makes every number here uncertain by a few points.
