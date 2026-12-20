# Branched labels from 4, 8 and 16 repeats, and rows spread over many games versus few
Date: 2026-12-20
Jobs: 0004-cf-labels

## Setup
E round 25 net against Hard, 6,000 games per seat in 2 chunks (seeds 201, 202), branching at 15% of in-between decisions with 16 repeats, fast rollouts (YOMI_CF_SHORT=1), no pruning: 58,813 decision lines, 31,870 main-phase or combo rows from 5,934 games. Each line also carries the option scores from the first 4 and the first 8 repeats and the game's seed (field 8). `python/cf_small.py` (CPU, 30 epochs, weight decay 1e-3) trains a linear model and a 128-unit MLP per phase on one label set and scores against the 16-repeat labels, holding out 10% of the games (594 games, 2,397 main-phase rows). Second part: 20,000 training rows, either random rows from all games (spread, 5,187 games) or whole games until the rows are used (clump, 4,895 games; clumping barely changes the number of games because only about 5 rows come from each).

## Result
Main phase (random best-option rate 33.0 to 33.8%):
| training labels | linear R² | linear picks best | MLP R² | MLP picks best |
|---|---|---|---|---|
| 4 repeats | -0.62 | 36.3% | -0.81 | 33.8% |
| 8 repeats | -0.55 | 36.4% | -0.74 | 34.4% |
| 16 repeats | -0.64 | 37.5% | -0.65 | 34.0% |
| 20,000 rows spread | -0.86 | 36.3% | -0.64 | 37.5% |
| 20,000 rows clumped | -0.69 | 36.5% | -0.70 | 36.1% |
Combo phase (random 30 to 32%): linear R² -2.8, -3.0, -3.0 and MLP -2.0, -1.8, -1.8 for 4, 8, 16 repeats; picks the best 36.6 to 39.9% (linear 36.6, 36.8, 39.7). In the spread and clump runs the combo model sees the same 7,324 rows in a different order and its R² still differs by up to 0.9 (MLP -1.13 against -2.05): one training run's noise is that large.

## Read
Hypotheses (research log, 0004-cf-labels): cleaner labels raise held-out R² (main linear at least -0.15 and 38% at 16 repeats) and spread rows beat clumped rows by more than 0.05. Neither held. The MLP improves a little with cleaner labels (-0.81, -0.74, -0.65, in the predicted order) but the linear model does not (-0.62, -0.55, -0.64), the linear best-option rate stays at 36 to 37% and the best result (-0.55) is nowhere near the -0.15 bar. Spread did not beat clumped (linear -0.86 against -0.69, MLP the other way), and the run-to-run swing of up to 0.9 on identical rows means differences of this size say nothing. So neither more repeats per option nor more distinct games explains the failure. Open candidates: (1) the labels use the opponent's real hidden hand and a deterministic AI, so the measured best option depends partly on cards the net cannot see, and no model of public features can reach it; labels averaged over resampled hidden hands would be what the policy can learn (not yet tried; needs the engine to deal consistent opponent hands); (2) the useful information is not in the features a flat model can use. The best-option rate against hindsight labels is therefore not a fair ceiling for any player.
