# Distilling toward redrawn-hand branch labels

Date: 2026-12-20
Jobs: 0006-cf-det-distill

## Setup
E round 25 (ema) trained 500 iterations with the standard recipe plus `--cf-distill` on branch labels from data-E4.tsv and the new determinized data-E5.tsv (labels averaged over redrawn hidden cards). Arms: weight 0.5 (cf-distill-d) and 2.0 (cf-distill-d2); controls from job 0001 (cf-ctrl, cf-distill on plain labels). Measure: fresh determinized branching on each arm's own states (p 0.1, 8 repeats), best-option rate in the main phase (12) and combos (31); the panel.

## Result
| arm | main phase best | combo best | panel (ema) |
|---|---|---|---|
| start (E r25) | 36% | 65% | |
| cf-ctrl | 36% | 62% | 0.854 |
| cf-distill (plain labels) | 38% | 63% | 0.846 |
| cf-distill-d (0.5) | 41% | 56% | 0.840 |
| cf-distill-d2 (2.0) | 41% | 54% | 0.828 |

Random picks: main phase 34 to 36%, combo 29%. Hard win rate (ema): ctrl about 0.77, d 0.74, d2 0.73.

## Read
Half held. The main-phase gain held: both arms pick the best option 5 points more often than the control (prediction: 4 or more). The larger weight did not add more, and both arms lost 6 to 8 points on combos and 0.014 to 0.026 on the panel (prediction: within 0.01), so the policy learns the main-phase labels at the cost of combo play and overall strength. Distillation on branch labels is not a net gain in this form; the main-phase planner (rules-review idea 1) and a combo planner are the next route to these labels.
