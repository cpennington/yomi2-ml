# Branched labels averaged over redrawn hidden cards
Date: 2026-12-20
Jobs: 0005-cf-det (compared with 0004-cf-labels)

## Setup
As job 0004 (E round 25 net against Hard, 6,000 games per seat in 2 chunks, branching at 15% of in-between decisions, 16 repeats, fast rollouts, no pruning; `python/cf_small.py`, 30 epochs, 10% of games held out), with new seeds (301, 302) and `YOMI_CF_DETERMINIZE=1`: each repeat plays on a copy in which the opponent's unrevealed hand and deck and the branching seat's deck order are redealt, the same redeal for every option of that repeat. 61,855 decision lines, 33,598 main-phase or combo rows from 5,950 games; held-out main phase 2,539 rows (one standard error of a best-option rate about 1 point). The two jobs' held-out sets are different games of the same net, so the comparison is between datasets, not on identical rows.

## Result
Training on the 16-repeat labels, held-out against the same kind of labels:
| model | 0004 plain R² | 0005 redrawn R² | 0004 plain picks best | 0005 redrawn picks best | random |
|---|---|---|---|---|---|
| main linear | -0.64 | -0.85 | 37.5% | 41.9% | 33.7-33.8% |
| main MLP | -0.65 | -0.61 | 34.0% | 40.2% | |
| combo linear | -2.95 | -6.25 | 39.7% | 45.0% | 31.3-31.5% |
| combo MLP | -1.76 | -0.82 | 39.9% | 44.1% | |
Redrawn labels from 4, 8, 16 repeats: main linear picks the best 41.8%, 40.5%, 41.9%; main MLP 37.9%, 38.2%, 40.2%. 20,000 rows spread against clumped: main linear 40.4% against 41.7%, MLP 37.0% against 39.2%.

## Read
Hypothesis (research log, 0005-cf-det): with redrawn hidden cards the main-phase linear R² rises above -0.3 and the best-option rate to at least 40%; refuted if R² stays below -0.5 with the rate under 38%. Half held: the rate reached 41.9% (and rose in all four models, by 4 to 6 points, about 4 standard errors each), but R² did not improve (-0.85; the linear models' R² is dominated by over-large predictions on noisy targets, so it is a poor guide to ranking here). Read: labels averaged over what the seat cannot see are clearly easier to rank from public features than labels from the one real deal, which supports the hidden-card explanation of the earlier failures; more repeats still barely matter for the linear model, and spread against clumped games still shows nothing. Next: train the policy against redrawn labels (a larger redrawn dataset, then the distill arm against a control, measured with redrawn branching), and score the nets' own choices against redrawn labels instead of hindsight ones.
