# The weaker pull holds on a second seed, and the learning rate is not needed

Date: 2026-12-24
Jobs: 0418qb-loose-pull-s2

## Setup
Follow-up to the unstick test (0418qa). From island U's round-1 main, 500 iterations each: a second seed of the old settings (rate 3e-5, pull 0.1) and of the arm that worked (1e-4, pull 0.03), and a new arm with only the pull changed (3e-5, pull 0.03). All nets played 8,192 games against each of six exploiters, the same deals for every net.

## Result
Win rate of the net against the exploiters, and the sealed score.

| Net | seed | four it met | two it never met | sealed |
|---|---|---|---|---|
| Start (U r1) | - | 0.392 | 0.510 | not run |
| 3e-5, pull 0.1 | 1 | 0.434 | 0.526 | 0.653 |
| 3e-5, pull 0.1 | 2 | 0.430 | 0.516 | 0.658 |
| 1e-4, pull 0.03 | 1 | 0.485 | 0.523 | 0.651 |
| 1e-4, pull 0.03 | 2 | 0.481 | 0.525 | 0.645 |
| 3e-5, pull 0.03 | 1 | 0.482 | 0.531 | 0.648 |

No move or turn caps in any arm.

## Read
The gain against met exploiters repeats: 0.051 on both seeds, over the 0.03 asked. The pull alone gives about 95% of it, so it is the pull and not the rate.

The sealed score is the open point. The limit was 0.01 lower. Averaged over the seeds the 1e-4 arm is 0.008 lower and the pull-only arm is 0.008 lower than the old settings' mean, but the second seed's pair is 0.013 apart, outside the limit. That may be a small real cost against strong nets outside the pool. The two exploiters it never met show no clear difference.

Whether the net is harder to exploit is still not known. New exploiters against the pull-only net and the old settings' net (0418qc to 0418qf) test that.
