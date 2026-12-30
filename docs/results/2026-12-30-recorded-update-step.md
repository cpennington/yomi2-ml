# A shorter update: helps the exploiters, not the mains

Date: 2026-12-30
Jobs: 1232a-live-check, 1232b-update-main, 1232c-update-exploiter

## Setup

Code 05df6b6, hub 015bc35, rules engine 1d6bfe4 in all arms. "graph": the update's step is recorded once and replayed for every minibatch (`YOMI_STEP_GRAPH=1`). "live": graph, and the recorded step leaves out the input columns that no row of the update uses (`YOMI_LIVE_COLUMNS=1`). Copies of U round 78's main and U round 75's second exploiter, 100 iterations an arm, evaluated every 20.

## Result

1232a: the same step within rounding. On the GPU alone, with 256,531 (main) and 243,005 rows (exploiter):

| | main | exploiter |
|---|---|---|
| columns used, of 2,795 | 1,673 | 1,649 |
| update today, s (after the first) | 1.39 to 1.44 | 1.44 to 1.50 |
| update graph, s | 1.07 to 1.09 | 1.10 to 1.11 |
| update live, s | 1.00 to 1.01 | 0.98 to 1.00 |
| one replayed step, graph and live, ms | 5.89, 5.24 | 6.97, 5.93 |
| policy differs from today's by, live (rows in another order) | 0.0911 (0.0916) | 0.1687 (0.1681) |

1232b, main, means over iterations 10 to 100:

| | base 1 | base 2 | graph 1 | graph 2 | live 1 | live 2 |
|---|---|---|---|---|---|---|
| mean iteration, s | 1.529 | 1.454 | 1.495 | 1.490 | 1.457 | 1.457 |
| median, s | 1.399 | 1.400 | 1.452 | 1.445 | 1.404 | 1.410 |
| play, s | 1.321 | 1.254 | 1.416 | 1.411 | 1.376 | 1.375 |
| update, s | 1.358 | 1.338 | 1.029 | 1.023 | 0.992 | 0.993 |
| hub waits for the GPU, s | 0.499 | 0.503 | 0.792 | 0.789 | 0.744 | 0.744 |

1232c, exploiter:

| | base 1 | base 2 | live 1 | live 2 |
|---|---|---|---|---|
| mean iteration, s | 1.135 | 1.082 | 0.981 | 0.979 |
| median, s | 1.096 | 1.050 | 0.958 | 0.953 |
| play, s | 0.749 | 0.723 | 0.935 | 0.935 |
| update, s | 1.071 | 1.024 | 0.764 | 0.764 |
| KL | 0.0549 | 0.0548 | 0.0525 | 0.0518 |
| entropy | 0.2719 | 0.2645 | 0.2671 | 0.2663 |
| mean of the 5 evaluations | 0.635 | 0.642 | 0.641 | 0.629 |

Alone and beside each other, medians (alone: the update in evaluation iterations, play in the one after; four or five of each an arm):

| | play alone | play beside | update alone | update beside |
|---|---|---|---|---|
| main, base | 0.90 to 0.97 | 1.20 to 1.24 | 1.00 to 1.05 | 1.35 to 1.36 |
| main, live | 0.87 to 0.93 | 1.38 to 1.39 | 0.76 to 0.77 | 1.00 |
| exploiter, base | 0.56 to 0.58 | 0.73 to 0.75 | 0.85 to 0.88 | 1.03 to 1.07 |
| exploiter, live | 0.55 to 0.56 | 0.95 | 0.62 to 0.63 | 0.77 |

## Read

1232a held on accuracy; the main's replayed step got 11 % shorter with live, less than the predicted 15 % (exploiter 15 %).

1232b is refuted: graph's mean iteration is 0.1 % longer, live's 2.3 % shorter, and that comes from one 6.41 s iteration in base 1; the medians show no gain. The update did get 26 % shorter, but play got slower beside it and became the limit.

1232c holds on speed: 11.6 % shorter, less than the predicted 15 %, both live arms faster than both base arms. The KL part of the rule is open. KL is 5 % lower in both live arms. Taken iteration by iteration that is five standard errors, but iterations of one run are not independent, and there are only two runs a side. It could be chance or a small shift in one direction, which 1232a would miss: it compares sizes of differences, not directions. The main shows no such shift (live minus base -0.00003 in KL, standard error 0.0002). No loop was switched on before 1232d (below).

What limits an iteration now: not the update by itself. On the main, live, play alone takes 0.9 s and the update alone 0.77 s, together 1.4 s. The replayed steps are only about 0.4 s of GPU work, and alone the hub waits about 0.37 s for its batches, but beside the update each of some 650 small hub batches waits about twice as long for its answer, one after another, although its streams have top priority. So the next thing to shorten is the hub's waiting, not the update.

## 1232d: is the exploiters' lower KL a shift?

Eight row orders ("seeds"), 4 updates each from the same start, on the 134,623 rows of 2,048 games of U round 75's second exploiter's start net against its target. KL from the start net over all rows, paired by seed; today's step gives 0.0199.

| | KL against today's step | standard error | weight difference, share of the change squared | of that, the same in all seeds |
|---|---|---|---|---|
| graph | +0.16 % | 0.30 | 0.0121 | -0.00005 |
| live | +0.40 % | 0.36 | 0.0120 | +0.00005 |
| today's step, other row order | +0.10 % | 0.63 | 0.0322 | -0.00015 |

The hypothesis held: both are under 1 % with a standard error under 0.5 %, and the difference in the weights has no direction. The new steps differ from today's by less than another row order does. So 1232c's 5 % is most likely chance between runs. Limit: this covers 4 updates from one start, not a run of 200 iterations, so the trial round's KL is still watched.

By the rule, `exgraph` and `live` get a trial in X's remaining exploiter turns of round 32.
