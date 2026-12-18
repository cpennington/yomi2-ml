# Power rules for full-game arms

**Question:** Are full-game A/B results large enough to tell apart from noise?

**Design:** (1) Two seeds minimum per option, three for close calls; report mean and spread. (2) Add a fixed-budget exploiter score per arm: 150 iterations, pool-only against the arm's final net, fixed seed; report its win rate. (3) An Elo/Bradley-Terry ladder among strong nets only. (4) Stop picking best.pt as the max of noisy field evals: score last.pt/EMA, or re-score the top 3 checkpoints on fresh seeds. (5) For close calls, 4x the panel games or a sequential test.

**Cost:** Mostly scripts; the exploiter adds about 1.5 h per arm.

**Counts as a yes:** N/A (measurement). Current numbers: panel paired-difference SE about 0.009, seed spread about 0.01, so one-seed arms detect only about 3 points.

**Depends on:** None.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Status (2026-12-07):** exploiter scoring built: arm.sh EXPLOIT=1 (150 iterations vs last.pt and ema.pt, results in data/full/exp/exploit.log); on for 0106, 0107, 0120, 0150.
