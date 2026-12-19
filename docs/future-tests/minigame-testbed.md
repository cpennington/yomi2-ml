# Mini-game as the A/B bench

**Question:** Which algorithm changes lower exact exploitability, measured where noise is not the limit?

**Design:** Port the candidate options (clip, batch, alpha schedule, magnet refresh, EMA, Q-boosting) to python/mini_selfplay.py. Run each on v1 (hand 4, 137,868 info sets) for 700 iterations, 3 seeds, and compare the exploitability of the last iterate and the average.

**Cost:** About 7.5 min per run; a 6-option x 3-seed sweep is about 2.5 h.

**Counts as a yes:** An option lowers v1 exploitability by 20%+ on all 3 seeds. Only those go on to full-game arms.

**Depends on:** None. Caveat: the mini-game is far smaller than the full game, so a yes is necessary but not sufficient.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Status (2026-12-07):** first sweep queued as data/full/queue/0125-mini-sweep.sh (base, clip 0.02, magnet every 200; 3 seeds; v1). Results in data/mini/sweep/.

**Getting more out of the mini-game (2026-12-07):**
1. Share the trainer: mini_selfplay.py is a simpler, separate update (no GAE lambda, oracle critic, hand guesser, league or EMA). Factor full_stream's update into a module both call, so a mini result is a result about the code the league runs.
2. Calibrate the exploiter proxy: on v1, train the same fixed-budget exploiter (arm.sh EXPLOIT=1 settings) against several policies and compare its win rate with exact exploitability. If they rank policies the same, trust the proxy on the full game.
3. Exact diagnostics: the solver gives true values and action values. Measure value-head error and advantage-estimator variance (GAE, oracle V, Q-boosting) against the true advantages, and which decision types (openers, responses, card choices) hold the exploitability.
4. Transfer check: replay known full-game findings on the mini (fixed magnet pulls back, fast refresh drifts, warm start helps, bigger batch helps). Agreement on these is the evidence that new mini results transfer.
5. Asymmetric variant: v1 is a Grave mirror; add a non-mirror matchup (different characters/decks) since character asymmetry drives the full game. Track whether effects grow from v0 to v1 to v2.

**Status of items 1-5 (2026-12-07 evening; details in docs/mini-game.md "Test bed"):**
1. Done. python/ppo_update.py is the one update; full_stream.py (bitwise-identical, python/ppo_update_check.py) and mini_selfplay.py both call it. mini_selfplay gained --gae-lambda, --ema (graded exactly), --magnet, --magnet-best, --precision. Not ported (no mini counterpart): oracle critic, hand-guesser aux, adapters, league.
2. Built: python/mini_exploit_check.py (arm.sh EXPLOIT=1 recipe vs exact exploitability on 10 v1 policies). Result: Spearman 0.93 over 10 policies (0.0003-0.32), but only about 0.8 among policies under 0.13. The exploiter finds 35-42% of a long-trained self-play net's exploitability vs 82-87% for short-trained ones, and sampled win rates at 1,024 games cannot separate 0.0003 from 0.10 (0.499-0.517). So the full-game proxy is a coarse ranking that flatters long self-play; data/mini/exploit-check-v1/report.md.
3. Built: python/mini_diag.py. First result: sampled advantages correlate 0.04-0.06 with the true ones; an exact critic does not reduce GAE 0.95 noise; one-step targets halve it. Suggests Q-boosting / all-actions updates as the lever, not better critics. Queued: data/full/queue/0128-mini-ceilings.sh (perfect critic vs perfect Q vs the league's GAE 0.95, 3 seeds; about 2-2.5 h).
4. Queued: data/full/queue/0127-mini-transfer.sh (6 arms x 3 seeds on v1: base warm/refresh 50, cold, refresh 20, 16k games, fixed weak magnet, weak with refresh 50). About 2-3 h with the GPU to itself.
5. Done: v3 = Grave vs Valerie (value -0.142 to Grave), solved to 0.00041, dataset and supervised net (0.043) in data/mini/v3; VARIANT=v3 runs the transfer job on it.
