# Q-boosting advantages (VRPO)

**Question:** Does a centralized Q-critic with an Expected-SARSA(lambda) trace give lower-variance advantages than GAE, and does that lift the plateau?

**Design:** Give the oracle critic a Q head over the 257 actions (it already sees hidden information). Advantage = Q(s,a) - sum_b pi(b|s) Q(s,b), with backups averaging over the policy's actions instead of the sampled one (lambda 0.95, gamma 1). Keep PPO's clipped actor update. VRPO also uses clip 0.02 and KL-to-uniform 0.1. Test on the mini-game first, then a full-game arm with 2 seeds.

**Cost:** Medium: new critic head and advantage pass, about a day of build; arms as usual.

**Counts as a yes:** Mini-game: 15%+ lower exploitability (the paper's margin). Full game: 2+ panel points on 2 seeds, or a 3+ point lower exploiter rate.

**Depends on:** minigame-testbed. Paper: https://www.mit.edu/~gfarina/2026/neurips26_gae/neurips26_gae.pdf. It predicts our null oracle-critic result: an exact V critic cannot remove action-sampling variance in simultaneous moves.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Result (2026-12-08, data/mini/ceilings-v1, v1, 3 seeds):** perfect Q all-actions advantages did worse than the league's GAE (last 0.136 vs 0.103, avg 0.065 vs 0.057; lr 1e-4 no better); a perfect V critic matched GAE. Noise-free gradients overshoot. Dropped as a lever unless paired with much smaller steps.
