# Breaking the Yomi 2 training plateau: literature review

Dec 7, 2026

## Bottom line

The plateau is probably part real and part measurement. The literature and our own logs point to three causes, each with a cheap first test.

1. **The tests can't see effects under about 3 points.** A one-seed arm scored on the panel has a 95% interval of roughly ±1.7 points on a difference, and seed-to-seed spread adds about 1 more. Every ablation so far landed in 0.803 to 0.823, inside that band. Several "no effect" results are really "not measured".
2. **Every arm is tied to the same anchor.** Arms train 1,500 iterations with a KL pull (alpha 0.1) toward island A's steady main. Our own sp3 run showed a fixed magnet drags the net back to it, so arms that differ in one option all end up near the magnet. The mini-game showed the same thing exactly: self-play stalls at 3 to 5% exploitability from the alpha bias plus gradient noise.
3. **Advantage noise, not critic quality, limits learning.** A 2026 preprint (VRPO) shows GAE stays noisy in simultaneous-move games even with a perfect state-value critic, because the noise comes from sampled actions. That predicts our null oracle-critic result. Its fix is a centralized Q-critic that averages over the policy's actions.

**First moves, cheapest first:** score a weight-averaged (EMA) net instead of the last iterate; move algorithm A/B tests to the mini-game, where exploitability is exact; add a fixed-budget exploiter score to the panel; then try Q-boosting (VRPO) and annealed schedules (Ataraxos). Regularized decision-time search is the largest proven lever in the literature and in our mini-game, and is the main medium-cost bet.

## Where existing tests were underpowered

The panel can only detect differences of about 2.5 to 3 points with one seed per arm, and most tested ideas were expected to move it by less. Numbers below come from `data/full/panel.jsonl`, `panel.py` defaults and the hindsight replay (`exp/hindsight.log`).

| Test or habit | What was done | Why it can miss a real effect | Fix |
| --- | --- | --- | --- |
| Panel score | 1,024 games vs Hard AI, 256 vs each of 9 others, same seeds | Standard error of the mean about 0.007; of a paired difference about 0.009 (the deal explains only 25% of outcome variance, so pairing helps little). 80% power needs a 2.5 point gap. | Four times the games for close calls, or a sequential test that stops when the interval clears zero |
| One seed per arm | Most ablation arms ran seed 1 only | Same-recipe runs spread about 1 point (bf16 s1 vs s2, island A rounds 28 to 37 span 0.79 to 0.83). Seed noise plus panel noise means arms need 3+ points to separate. | Two or three seeds per option; report the mean and the spread (the rliable advice) |
| `best.pt` selection | Best of up to 20+ field evals of 256 games per opponent | Picking the max of noisy evals is a winner's curse. On the panel, best beat last in only 2 of 6 arms, by −0.2 points on average. The "20 evals without a new best" stop rule also triggers on noise. | Score the last iterate or an EMA; re-score the top 3 checkpoints on fresh seeds before picking |
| Arm design | 1,500 iterations (2,048 games each) from the plateaued net, KL alpha 0.1 to a fixed magnet (A's steady main) | Every arm is pulled toward the same net. sp3 showed a fixed magnet drags a net back to it. An option that changes where training converges may not show up in anchored iterations; the queued slow-magnet arms test exactly this. | Refresh the magnet within the arm (R-NaD style), or test the option from the warm start, or on the mini-game |
| Panel composition | 7 of 10 opponents are weak bots (block 0.96, aggro 0.85) | Beating weak fixed bots rewards exploiting them, not closeness to equilibrium. A less exploitable net can score lower. Near-ceiling opponents add noise but little signal. | Add an exploitability proxy and an Elo ladder among strong nets (next row) |
| Missing metric | Exploiter win rate is logged per league round, but not per arm | It is the only metric that kept improving (0.673 down to 0.547 across league rounds) while the panel sat flat. Arms may lower exploitability without moving the panel. | A fixed-budget exploiter (e.g. 150 iterations, fixed seed) per candidate, as ApproxED and the PSRO literature use |
| Network size | 512 to 2,048 wide and 6 layers tried, as plain ReLU MLPs, graded on imitation accuracy | SimBa and BRO find that RL nets only gain from size once they have residual blocks and layer norm. Imitation accuracy may not reflect RL strength. | Re-test width with a residual + LayerNorm body inside self-play |
| Decision-time search | Opponent gets a best reply per sampled hand; 8 samples dropped vs-opponent score from 0.778 to 0.681; a 0.1 margin brought it to 0.792 | This is the paranoid formulation. Ataraxos reports that removing the KL-to-blueprint term from search drops it below the raw net, exactly what we saw. | Regularized search: one magnetic mirror descent step toward the blueprint, or the safe hand-aware re-solver already proven on the mini-game |
| Oracle critic and hand guesser | Arms with and without, panel within noise | Both the power issue above and VRPO's result: a better state-value critic cannot remove action-sampling noise in simultaneous moves. | Test a Q-critic estimator instead (ranked ideas) |

Well-powered by contrast: the specialist tests (8,192 games per arm, ±0.006) and the mini-game work, where exploitability is exact. The specialist conclusions stand.

## Ranked ideas

Ranked by expected gain per desktop hour. Items 1 to 3 make every later test trustworthy, so they come first even though they don't raise strength themselves. Each has a file in `docs/future-tests/`.

| # | Idea | Basis | Cost | Expected gain | First test |
| --- | --- | --- | --- | --- | --- |
| 1 | **EMA or averaged weights** as the played net, instead of the last iterate | Mini-game: the average reached 1.8% exploitability while the last iterate sat at 3.7%. Ataraxos and VRPO both evaluate an EMA. | A few lines in the trainer; one panel run | 1 to 3 panel points, lower seed variance | EMA (decay 0.99 per iteration) alongside last.pt in one arm; panel + exploiter on both (`ema-policy.md`) |
| 2 | **Mini-game as the A/B bench** for algorithm changes | Rudolph et al. ran 7,000+ runs on games with exact exploitability; our v1 run takes 7.5 minutes | Port options to `mini_selfplay.py` | Indirect: turns 3-point-blind tests into exact ones | Re-run alpha, clip, batch, EMA and Q-boosting on v1 with 3 seeds each (`minigame-testbed.md`) |
| 3 | **Power rules for full-game arms**: 2+ seeds, exploiter score, Elo ladder among strong nets, no max-of-noisy selection | rliable (Agarwal et al.); ApproxED; AlphaStar league evaluation | Mostly scripts; an exploiter costs about 1.5 h per candidate | Indirect | Add a 150-iteration exploiter to `arm.sh` scoring (`eval-power.md`) |
| 4 | **Q-boosting advantages (VRPO)**: centralized Q-critic, Expected-SARSA(λ) over the policy's actions | VRPO: 15% lower exploitability than PPO/MMD on Liar's Dice and Dark Hex; beats PerfectDou in Dou Dizhu | Medium: a Q head on the oracle critic and a new advantage pass | High: targets the exact noise source our critic tests could not fix | Mini-game first, then one full-game arm with 2 seeds (`q-boosting.md`) |
| 5 | **PPO knobs from the recent literature**: clip 0.02 (we use 0.2), larger batches, power-law learning-rate and regularization annealing | VRPO recipe; Ataraxos ablations (each annealing schedule mattered across 3 seeds); mini-game (bigger batches helped most) | Low: flags exist or are one-liners | Medium | Mini-game sweep, then the winner as a full-game arm (`schedules.md`) |
| 6 | **Regularized decision-time search** on the full game | Ataraxos (search was "the missing piece"), test-time RL (over 80% vs its blueprint in Battleship), Obscuro, ReBeL, Student of Games; our mini-game: safe re-solving halved exploitability | Medium-high: hub needs a per-turn solve with sampled hands | High; Cale is open to it | One MMD step toward the blueprint at combat openers, 8 hand samples, vs Hard AI and vs the blueprint (`regularized-search.md`) |
| 7 | **R-NaD magnet schedule**: magnet becomes the net once a phase converges, rather than a fixed or other-population net | DeepNash (Perolat et al.); our sp2 (refresh too often drifts) and sp3 (fixed pulls back) bracket it | Low | Medium: removes the alpha bias that caps the fixed point | Mini-game: magnet refresh every N in {50, 200, at plateau} (`rnad-magnet.md`) |
| 8 | **Residual + LayerNorm body, classification value loss** | SimBa (size helps only with these); "Stop Regressing" (HL-Gauss value loss); Lyle et al. (LayerNorm keeps plasticity) | Low-medium: needs a hub kernel change | Medium | Imitation warm start + 300 self-play iterations, 1024 vs 2048 wide, 2 seeds (`net-body.md`) |
| 9 | **Plasticity check, then reset-and-distill** | Plasticine, Reset & Distill; the net has trained without a reset since the imitation start | Diagnostic is minutes; distill is hours | Unknown until measured | Count dormant ReLUs and effective rank on current mains vs imitw (`plasticity.md`) |
| 10 | **Nash meta-solver over the league** for opponent weights and a mixture agent | PSRO, NeuPL, AlphaStar PFSP | Low: payoff matrix exists from ladders | Low-medium | Weight league sampling by the meta-Nash; score the mixture's exploitability (`nash-league.md`) |
| 11 | **Data-augmented starts**: some self-play games begin from mid-game states from Hard AI games | DAGS (2026): self-play stalls where rare states are hard to reach; flag-conditioned starts fix it | Medium: engine needs to start from a replay prefix | Uncertain | 25% of games from Hard-vs-Hard positions, flag input, 2 seeds (`augmented-starts.md`) |

Not ranked: more islands or adapter variants. The literature offers no reason to expect them to break the plateau beyond what the frozen-base test will show.

## Mini-game findings so far

Exact results from the mini-game test bed, updated 2026-12-08. Single seeds are marked as such.

- **The exploiter proxy under-reads trained nets.** A 150-iteration exploiter finds 35 to 42% of a long-trained self-play net's exploitability, against 82 to 93% for briefly trained ones. Sampled win rates at 1,024 games can't separate policies between 0.0003 and 0.10.
- **Advantages are mostly noise.** Sampled advantages correlate 0.04 to 0.06 with the true ones; a perfect value critic changes that by under 1%. One-step targets halve the noise.
- **Weaknesses are late, not early.** Splitting exploitability over the target's own decisions (cross-checked with a Shapley split over turns), self-play nets lose most in the last turns: turns 3 and 4 hold 64 to 80% at hand size 5, at 1.9 to 3.3 times the average per decision. An earlier claim that the first two turns held 60 to 70% came from crediting the exploiter's deviations and is withdrawn.
- **The current recipe unlearns good starts on longer games.** At hand size 5, base self-play ends at 0.18 to 0.22 exploitability, worse than its supervised warm start (0.06 to 0.13).
- **Early sweep reads (1 seed each):** clip 0.02 ends at 0.073 (last iterate) vs 0.113 for the base recipe; EMA 0.99 ends at 0.075 vs 0.113 for the last iterate, while the linear average reaches 0.044.

## What the literature says

The strongest recent systems pair a regularized policy-gradient blueprint with regularized test-time search, and they treat evaluation noise as a first-class problem.

**Imperfect-information game AI**

- **Ataraxos** (Stratego, Nature 2026): PPO-style self-play with reverse-KL regularization annealed on a power law, learning-rate annealing, filtering to large-advantage moves, and an EMA of weights. Each schedule mattered across 3 seeds. Search samples hidden states from a belief model and takes one magnetic mirror descent step toward the blueprint; without the KL term, search fell below the raw net. Cost under $8,000.
- **DeepNash / R-NaD** (Stratego 2022): the magnet is replaced by the regularized fixed point after each phase, which removes the regularization bias over time. Our fixed or other-population magnet keeps that bias.
- **VRPO** (2026 preprint): GAE noise in self-play comes from sampled actions, not critic error, and persists with an exact critic. A centralized Q-critic with Expected-SARSA(λ) cuts it. Recipe: clip 0.02, KL to uniform 0.1, Muon optimizer, EMA policy for evaluation, λ 0.95.
- **Rudolph et al.** (2025): over 7,000 runs on games with exact exploitability; tuned generic policy gradient matched or beat CFR-, fictitious-play- and double-oracle-based deep methods. Supports keeping PPO + magnet rather than switching families, and supports small exact testbeds.
- **ReBeL, Student of Games, test-time RL, Obscuro**: search on top of a learned policy is where the big gains come from, but only in safe or regularized form. Test-time RL reports over 80% vs its own blueprint in Battleship and gains over Ataraxos's search; it also notes re-solving can slightly hurt an already strong blueprint.
- **PSRO / NeuPL / AlphaStar league**: meta-Nash or prioritized opponent sampling, and main and league exploiters, keep a population from cycling. A 2026 paper on self-play collapse finds entropy bonuses alone don't prevent it; population diversity does.
- **DAGS** (2026): self-play stalls when key states are rarely reached; starting a share of games from logged states, with a flag input, restores progress with little bias.
- **Fighting-game RL** (Smash Bros, FightLadder): league training with past selves and exploiters, as we have. No published Yomi-like card-fighter work turned up.

**General ML plateaus**

- **Plasticity loss**: long continual training makes nets stop learning (dormant units, weight growth). LayerNorm, weight decay, shrink-and-perturb and reset-and-distill restore it (Lyle et al.; Plasticine).
- **Scaling RL nets**: plain MLPs stop gaining with size; residual blocks with LayerNorm make bigger nets pay off (SimBa).
- **Value learning**: a classification loss on value bins (HL-Gauss) trains better critics than MSE, especially with noisy targets like ours (Stop Regressing).
- **Evaluation**: few-seed RL comparisons are routinely wrong; report interval estimates and use more seeds (rliable).

## Sources

- [Scalable decision-making for games of imperfect information (Ataraxos), arXiv 2511.07312](https://arxiv.org/html/2511.07312v2); [Nature version](https://www.nature.com/articles/s41586-026-11036-y); [MIT News](https://news.mit.edu/2026/game-playing-ai-stratego-new-champ-0930)
- [GAE Falls Short in Imperfect-Information Self-Play RL (VRPO)](https://www.mit.edu/~gfarina/2026/neurips26_gae/neurips26_gae.pdf)
- [Reevaluating Policy Gradient Methods for Imperfect-Information Games (Rudolph et al.)](https://arxiv.org/abs/2502.08938)
- [Test-time Reinforcement Learning in Imperfect Information Games](https://arxiv.org/pdf/2608.30635)
- [Obscuro: search in Fog of War chess](https://arxiv.org/pdf/2506.01242v2)
- [Data-Augmented Game Starts (DAGS)](https://arxiv.org/html/2605.14379v1)
- [A Structural Threshold in Decision Capacity Governs Collapse in Self-Play RL](https://arxiv.org/html/2605.16315)
- [Mastering Stratego with Model-Free Multiagent RL (DeepNash, R-NaD)](https://arxiv.org/abs/2206.15378)
- [ReBeL: Combining Deep RL and Search for Imperfect-Information Games](https://arxiv.org/abs/2007.13544)
- [AlphaStar league](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/); [PSRO survey](https://arxiv.org/html/2403.02227v2); [NeuPL](https://arxiv.org/pdf/2202.07415)
- [SimBa](https://arxiv.org/abs/2410.09754); [Stop Regressing (HL-Gauss)](https://arxiv.org/abs/2403.03950); [Disentangling the Causes of Plasticity Loss](https://arxiv.org/abs/2402.18762); [Plasticine](https://arxiv.org/html/2504.17490v2)
- [Deep RL at the Edge of the Statistical Precipice (rliable)](https://arxiv.org/abs/2108.13264)
- [Super Smash Bros. deep RL](https://www.csail.mit.edu/node/2736); [FightLadder](https://arxiv.org/html/2406.02081v2)
- Project data: `data/full/panel.jsonl`, `exp/hindsight.log`, `exp/search-*.log`, `docs/full-game.md`, `docs/mini-game.md`
