# Bots with chosen tendencies, built from self-play nets (design, 2026-12-17)

**Question.** Can we make a large, controllable family of opponents that play like our own strong nets but with a specific, measurable tendency (throws more, blocks less, overuses one move or ability), so that (a) an exploiter that learns tendencies within a set of games has a realistic family to train and be tested on, and (b) we can hold some tendencies out and ask whether it generalises? Hard AI and the five scripted bots are the first, fixed members of the family.

**What the earlier interpretability work tells us.**
- Linear probes and the last-layer sparse autoencoder (`python/interp_probes.py`, `interp_sae.py`, results in `data/full/exp/interp/`): the SAE (8,192 features, about 46 active per position, 80% of variance, policy KL 0.16 with the reconstruction) has most of its features labelled by character and gem, hardly any by move type. Activation patching (`interp_patch.py`) needs about 50 SAE features to restore 60 to 80% of a fact's effect on the move, and 20 to 50 hidden units per layer for 0.8 to 0.9. So tendencies are spread out, and a clean "throw feature" to push up or down was not found. Feature steering is therefore the weakest route and goes last.
- Character and gem adapters (`python/char_adapter.py`, low-rank corrections, zero at the start so the net plays as before) and the frozen-base specialist tests (12-07) show that small adapters on a frozen net train cheaply with the existing trainer.

**Three families, cheapest first.**
1. **Logit tilts (no training).** An opponent net's move distribution is multiplied by exp(w_type) per move type (throw, each block, each ability, super, gem use, and so on) before sampling: exactly the tilt family of the mini-game (`python/mini_opponents.py`), whose floor and ceiling we can compute there. Needs one small hub change: an optional per-move-type bias vector for an opponent net's seat. Combine with any frozen net from any island and round (about 100 mains) and a random sparse tilt vector: thousands of distinct opponents, each with a known true tendency vector. Held-out: whole kinds (always/never a move) and the strongest tilts, as in the mini-game.
2. **LoRA bots (small training).** A rank-r adapter (always on, on the last hidden layer or all layers) on a frozen net, trained by the normal trainer for 100 to 200 iterations against a fixed pool, with the win reward plus a small bonus or penalty per use of one move type, with the KL magnet to the frozen net kept so it still plays well. About 10 to 15 minutes each, so tens, not hundreds. These have tendencies that depend on the situation, which a logit tilt cannot, and are the realistic held-out set.
3. **Feature steering (later).** Push SAE features or units found by patching; only if (1) and (2) show the distribution of tendencies is too narrow.

**Measuring a tendency.** For every bot, per game, the usage rate of each move type (the tendency vector, as in the mini-game's usage matrix `build_usage`) from its own games against the same reference set; the bot's value is the win rate against our strong nets (so a tilt that breaks the net is visible).

**Stages.**
- **0. Headroom (about a day).** Hub bias option; make 30 tilted opponents from three mains; for each, train a normal exploiter against it (the existing main-exploiter machinery) and compare its win rate with the same exploiter against the untilted net. The gap is the exploit available in the full game, the counterpart of the mini-game's ceiling minus floor. If it is near zero for tilts that keep the net strong, stop: there is nothing to learn from within a set.
- **1. The family.** Build the tilt family and a first 20 LoRA bots, write the tendency vectors into the database, split held-out kinds.
- **2. The tendency exploiter.** The estimator (maximum-likelihood tilt from the set's games, or a small net trained on simulated sets) plus a policy conditioned on it, following the mini-game design (`docs/future-tests/in-context-opponent.md`), scored per game index of a 12-game set against Hard AI, the scripted bots and the family, on held-out tendencies.

**Counts as a yes.** Stage 0: exploiters gain 5+ points over their untilted baseline against tilts that cost the net less than 5 points of strength. Stage 2: a win rate that rises from game 1 to game 12 on held-out tendencies by more than the estimator's noise, with game 1 no worse than the plain net.

**Depends on.** The mini-game ceiling jobs 0296 and 0297 (what a noisy estimator can capture).
