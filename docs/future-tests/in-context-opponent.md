# In-context opponent exploitation (a net that reads the whole set)

**Question.** Hard AI and most opponents are predictably suboptimal. Can a net that sees the whole stream of moves across a
best-of-N set of games infer the opponent's tendencies and win more against it than equilibrium play does, without any
weight updates during the set? And what does that cost in robustness against an opponent that is trying to exploit it?

**Why the mini-game.** Python/mini_exact.py computes the exact best response to any fixed policy, so for each opponent we
know the most an adapting player could win from them (the ceiling), and the value of equilibrium play (the floor; +0.029
on v1, payoff range -1 to 1). The score is then the share of the available gain the net captures within N games, with no
sampling noise on the target. v1 has three turns of decisions, so a set is a short sequence and thousands of sets are cheap.

**Design.**
1. *Explorable opponents.* A family of fixed policies, each a deliberate flaw: the equilibrium tilted to over-attack,
   never bluff, always block when able, a fixed answer by card type, a few mixtures. Parameterise them (tilt strength,
   mixture weights) so the family is wide and each set draws one. The opponent is hidden from the net. Hold out a few
   flaws (and strengths of tilt) for evaluation only, to test generalisation, not memorising.
2. *Sets and context.* A set is N games (try N = 1, 3, 5, 9) against one drawn opponent, seats alternating. As Cale
   specified (2026-12-11), the net reads the full history of the set the way a language model reads its prompt: every
   earlier decision of the set, in order, across games, is context for the next action. One token per decision point:
   the observation the player had there (the usual feature vector), the action taken (own and, when the player could see
   it, the opponent's), and a marker for game boundaries and outcomes. Only information a player really has goes in: what
   the real game shows after each game and each action decides what the opponent's tokens contain, which is settled
   (Cale, 2026-12-11): visible or inferable information only, never hidden or private information. In the mini-game that is
   exactly an information set of the exported tree (data/mini/v1/dataset, tree_infoset.npy): the tokens are built from the
   player's own info-set sequence plus what that player observes of the opponent's actions and the outcome.
3. *Nets.* The main one is a causal transformer over the whole set's tokens, producing the policy (and value) at every
   decision token, trained on reward summed over the set (python/ppo_update.py is the shared update; a KL magnet to the
   equilibrium-like net keeps the first game sensible). Attention is limited to the set, so context length is the set's
   decision count (v1: three turns per game, so about 5 x N tokens for the first test). Cheap control: a summary variant
   that feeds per-game opponent statistics into the usual net, to see whether the full history adds anything beyond a
   few counts. Later: one recurrent variant (GRU) as a memory-cost comparison.
4. *Comparison players, scored identically:* equilibrium play (floor); the per-opponent best response (ceiling); a net
   trained against the same opponent mixture with no memory across games (shows what the memory buys); the summary
   variant and the transformer (the transformer is the one under test).
5. *Robustness.* Score the first-game policy of each adaptive net with the exact exploiter (exact best response), and
   with arm.sh's EXPLOIT=1 trained exploiter, against the equilibrium baseline. Also run it against a deliberately
   deceptive opponent (plays the flaw for the first games, then switches to its best response to the net's adapted play).

**Cost.** About a day to build (opponent family, set sampler, sequence nets and trainer on v1), then about an hour a run.
The full game follows only if the mini-game shows adaptation inside about five games: it needs the engine to carry a
set's history into the observation and a sequence net in full_stream, a much larger change.

**Counts as a yes.** On held-out flaws in v1: the sequence net captures at least 50% of the gap between the floor and
the ceiling by game 5 and beats the no-memory net by 3+ points of that share, on 3 seeds, while its first-game
exploitability stays within 20% of the no-memory net's. A near-zero gain over the no-memory net means the mixture
itself, not memory, explains any improvement.

**Depends on.** minigame-testbed (the solver, shared update and exploiter proxy). Related: opponent-adapters (keys on
the opponent's character, not on how they play).

**Status (2026-12-11).** Written up at Cale's request, then revised: the full-history causal transformer is the main design. Not built; v1's dataset was restored from the Pi archive (data/mini/v1) to start milestone 1: the opponent family with exact floor and ceiling per opponent.

## Handover and confidence (Cale, 2026-12-11)

The first games of a set are played by a frozen, well-trained non-learning policy (the equilibrium on the minigame, the island's best net in the full game), which gives the sequence model context without exposing it to an opponent it has not read yet. The hand-over from that base policy to the adapted play must not be a fixed game count: the transformer learns a confidence for its own read of the opponent and plays

    policy = (1 - c) * base policy + c * adapted policy,   c from the model's confidence in its identification of the flaw

Evidence from the minigame: a reference learner that commits to its best guess after one game falls below the floor (-0.16 of the gap at game 2) and only breaks even at game 4; the same learner holding the equilibrium until its posterior is confident never goes negative. So c has to be calibrated, and it is trained as such: an auxiliary head predicts which opponent (or which flaw parameters) is in front of the model from the history so far, trained by cross-entropy, and c is a function of that head's posterior (the form that worked for the reference learner is c = clamp((p_max - p0) / (1 - p0), 0, 1)); the next step is to let the net output c directly and train it on the payoff. Checks: calibration plot of c against how often the guess was right, and captured share by game with and without the gate.

### Tendencies, not opponent identities (Cale, 2026-12-11)

A real opponent is not one of 45 known types, so the identification head must not be a classifier over the training opponents. The auxiliary target is the opponent's *tendency*: the distribution of actions the opponent takes (per action, and per kind of situation), predicted for the next game from the history so far, trained as regression/cross-entropy on what the opponent then does. Confidence is the spread of that prediction (how much the model has seen: a handful of observations of a rare situation is low confidence), so a flaw the model never trained on is still read from its behaviour. The held-out opponents (whole flaw kinds the model never saw) test exactly this.

The decisive test is a switching opponent: the same set starts against one flaw and changes to another (or to the equilibrium) at a random game. The learner must notice that the old tendency has stopped, drop its confidence, and re-adapt. Scores: captured share by game since the switch, with the post-switch opponent's floor and ceiling; a learner that only identifies a fixed type, or never lowers its confidence, keeps exploiting a flaw that is gone and falls below the floor. The no-transformer reference learner gets a switching variant too (counts over a recent window instead of the whole set), for the bar to beat.

Switches inside a game (Cale, 2026-12-11): the real opponent changes tendencies at any point, not at game boundaries. The switching opponent therefore changes at a random *decision* of the set (the opponent's own decision count), so a game can start under one flaw and finish under another, and the model has to read the change from the opponent's actions within the game (the token stream already carries them as they happen). Scored by captured share per game against a floor and ceiling that are mixtures of the two flaws' for a game that straddles the switch (the exact best response against the switching opponent is computed on the tree for the straddling game; the others use the single-flaw numbers).

## Next design after the ceiling check (2026-12-17)
Result of the plug-in learner (queue job 0295, expected observations, no sampling noise): after 3 to 11 observed games it captures +0.52 to +0.61 of the available exploit on training opponents and +0.69 to +0.77 on held-out ones (prior weight 1; +0.40 to +0.68 with weight 4), where the transformer got about +0.33 and about 0. So twelve games carry the signal and the held-out failure is the network's. It is an upper bound (noise-free observations); job 0297 repeats it with sampled observations and a maximum-likelihood tilt estimator.

Design: split the problem. (1) An estimator turns the games seen so far into an estimate of the opponent's tendencies (the family's form: one log-weight per action on the equilibrium, fitted by maximum likelihood with a ridge prior, or a small net trained on simulated sets to output the same vector, so it can be amortised and trained on far more opponents than the policy). (2) The policy is conditioned on the estimate (state features plus the estimate vector, or the estimated opponent's policy at the info set) and is distilled from the exact best response to the estimate, with estimates drawn the way the estimator makes them (including its noise), not the true tendencies. Evaluate on the held-out flaws. Stage A is 0297 (is the sampled ceiling still high); stage B trains the conditioned policy (`python/mini_incontext.py --est ...`, to be written) and is scored against 0297's number for the same estimator, not against 1.0.
