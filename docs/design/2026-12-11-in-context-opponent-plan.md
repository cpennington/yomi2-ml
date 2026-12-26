# In-context opponent exploitation: plan

A net that reads the full history of a best-of-N set the way a language model reads its prompt, and uses it to win more against a predictably flawed opponent such as Hard AI. First tested on the minigame, where the exact best response gives a ground-truth ceiling.

## The question

Can a net that sees every earlier decision of a set, across games and in order, infer the opponent's tendencies and win more against them than equilibrium play does, with no weight updates during the set? And what does that adaptation cost in robustness against an opponent that is trying to exploit it?

## Why test it on the minigame first

- The solver computes an exact best response to any fixed policy. For each opponent we therefore know the ceiling (the most an adapting player could win from them) and the floor (the value of equilibrium play, +0.029 on v1, payoff range -1 to 1).
- The score is the share of the available gain the net captures within N games, with no sampling noise on the target.
- v1 has three turns of decisions, so a set is a short sequence and thousands of sets are cheap.
- Game data and the solved tree are in data/mini/v1 (restored from the Pi archive on 2026-12-11).

## Design

### Explorable opponents

A family of fixed policies, each a deliberate flaw: the equilibrium tilted to over-attack, never bluff, always block when able, a fixed answer by card type, and a few mixtures. Each is parameterised (tilt strength, mixture weights), so the family is wide. A set draws one opponent and the net is not told which. A few flaws and tilt strengths are held out for evaluation only, to test generalisation rather than memorising.

### Sets and context

A set is N games (try 1, 3, 5, 9) against one opponent, seats alternating. The net reads the full history of the set: every earlier decision, across games, in order, is context for the next action. One token per decision point: what the player saw there, the action taken, and markers for game boundaries and outcomes.

**Only visible or inferable information goes in, never hidden or private information (Cale, 2026-12-11).** In the minigame that is exactly an information set of the solved tree, so the tokens are built from the player's own information-set sequence plus what that player observes of the opponent's actions and the outcome.

### Networks

The main net is a causal transformer over the whole set's tokens, producing the policy and value at every decision token. It trains on reward summed over the set with the shared PPO update (python/ppo\_update.py) and a KL magnet to an equilibrium-like net, so the first game plays sensibly. Context length is the set's decision count (about 5 x N tokens on v1).

Controls: a summary variant that feeds per-game opponent statistics into the usual net (does the full history add anything beyond a few counts?), and later a recurrent (GRU) variant as a cost comparison.

### Comparison players, all scored the same way

1. Equilibrium play (the floor).
2. The per-opponent best response (the ceiling).
3. A net trained against the same opponent mixture with no memory across games. This shows what the memory itself buys.
4. The summary variant.
5. The transformer, which is the one under test.

### Robustness

Score each adaptive net's first-game policy with the exact exploiter, and with the trained exploiter used in the league arms (EXPLOIT=1), against the equilibrium baseline. Also test it against a deliberately deceptive opponent that plays its flaw for the first games, then switches to its best response to the net's adapted play.

## Milestones

| # | Deliverable | What it shows | Effort |
| --- | --- | --- | --- |
| 1 | Opponent family, plus a floor and ceiling table per opponent | How much there is to gain from each flaw | A few hours, CPU only |
| 2 | Set sampler and token format built from information sets | The context a net would read | Half a day |
| 3 | No-memory baseline and the summary variant | The bar the transformer must beat | Half a day, about an hour a run |
| 4 | The causal transformer, trained on sets of 1 to 9 games | Whether the history is used, and how fast it adapts | About a day |
| 5 | Robustness tests | What adaptation costs against exploiters | A few hours |
| 6 | Decision: carry to the full game, or stop | Needs engine support for set history and a sequence net in full\_stream, a much larger change | Only if the minigame shows adaptation within about 5 games |

## What counts as a yes

On held-out flaws in v1, the transformer captures at least 50% of the gap between floor and ceiling by game 5, and beats the no-memory net by 3 or more points of that share, on 3 seeds, while its first-game exploitability stays within 20% of the no-memory net's. A near-zero gain over the no-memory net means the opponent mixture, not memory, explains any improvement.

## Risks and open items

- **Transfer.** The minigame is far smaller than the full game, so a yes is necessary but not sufficient.
- **Overfitting to the family.** If the flaws are too few or too similar, the net may memorise them; the held-out flaws test this.
- **What the real game shows after a game.** The minigame's information sets define what is visible; the full game would need the engine's observation checked the same way.
- **GPU.** Milestone 1 uses no GPU. Later runs share it with the league (islands D, E, F and the queue).

## Status (2026-12-11)

Written up and revised at Cale's request (full-history transformer as the main design; visible or inferable information only). Milestone 1 is starting. Source notes: docs/future-tests/in-context-opponent.md in the repo.
