# Yomi 2 strategy bot: training design

Dec 3, 2026

## Summary

Bootstrap in cheap steps: scripted bots to test the engine, tabular CFR on one reduced matchup, best-response agents and warm-started networks, then a Student of Games (SoG) style agent with a learned counterfactual value network and decision-time GT-CFR search, then one character-conditioned agent covering every matchup. Exploitability is the gate between stages, and every matchup rating ships with an error bar derived from it.

**Update for a single desktop (RTX 5070 12 GB):** train the blueprint with the Ataraxos recipe (damped self-play plus a generative model of the opponent's hand) instead of Student of Games self-play, and add a per-turn matrix solve at play time. It is cheaper to train, samples whole hands directly, and has open code. See "Alternative: the Ataraxos recipe"; the cloud budget below applies to the Student of Games path.

Key decisions this doc proposes:

- **Model each combat turn as a one-shot simultaneous matrix game** between public states. This is where Yomi's mixed strategies live and where search pays off most.
- **Start with a reduced game** (one matchup, small deck, short life) where exact exploitability is computable, so every later approximation can be checked against ground truth.
- **One network conditioned on both characters**, not one per pair. It shares structure across matchups and keeps the cost close to linear in the number of characters, with extra samples steered to rare matchups.
- **Explanations come from the search, not the network**: per-turn payoff matrices, equilibrium frequencies, beliefs over the opponent's hand, and per-option EV.
- **Matchup ratings come from the root game value with exploitability bounds**, cross-checked by head-to-head play, never from averaging self-play win rates during training.

## Game model

Yomi 2 is a two-player, zero-sum game with hidden hands, a chance element (deck order), and one blind choice per turn: the active player commits an opener face down before the defender chooses, so the defender picks without seeing it. Informationally that is a simultaneous-move matrix game, which is why equilibrium play is mixed. Rules below are from the [Yomi 2 rulebook on RulesPal](https://rulespal.com/yomi-2-road-to-morningstar/rulebook); the engine work in the sibling thread must confirm them.

**Turn shape (active player's turn)**

1. Draw 2 (first player draws 1 on turn one).
2. Main phase, each optional, at most once: Exchange, Ability, Power Up (discard a pair for super meter or a returned super), Gem Storm (once per game).
3. Combat: active player plays an opener face down; defender plays a card; reveal. Attacks beat throws, throws beat blocks and dodges, blocks and dodges beat attacks; speed and high/low break ties, and speed ties go to the active player.
4. The winner extends with a combo up to their character's max combo, with pumps; block, dodge, edge and knockdown effects carry into the next turn.

**Information**

| Public | Private to one player | Hidden from both |
| --- | --- | --- |
| Life, super meter, discard piles, hand sizes, deck sizes, edge/knockdown/push state, gem storm used | Own hand contents; the face-down opener until reveal | Deck order |

Because discards are public and deck lists are known, each player's belief over the opponent's hand is constrained to the unseen cards of a known deck. That is what keeps beliefs tractable (see Abstraction).

**What the engine must expose for training**

- A pure, deterministic `step(state, action, rng_seed)` with no Unity dependency, at least 10^5 steps per second per core for the full game.
- `legal_actions(state, player)`, `information_state(player)` and `public_state()` encodings, plus a canonical serialisation so search can hash and cache states.
- Undo or cheap state cloning for search.
- An [OpenSpiel](https://github.com/google-deepmind/open_spiel) game wrapper, so exploitability tools and baseline algorithms come for free.

**Open rule questions for the engine thread**: exact deck size and opening hand, life totals per character, super meter cap, the push rule, and whether the defender's card is truly committed before reveal in the digital version.

## Abstraction

The hard part is not the action space but the belief space: a hand of 8 cards drawn from roughly 30 unseen cards has millions of possible contents, so the per-hand value vectors ReBeL and Student of Games use in poker (1,326 hands) do not fit. The plan below keeps the game exact and abstracts only how beliefs are represented.

**Beliefs: marginals in, queried values out**

- Represent each player's range as per-card-name inclusion probabilities over their unseen cards (about 20 to 30 numbers), not a distribution over whole hands.
- The network takes (public state, both marginal vectors, a queried private hand) and returns that hand's counterfactual value and policy. Search calls it for the hands it actually holds in its tree, instead of asking for a value for every possible hand.
- Inside search, the opponent's range is a set of K sampled hands (start with K = 64, test 256) drawn to match the public constraints, reweighted by the opponent's strategy after each reveal.
- This gives up the exact soundness guarantee of Student of Games. The reduced game below measures how much it costs, by comparing against an exact solution.

**Actions: keep combat exact, compress the rest**

| Decision | Raw size | Treatment |
| --- | --- | --- |
| Opener and defence | Up to 12 cards × variants (high/low, pumps) | Exact. This is the matrix game the bot is for |
| Combo extension after a win | Sequences up to max combo | Enumerate legal combos, keep the Pareto set on (damage, super meter, cards spent, knockdown/edge); usually under 10 options |
| Main phase (Exchange, Ability, Power Up, Gem Storm) | Product of optional choices | Enumerate as one macro-action per turn, pruned by the policy head |
| Wild swing, hand-limit discards | Forced or small | Exact |

**Subgame decomposition.** Search roots at the start of each combat and looks one to two turns ahead; leaves sit at the next turn's start, where the network values them. Main-phase and combo decisions are one-player choices with no hidden move by the opponent, so they are solved inside the same tree as ordinary decision nodes.

**Reduced game for ground truth.** One matchup, decks cut to 10 to 12 cards, life scaled down, no gems or supers. It must be small enough for exact best-response computation in OpenSpiel. Grow it one rule at a time (supers, then gems, then full decks) and track how much exploitability each step adds.

## Algorithm

Use Student of Games ([Schmid et al., Science Advances 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118)): growing-tree CFR (GT-CFR) search over public belief states, guided by a counterfactual value-and-policy network (CVPN) trained by sound self-play. It is ReBeL's recipe plus a policy head that tells the search which branches to grow, which matters when a Yomi turn has many card and combo choices.

**Components**

- **Public belief state (PBS)**: public history plus, for each player, a belief over their private information (hand contents). The network reads a PBS and outputs a counterfactual value for each private state of each player, plus a policy prior.
- **GT-CFR search at each decision**: run CFR on a small lookahead tree rooted at the current PBS. The tree starts at one combat turn and grows toward the lines the policy head and current regrets favour. Leaves are valued by the CVPN, so the search never has to reach the end of the game.
- **Resolving between turns**: after each reveal, re-root at the new PBS and keep the opponent's counterfactual values as gadget constraints. This is what makes play safe (unexploitable in expectation) rather than just plausible.
- **Sound self-play**: both seats play from search; the PBSs visited, and random queries sampled inside each search tree, become training targets. The value target for a PBS is the value its own search produced, bootstrapped from deeper nets.

**Training loop**

1. Self-play workers run searched games with the current network and push (PBS, search values, search policy) records to a replay buffer.
2. A learner trains the CVPN on the buffer: Huber loss on counterfactual values, cross-entropy on the policy.
3. New weights go to the workers every few thousand steps. Matchups are sampled with extra weight on ones with high value-loss or high measured exploitability.
4. Evaluation workers measure exploitability on the reduced game and against a trained best-responder on the full game (see Evaluation).

**Baselines to keep running**

- Tabular MCCFR on the reduced game. It is the ground truth the SoG agent must match before it is trusted anywhere.
- A no-search policy (the CVPN's policy head alone). The gap between it and the searched agent measures what search adds and is a cheap regression signal.
- [OpenSpiel](https://github.com/google-deepmind/open_spiel) R-NaD or Deep CFR as an independent equilibrium method. Two methods that agree on a matchup value are much stronger evidence than one.

**Why not simpler methods.** AlphaZero-style MCTS assumes one best move and perfect information, so it cannot represent the mixed strategies that are the core of Yomi. Determinized MCTS suffers strategy fusion and never hides information on purpose. Pure policy-gradient self-play tends to cycle between counter-strategies.

## Alternative: the Ataraxos recipe

For a single desktop (RTX 5070 12 GB, 8 cores / 16 threads, 32 GB RAM), the Ataraxos recipe is the better primary path, with Student of Games kept as an optional search layer. Ataraxos ([Sokota, Farina et al., Nature 2026](https://www.nature.com/articles/s41586-026-11036-y); [arXiv 2511.07312](https://arxiv.org/abs/2511.07312v1); [MIT News](https://news.mit.edu/2026/game-playing-ai-stratego-new-champ-0930)) beat the top Stratego player 15-1-4 and reports about 1/500 of DeepNash's compute and 1/30 of its self-play games.

**How it works**

1. **Blueprint by damped self-play**: PPO-like policy optimisation with a reverse-KL pull toward a simple "magnet" policy and toward the previous policy, both annealed over training. Transformer policy and value networks of about 15M parameters each.
2. **Generative belief model**: a separate network trained on the final self-play games to sample the opponent's hidden pieces autoregressively, given everything the player has seen.
3. **Decision-time planning**: sample hidden states from the belief model, run depth-limited rollouts for each candidate move with the blueprint playing both sides, average the value estimates, and apply one magnetic mirror descent update to the blueprint's move probabilities. About 1.3 s per move on one H100 at 1,000 rollouts.

Training for full Stratego took 16 H100s for a week plus 4 H100s for 4 days for the belief model (about 3,000 GPU-hours, reported under $8,000). Code is reportedly open source under the AtaraxosAI GitHub organisation (not yet checked).

**Fit for Yomi**

|  | Student of Games (current plan) | Ataraxos recipe |
| --- | --- | --- |
| Hidden hands | Needs a belief over every possible hand; we would approximate with marginals and samples, giving up the guarantee anyway | A generative model samples whole opponent hands directly. A natural fit for drawing 8 cards from about 30 unseen cards |
| Training cost | Searches (CFR plus many network calls) on every self-play decision; CPU-heavy tree work on 8 cores | Plain batched self-play on the GPU; search only at play time |
| Desktop feasibility | One matchup feasible but slow; all matchups is a stretch | Plausible for all matchups with one conditioned network (estimate below) |
| Soundness | Safe resolving with exploitability bounds, in theory | No exploitability guarantee; search gains limited to one update step |
| Explanations | Per-turn payoff matrix and frequencies come for free | Per-option EV from rollouts comes for free; the payoff matrix needs an extra step (below) |
| Matchup ratings | Root value from the CVPN | Self-play values only, so the bracket from trained best-responders is essential |
| Maturity for us | No public code for this game class | Open code (Stratego, Hanabi, Dou dizhu) to adapt |

**Desktop estimate (to replace with measurements).** An RTX 5070 has very roughly a tenth of an H100's training throughput, so Stratego-scale training (about 3,000 H100-hours) is out of reach. Yomi is far smaller: Ataraxos averaged about 1,300 environment steps per Stratego game, against roughly 30 to 60 decisions per Yomi game, and Yomi networks can be 1M to 5M parameters. Together that suggests one matchup in days and the full character-conditioned network in several weeks on this machine. The engine must reach about 1M steps per second across 16 threads (about 60k per thread) to keep the GPU fed, which rules out a Python engine. 32 GB RAM and 12 GB VRAM are enough for networks and replay at this size.

**Hybrid we would build**

- Train the blueprint and the belief model the Ataraxos way.
- At each combat turn, use belief samples and rollouts to fill the opener-versus-defence payoff matrix (Yomi's matrix is small, about 12 × 12), then solve it as a matrix game. That restores the explanation layer and the Student of Games style local solve, at a cost of a few hundred rollouts per entry.
- Keep the staged path unchanged: the mini-game CFR answer key and the best-response agents matter even more here, because nothing else bounds exploitability.
- Measure on the mini-game which planner (one mirror-descent step or the full matrix solve) is less exploitable, and keep that one.

## Compute budget

The whole plan fits in roughly 2,000 to 5,000 GPU-hours plus commodity CPUs, about $5k to $12k at on-demand cloud prices, provided the engine runs headless at 10^5 or more steps per second per core. These are planning estimates, not measurements; phase 1 replaces them with real throughput numbers.

| Phase | Scope | Hardware | Wall time | Exit criterion |
| --- | --- | --- | --- | --- |
| 0. Reduced game | 1 matchup, small decks, tabular MCCFR | Laptop or 1 CPU box | Hours to days | Exploitability under 1% of the payoff range |
| 1. One full matchup | SoG with sampled beliefs, small network (MLP or 4-layer transformer over cards) | 1 GPU + 32 to 64 CPU cores | 1 to 2 weeks | Matches phase 0 on the reduced game; beats the no-search policy; trained best-responder gains under 3% |
| 2. All matchups | One network conditioned on both characters and gems | 4 to 8 GPUs + 128 to 256 cores | 2 to 4 weeks | Every matchup's measured exploitability under 3%; mirrors within 1% of 50% |
| 3. Ratings and analysis | Best-responders and head-to-head runs per matchup | Same cluster, mostly CPU | About 1 week | Matchup matrix with error bars (see Matchup ratings) |

**Throughput arithmetic (to check in phase 1).** A game has about 20 to 40 decisions. At 200 to 800 network calls per searched decision and about 50,000 batched calls per second per GPU, one GPU drives roughly 2 to 10 self-play games per second, or 200k to 800k games a day. The engine is the bottleneck only if it is slower than about 10^4 steps per second per core, which is the case for driving the Unity client directly; that is why the reimplementation comes first.

**Biggest cost levers**: search budget per move during training (run small searches for most games and full searches for a fraction), network size, and how many matchups get dedicated best-responder training in phase 3.

## Explainability

The bot can explain what it plays and why that mix is balanced, because the search builds those objects anyway. It cannot explain why its learned values are what they are, and a single sampled move is never "the reason". Design for the first and be honest about the second.

**Log at every decision (the "solve record")**

| Field | What a reader learns |
| --- | --- |
| Payoff matrix at the root turn (my options × their options, in win probability) | The read/counter structure: what beats what and by how much |
| Equilibrium frequencies for both players | The recommended mix, and what the bot expects the opponent to do |
| Per-option EV against the opponent's equilibrium | Indifference check: every played option should sit at the same EV; unplayed ones show how much worse they are |
| Belief over the opponent's hand (per-card marginals) | Range reasoning: "they have a Joker about 40% of the time" |
| EV loss of the move actually played (for human replays) | Solver-style review: where a player gave up value and how much |
| Leaf values that dominate the matrix | Which future positions the decision hinges on |

**Tools built on the records**

- **Replay reviewer**: step through a game and see the record at each turn, with sharp strategy shifts flagged as the spots worth studying.
- **Heuristic distillation**: fit shallow decision trees or sparse logistic models from interpretable features (life totals, hand size, known cards, combo potential) to the bot's frequencies. Report how much of the strategy each rule explains; these are summaries of the bot, not its reasoning.
- **Counterfactual probes**: change one feature of a state (one more card in hand, 10 less life) and show how the mix moves.

**Limits to state up front**

- The value network is a black box; errors in leaf values flow straight into the matrix.
- Large games have many equilibria, so a second training run can give a different, equally sound mix. Explanations describe this solution.
- Everything describes an approximate equilibrium, so each record carries the agent's exploitability estimate.

## Matchup ratings

Each character pair has one well-defined number: its game value, the win probability when both sides play equilibrium. Report that value per matchup with an interval derived from exploitability, and rank characters with the meta-game Nash rather than a plain average.

**How to estimate each matchup value**

1. **Root value**: the CVPN's value at the opening PBS, averaged over both seats and over opening deals. Cheap, but it inherits any network bias.
2. **Head-to-head play**: the searched agent as A against the searched agent as B, both seats, with variance reduction (subtract the value net's prediction at each turn as a control variate). 10,000 plain games give about ±1 percentage point at 95%; control variates typically cut the games needed several-fold.
3. **Bracket with best responses**: train a best-responder against each side. The value lies between what A guarantees and what B guarantees:

```latex
u(\sigma_A, \mathrm{BR}(\sigma_A)) \;\le\; V^*_{A\,\mathrm{vs}\,B} \;\le\; u(\mathrm{BR}(\sigma_B), \sigma_B)
```

A trained best-responder is weaker than a true one, so on the full game this bracket is optimistic; on the reduced game it is exact. Report the matchup as "value from (1) and (2), interval from (3)" and flag any matchup where (1) and (2) disagree by more than the interval.

**Pitfalls of averaging self-play results**

| Pitfall | What goes wrong | Fix |
| --- | --- | --- |
| Averaging win rates logged during training | Mixes in early, weak policies and a moving opponent; measures the learning curve, not the matchup | Measure only with frozen checkpoints after training |
| Uneven training across characters | A complex character is learned more slowly, so it looks weak when it is really undertrained | Check per-character exploitability; oversample high-loss matchups; compare ratings across two checkpoints |
| Seat and first-turn asymmetry | Speed ties go to the active player, and the first player draws one fewer card on turn one | Always play both seats equally and report the seat split as a diagnostic |
| Last iterate vs average strategy | CFR-style methods converge in the average; the latest policy can oscillate | Evaluate the search policy (which re-solves each turn) or the averaged policy, not a raw policy snapshot |
| Self-agreement | A single network playing itself shares blind spots, so both sides miss the same exploit | Cross-play against independently trained seeds and against best-responders |
| Reward that is not win/loss | Training on life differential optimises margin, not win probability, and changes the value | Terminal payoff is win/loss, with time-over decided by remaining life as in the rules |
| Averaging across opponents for a tier list | Matchups are non-transitive; a uniform average depends on the field and hides counters | Solve the pick meta-game (characters × characters matrix) and report its Nash mix, plus the transitive/cyclic split |
| Too few games | 1,000 games leave about ±3 points at 95%, enough to swap most adjacent ratings | Size runs from the target interval; use control variates |

**Sanity checks**: every mirror within 1 point of 50%; the matrix antisymmetric (A vs B plus B vs A equals 100%) to within error; results stable across two training seeds.

**Two ratings, not one.** Equilibrium ratings answer "who wins with no mistakes". Publish alongside them a population rating against a handicapped or human-fitted opponent, since characters that win by punishing predictability, or that are hard to execute, rate differently among people.

## Staged path, evaluation and risks

Bootstrap up to Student of Games in cheap steps rather than starting there. Each step costs days, not weeks, and each leaves behind a test or a baseline the next step needs. Skip a PPO-style deep RL detour: it cycles in games like this and its results do not transfer to the equilibrium agent.

**Staged path**

1. **Random and scripted bots** (days). Random legal play and a few hand-written styles (always block, attack-heavy, greedy damage) fuzz the engine for crashes, illegal states and rule mismatches against traces from the real game. Mirror win rates near 50% are the first sanity check.
2. **Tabular CFR on the mini-game** (phase 0). Exact equilibrium, exact game values and exact exploitability for one cut-down matchup. This is the answer key every later agent is graded against.
3. **Best-response agents**. Exact best response on the mini-game, then a trained best-responder (search plus learned values against a frozen opponent) for the full game. These are the exploitability meter for every later step, including the ratings bracket.
4. **Warm-start the networks**. Pretrain the policy head on CFR average strategies and the value head on CFR values from the mini-game and its growing variants, plus scripted-bot games for coverage of the full game. This shortens the noisy early phase of self-play; it is a head start, not a target.
5. **Blueprint plus search on one full matchup (Ataraxos hybrid on the desktop, Student of Games with cloud compute)** (phase 1), then **all matchups with one conditioned network** (phase 2), then **ratings** (phase 3).

**Evaluation at every stage**

- Exploitability: exact on the mini-game, trained best-responder on the full game. The only metric that gates progress.
- Head-to-head against the previous checkpoint and against the no-search policy, both seats.
- Mirror and antisymmetry checks from Matchup ratings.
- Belief calibration: how often the opponent actually holds a card the bot gave 30% to, measured on held-out games.

**Risks**

| Risk | Effect | Mitigation |
| --- | --- | --- |
| The engine reimplementation diverges from the real game | Ratings describe a different game | Differential tests against recorded traces from the hooked client |
| Sampled beliefs lose too much accuracy | Exploitable play in card-counting spots | Measure on the mini-game; raise K; add hand-feature summaries to the network input |
| Full-game best-responders are too weak | Exploitability and rating intervals look tighter than they are | Use several best-responder seeds; report the strongest; treat intervals as optimistic |
| Balance patches | Ratings go stale | Keep rule data in config files; fine-tune from the last network on affected matchups |

**Open questions**

- Which matchup to use for the mini-game: two characters with simple abilities and few supers is the safest first choice.
- Whether gems are in scope for the first ratings, or added once the character matrix is stable.
- Whether human replay data is available for the population ratings.
