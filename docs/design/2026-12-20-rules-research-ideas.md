# Yomi 2 rules: research ideas we may have missed

Dec 20, 2026

The rules say that each turn’s main phase and each combo are one-player planning problems that end in a single simultaneous card choice. That structure points to three new ideas for the weak in-between play: a resource ledger that prices cards against life, an exact combo planner, and a main-phase planner that scores each resulting hand by solving the next combat’s payoff matrix over redrawn opponent hands. Five smaller ideas are audits and inputs taken from the rules and the strategy guide.

## Ideas ranked

The order is by expected payoff for the in-between play. The build order differs, because ideas 1 and 3 need idea 2’s ledger as their leaf value.

| # | Idea | Rule it comes from | Cost | Counts as a yes |
| --- | --- | --- | --- | --- |
| 1 | Main-phase planner with a combat-matrix leaf | The main phase is one player’s turn (each action once, any order), then one simultaneous opener whose result the rules fix by type, speed, high/low and the active player winning ties | Medium; needs 2 and 3 | Planner picks the redrawn-label best option at least 45% of the time (nets 39 to 42%); net plus planner beats the net alone by 2 or more points vs Hard and on the panel |
| 2 | Resource ledger: price cards, meter and position in life points | Hand size is the main resource (blocks draw and return, dodges and combos spend, power-up costs a pair, hand limit 12). The designer’s own solo bots track only life and hand size | Low (CPU fit on logged games) | One-combat ledger change predicts the game result better than three-combat damage (correlation 0.39) |
| 3 | Exact combo planner | After a won combat the combo is a one-player choice: combo points, combo-type symbols, chain meter, free pumps, and only the last move sets knockdown or the edge | Low to medium | Planner beats the net’s combo picks on ledger value; net plus planner gains at least 1 point |
| 4 | Character technique audit | Innates and abilities set thresholds, e.g. Setsuki draws 4 when she starts either player’s turn with 4 or fewer cards | Low (log scan, then branching) | A measured gap: nets reach the trigger less often than they could, and branching shows it costs life |
| 5 | Opponent option-availability inputs | Players read the public discard pile: no dodges left makes fast attacks safe, a missing block leaves that side open | Low (probe first, then about 12 inputs) | Probe shows the net does not already encode them; with inputs, main-phase best-option rate rises |
| 6 | Once-per-game resources: gem storm and burst timing | Storm once a game for two turns and blocks the opponent’s storm; one burst (speed 14, unsafe on block) | Low (audit with existing branch data) | Nets’ use timing differs from the branched best timing by a measurable amount |
| 7 | Hand-size opponents from the solo bot design | Solo bots are d8 tables of openers per hand-size row plus knockdown rows | Medium | New style opponents that league nets lose more to than to logit-tilt bots |
| 8 | Time-over check | A second empty-deck draw ends the game; more life wins | Very low | Share of games reaching the first reshuffle or time over is above 1 to 2% |

## Details for each idea

### 1. Main-phase planner with a combat-matrix leaf

During your own main phase the opponent does nothing, so the main phase is a small one-player search. Exchange, ability, power-up and gem storm are each optional and allowed once, in any order. That gives tens to a few hundred distinct resulting hands, not a tree.

- For each resulting hand, redraw the opponent’s hidden hand K times, as job 0005 does (`YOMI_CF_DETERMINIZE`).
- For each redraw, build the matrix of my openers against theirs. Each cell is the engine’s combat result, plus the best combo from idea 3, plus idea 2’s ledger value of the state that follows.
- Solve it as a game: a linear program on the averaged matrix, or the hand-aware version (an opponent mix per sampled hand) that the Ataraxos explainer flagged on 2026-12-03.
- Choose the main-phase sequence with the best game value. Use it as a test bot (the net for openers, the planner for the main phase) and as a distillation target.

Why it is new: opener search (2026-12-05) used the value head as its leaf, and that head is weak (MSE about 0.69). The counterfactual labels (jobs 0001 to 0006) score options by three combats of Hard’s play. The matrix leaf needs neither: the rules settle the next combat exactly, and only the state after it needs a value. It also scores a hand against an opponent who adapts, not against Hard’s fixed habits.

Risk: the next combat alone misses what a hand is worth on the opponent’s turn. The ledger must therefore count defensive coverage (both blocks, a dodge, a reversal). Otherwise the leaf would reward spending blocks.

### 2. Resource ledger

Fit a logistic model of the game result on states at combat boundaries. Inputs: life difference, hand counts, meter, knockdown or edge, burst still held, blocks held (high and low), dodges, throws, reversals (speed 11 or more), storm unused, and cards left before time over. Data: 100,000 or more logged league games, fitted on the CPU.

Outputs:

- An exchange rate, such as one card is worth X life. That is a readable number to check against player lore.
- A leaf value for ideas 1 and 3.
- A relabelling of the branched data: score each option by the ledger change one combat later. One combat had a cleaner signal than three in the horizon test, but damage alone predicted winning poorly (correlation 0.21). Pricing the hand too may get the cleaner signal without the short-horizon bias.

The ledger is for ranking options at one decision. Shared state then cancels out, so it can rank well even though a value net on whole positions is weak. The branched data would need the end-of-horizon hand, meter and knockdown fields added.

### 3. Exact combo planner

After you win a combat, the combo is mostly a one-player choice. A hand holds at most 12 cards, and max combo is about 5 to 8 points, so every legal combo can be listed. The rules that make this a real trade:

- Chains of normal attacks (A into B into C) give 1 meter per step at once, which can pay for a super later in the same combo.
- Pumps add damage by discarding cards but cost no combo points.
- Only the last move gives knockdown or the edge. A shorter combo that ends on a knockdown move can beat a longer one.
- The strategy guide says to keep fast A and B normals rather than tack them on for 3 damage.

Score each combo by damage plus the ledger value of the hand, meter and knockdown it leaves. The same planner covers the single hit-back after a dodge or after blocking an unsafe move. Phase 31 picks are 44% best now. This is the cheapest planner to build and test.

### 4. Character technique audit

The player’s Setsuki remark points to a class of skill that per-character adapters were meant to catch, but no test measures it directly. Speed of the Fox draws 4 cards when Setsuki starts either player’s turn with 4 or fewer cards. A good Setsuki ends her own combo at 4 or fewer so she refills before defending. Bag of Tricks also draws 4 when it leaves her at 4 or fewer.

For each character, write the trigger from its innate and ability, then count from game logs:

- how often it fires;
- near misses, such as Setsuki ending her turn at 5 or 6 cards when a longer combo or a power-up would have reached 4;
- the same for Hard, and for human replays if the replay site has them.

Then branch at near-miss states to price the miss. Other triggers to check: Jaina with both blocks in discard, Grave’s second exchange, DeGrey’s damage when low on cards, and Midori’s dragon form. If gaps show up, add a distance-to-trigger input per character.

### 5. Opponent option-availability inputs

The speed inputs already count cards for the fastest attack and throw. Extend the same counting to the chance that the opponent holds a high block, a low block, any dodge, any throw, or any reversal, and whether their burst is still unseen. Add the same for me, for about 12 inputs that start at zero like the gem inputs. First check with the existing probes (`interp_probes.py`) whether E r25’s last layer already encodes these. If it does, skip the inputs.

### 6. Gem storm and burst timing

Both are once-a-game resources, so when to use them is a stopping problem. Rule details that matter:

- Storms last two turns and block the opponent’s storm while active.
- Diamond’s storm fetches the burst back, and Orange’s burst refreshes the storm.
- The guide suggests Red storm right after a knockdown, when the opponent may lack a dodge or throw.

Audit when nets use each one (turn, knockdown state, opponent options left). Compare with the branched value of using against holding at those states. The branched data already has gem storm options (+0.3 life on average).

### 7. Hand-size opponents from the solo bot design

The official solo bots are d8 tables: one row of openers per hand size, extra rows for knockdown, and hand-size changes per outcome. That is how the designer chose to vary style. Opponents built as opener mixes by hand size and knockdown would vary style along that axis, which logit tilts (job 0310) do not. They would add style variety to pools and to the in-context opponent family. The same abstraction (life, hand size, meter, knockdown) is small enough to solve exactly, which gives a second estimate of the card-for-life rate in idea 2.

### 8. Time-over check

The first empty-deck draw reshuffles the discard, except both blocks and one copy of each super. The second ends the game, and more life wins. If league games reach time over often, a leader could stall and burn its deck. Count how often games reach the first reshuffle and time over. Add a draws-left input only if the share is above 1 to 2%.

## Rules the project already uses

These came up in the rules but are already covered, so they are not on the list. I checked them in `FullEncoder.cs` and the decompiled engine.

- **Known cards in the opponent’s hand.** The four searched opening cards (both blocks, a throw, the burst) and cards fetched from the discard are kept in the engine’s `revealedHandCards` and encoded.
- **Card counting.** Unseen copies per rank, card-property histograms for both sides, and the speed breakpoints from the speed inputs.
- **Recent play.** The last 6 combats, and per-game opener rates in 5 situations.
- **Hidden cards in labels.** Labels averaged over redrawn hidden cards (job 0005) and distillation on them (job 0006, pending).
- **Rules mechanics.** Knockdown, edge, speed ties, projectile levels, armor and the hand limit are all applied by the engine itself.
- **Game-flow caps and the expansion gems.** Move caps and Orange and Diamond (island N) are in place.

## Sources

- [Yomi 2: Road to Morningstar rulebook (RulesPal)](https://www.rulespal.com/yomi-2-road-to-morningstar/rulebook)
- [Yomi 2 solo rules and bot sheets (RulesPal)](https://www.rulespal.com/yomi-2-road-to-morningstar/solo)
- [Yomi 2 beginner strategy (Mizuumi wiki)](https://mizuumi.wiki/w/Yomi_2/Strategy)
- [Yomi 2 gems (Mizuumi wiki)](https://mizuumi.wiki/w/Yomi_2/Gems)
- [Yomi 2 Setsuki (Mizuumi wiki)](https://mizuumi.wiki/w/Yomi_2/Setsuki)
- Project: docs/research-log.md and docs/results/2026-12-20-\*.md in the yomi2 repo, read 2026-12-20.
