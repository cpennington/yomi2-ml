# Endgame benchmark on the real engine

**Question:** How far is the net from a solved endgame, by character and matchup? A character-aware, local measure of
exploitability on the real game (full characters, the engine's rules), where the mini-game only has stand-in cards.

**Design:** Sample self-play positions where both players are within 1-2 hits of death. At each, sample opponent hands
consistent with the public history (uniform, or from the hand guesser), and solve the remaining 1-2 turns with CFR on
copies of the engine (as OpenerSearch copies the game), the samples sharing one game tree over the opponent's
possible hands. Measure the net's expected loss against that solution (its value under the net's policy vs the solved
value, and the best-reply gain against the net), by character and matchup. By-products: value targets for the value
net and search targets (solved endgame policies) for distillation or for checking decision-time search.

**First step:** count the legal move sequences per late-game combat turn (openers, responses, combo and ability
choices) on sampled positions, to see how deep an exact solve can go (about 1 h).

**First step done (2026-12-25, research log):** one combat from a late opener has a median of about 100 states (at most 16,000), so it can be solved
for many sampled hands; up to the next combat it is a median of 67,000 and four in ten are over 100,000, too many. So: one combat, with a value for
the states after it. Command: `Yomi.ReplayReview --net <dir> --endgame <file.jsonl>`.

**Second step (2026-12-25):** the opening cards of one combat are solved over sampled hands of both players, the net playing the combos and pricing the state after the combat:
`Yomi.ReplayReview --net <dir> --combat <file.jsonl> --also <dirs>`, then `python/combat_gap.py <file.jsonl>`. Job 0419c-combat-gap.
`--weigh 200` deals the hidden hands by how their owner has played instead of evenly, and `python/daily_puzzle.py <file.jsonl> --out data/puzzles` turns such tables into the replay site's daily puzzles.

**Caveats:** near-exact only (sampled hands, not the full belief); combos and abilities make the branching large, which
limits the depth to one or two turns; it measures local, not global, exploitability (the position is reached by the
net's own play, and mistakes that lead into bad endgames are not counted).

**Cost:** Low for the count; medium for the solver (engine copies per node) and the sampling harness.

**Counts as a yes:** the benchmark separates nets the panel ranks differently by at least its sampling error, and
points at characters or matchups where the net loses the most.

**Depends on:** nothing; priority below the queued mini-game and full-game tests.

Source: idea from Cale, 2026-12-07.
