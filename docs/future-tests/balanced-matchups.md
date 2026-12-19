# Balanced matchups

**Question.** Games deal characters and gems at random, so with 22 x 22 matchups and 6 x 6 gem pairs an iteration of 2,048
games gives about 4 games per character matchup and well under 1 per full combination. Does an even deal across matchups
(for example a Latin-square deal, each iteration covering every character pair about equally) learn matchup knowledge faster?

**Design.** Change the deal in src/Yomi.Headless/Program.cs (SetupDealt) so a seed-derived schedule cycles through all
character pairs and then gem pairs instead of independent random draws. Keep the seed-to-deal mapping deterministic.
Arm: the standard 1,500-iteration arm with the balanced deal vs rv-base on the same seeds, scored on the panel and the
per-character table (python/char_breakdown.py).

**Cost.** A small engine change and two arms. Needs an engine publish (python/publish_engine.py).

**A yes looks like.** A higher panel mean, or a flatter per-character table (smaller spread of characters playing worse), at equal compute.

**Depends on.** Nothing.
