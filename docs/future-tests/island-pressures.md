# Different training pressure per island

**Question.** Islands share one recipe and one opponent pool, so they may drift together. Do islands with different
pressures stay different, and does that diversity help the population?

**Design.** Give each island one setting that differs, for example: Hard AI fraction (0.1 vs 0.34), the reward (win only vs
a small bonus for health margin), the character sampling (uniform vs weighted toward weak characters), or the opponent
pool mix (more or fewer exploiters). Measure with the panel profile and the weight distance used for the islands comparison
(data/full/exp, scratch script in the 2026-12-07 thread).

**Cost.** Per-island option files already exist for the trainer arguments (data/full/<island>.<population>-args); the
rest is choosing the settings.

**A yes looks like.** The islands' panel profiles stay distinct and the best island pulls ahead, or a blend does (island-crossover).

**Depends on.** The islands comparison; the revert arms (Hard 34 vs 10) show how sensitive strength is to one setting.
