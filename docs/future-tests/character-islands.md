# Character islands

**Question.** Does it help to give each group of characters its own island league, so a group's play can drift to its own
optimum, and then to combine them?

**Design.** Islands keyed by character group (for example by the tier list: S, A, B, C, D) where the net always plays a
character from its group (YOMI_FORCE_CHAR extended to a set). Migration as now, through the opponent pool. Assemble by
using the group's island net (or its patches) when playing that character.

**Cost.** The most complex of the ideas: a character-set force in the engine, five or more islands sharing one GPU, and
a play-time switch between nets.

**A yes looks like.** The assembled per-group net beats a single net trained for the same total compute.

**Depends on.** patch-league. If patches deliver most of the gain, islands add little.
