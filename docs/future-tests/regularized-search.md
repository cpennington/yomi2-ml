# Regularized decision-time search on the full game

**Question:** Does search at combat decisions, regularized toward the blueprint, beat the raw net?

**Design:** At each combat opener: sample 8-16 opponent hands (hand guesser or uniform over consistent hands), fill the opener x response payoff matrix per sample using the value net, and take one magnetic mirror descent step from the blueprint mix with a reverse-KL penalty (Ataraxos), instead of a per-sample opponent best reply. Second variant: port the safe hand-aware nested re-solver from the mini-game (Stage 5). Score vs Hard AI, vs the blueprint head to head, and on the panel.

**Cost:** Medium-high: a per-decision solve in the hub; play is slower, so evaluation only at first.

**Counts as a yes:** Beats its blueprint head to head by 55%+ over 4,096 games, and does not lose to it vs Hard AI.

**Depends on:** None, but a better value net makes it stronger. Prior unregularized search lost (0.778 to 0.681 vs opp), as Ataraxos reports for search without the KL term.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy
