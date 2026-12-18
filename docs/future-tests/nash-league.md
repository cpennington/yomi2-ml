# Nash meta-solver over the league

**Question:** Does sampling league opponents by the meta-Nash of the payoff matrix (PSRO) beat (1 - win rate)^2 weighting, and is the Nash mixture of the population less exploitable than any member?

**Design:** Build the payoff matrix from the ladder; solve its Nash; weight league sampling by it; also score the mixture agent (pick a member per game by Nash weight) with a fixed-budget exploiter.

**Cost:** Low: payoff data exists from ladders.

**Counts as a yes:** Mixture exploiter rate 3+ points below the best single member; or the Nash-weighted league gains 2+ panel points on 2 seeds.

**Depends on:** eval-power (exploiter score).

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy
