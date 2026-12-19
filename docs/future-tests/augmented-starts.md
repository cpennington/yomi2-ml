# Data-augmented game starts

**Question:** Does starting a share of self-play games from logged mid-game positions help the net learn rare situations?

**Design:** 25% of games start from positions sampled from Hard-vs-Hard games (and later human replays), with a binary 'augmented start' input; evaluate with the flag at 0. Needs the engine to replay a seed and move prefix to reach a position.

**Cost:** Medium: engine support for starting from a replay prefix.

**Counts as a yes:** 2+ panel points on 2 seeds, with no loss on root-start play.

**Depends on:** Replay support in the engine. Paper: DAGS, https://arxiv.org/html/2605.14379v1

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy
