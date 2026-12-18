# R-NaD magnet schedule

**Question:** Does refreshing the magnet to the converged regularized policy (R-NaD) remove the alpha bias that caps the fixed point?

**Design:** Within one run, set the magnet to the current net when the stage plateaus (or every N in {50, 200} iterations), not to a fixed checkpoint or another population. Mini-game first: does exploitability keep falling past the 3-5% floor? Then a full-game arm of 1,000+ iterations.

**Cost:** Low.

**Counts as a yes:** Mini-game exploitability below the alpha=0.1 floor (0.037 last iterate on v0, 0.058 avg on v1).

**Depends on:** minigame-testbed. sp2 (refresh every 20, drifted) and sp3 (fixed, pulled back) bracket the right rate.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Status (2026-12-07):** magnet every 200 is in the 0125 mini sweep; the full-game slow-magnet arms (0106/0107) are the matching test.
