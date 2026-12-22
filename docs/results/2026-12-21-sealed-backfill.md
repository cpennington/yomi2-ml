# Were the older nets as strong as the old panel said? Sealed scores for 26 mains
Date: 2026-12-21
Jobs: 0395-sealed-backfill

## Setup
`python/panel.py` on mains from before the sealed panel existed (E r7 to r13, G r4 to r8, H r3 to r7, D r10 to r29), 2,048 games against each of the six sealed mains, plus each island's newest main again (for the per-character table).

## Result
| Island | Older rounds: sealed score | Newest |
|---|---|---|
| E | r7 0.438, r8 0.470, r9 0.491, r10 0.520, r11 0.556, r12 0.577, r13 0.605 | r25 0.708 |
| D | r10 0.498, r12 0.540, r13 0.565, r17 to r19 0.615, r23 0.646, r28 0.663, r29 0.665 | r43 0.684 |
| G | r4 0.411, r5 0.446, r6 0.462, r7 0.499, r8 0.529 (0.519 on the second run) | r8 |
| H | r3 0.435, r4 0.465, r5 0.499, r6 0.505, r7 0.535 | r8 0.563 (a sealed member: one of its six opponents is itself) |

Win rate against Hard AI went the other way: E r9 0.855 against E r25 0.775, D r10 0.813 against D r43 0.756. A second run of the same net moved its score by at most 0.010 (twelve nets scored twice).

## Read
The hypothesis held: no E net of r7 to r13 is above E r25, no D net of r10 to r29 above D r37 (0.688). No island had passed a peak; the old panel mean fell only because the nets gave up some of their edge over weak opponents while they got better against strong ones. G and H stopped at round 8 while still climbing about 3 points a round, so they were cut off early, not finished.
