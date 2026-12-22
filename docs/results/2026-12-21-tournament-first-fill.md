# The first full round robin of the islands' nets
Date: 2026-12-21
Jobs: 0400-tournament-fill (most pairs were already played by the update after S round 1)

## Setup
`python/tournament.py`: each island's newest main and its best by sealed score, 512 games a pair (about +-4 points), both seats. Score: the mean win rate over opponent lineages, its own left out.

## Result
Order after S round 1 (22 nets): D r37 0.640, D r43 0.635, R r10 0.616, R r5 0.614, Q r6 0.604, P r8 0.600, E r25 0.584, P r1 0.582, Q r1 0.577, N r1 0.560, N r4 0.553, F r25 0.537, S r1 0.511, G r8 0.495, H r8 0.488, J r42 0.446, J r40 0.438, K r35 0.398, M r29 0.393, M r28 0.383, K r34 0.382, I r18 0.353.
D r43 beats D r37 62% head to head and every net of another island.

## Read
The hypothesis (E r25 above E r10, D r43 above D r12, each by 0.02) cannot be read from this table: the second net of an island is now its best by sealed score, so E r10 and D r12 are not in it. The sealed scores answer it instead, in its favor (docs/results/2026-12-21-sealed-backfill.md). The table and the sealed score agree on the groups (D, R, Q, P and E on top, I, K and M at the bottom) but not on the first place: the sealed score puts R and E over D, the tournament D over both.
