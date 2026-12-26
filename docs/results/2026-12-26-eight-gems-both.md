# Orange and Diamond after six more rounds: is the rest of the gap the gems or the nets?
Date: 2026-12-26
Jobs: 1227c-gems8-both

## Setup
As 2026-12-26-eight-gems-loop-u.md: each net with every gem against U r9 and Hard AI, 4,096 games a seat, the other seat dealt from all eight gems (standard error of a cell 0.006). U trains on eight gems from round 11, T from round 17.

## Result
Against U r9:

| net | six old gems | Orange | Diamond | old less new |
|---|---|---|---|---|
| U r9 | 0.523 | 0.394 | 0.454 | 0.099 |
| U r16 | 0.606 | 0.484 | 0.564 | 0.082 |
| U r22 | 0.639 | 0.518 | 0.605 | 0.078 |
| T r15 | 0.478 | 0.355 | 0.410 | 0.096 |
| T r22 | 0.591 | 0.470 | 0.547 | 0.082 |

Against Hard AI:

| net | six old gems | Orange | Diamond | old less new |
|---|---|---|---|---|
| U r9 | 0.853 | 0.782 | 0.815 | 0.054 |
| U r16 | 0.857 | 0.786 | 0.814 | 0.057 |
| U r22 | 0.857 | 0.790 | 0.822 | 0.051 |
| T r15 | 0.847 | 0.769 | 0.808 | 0.058 |
| T r22 | 0.860 | 0.797 | 0.817 | 0.053 |

Sealed score, six gems only: U r17 to r22 0.646 to 0.653, T r17 to r22 0.617 to 0.626 (T r15 0.615).

## Read
T: not held. The new gems gained 0.013 more than the old ones where 0.02 was asked for, within about two standard errors of nothing. The old gems lost nothing.
U: the gap closed by 0.004 from round 16 to 22, less than the 0.01 asked for. By the rule written beforehand the rest is more likely the gems themselves. Both lines come to the same gap of about 0.08 against U r9 (Orange 0.12, Diamond 0.03 to 0.04 below the old gems).
So the nets have picked up most of what there was to learn about the two gems early on, and the training goes on with all eight. Not excluded: that both lines miss the same way of playing Orange, since they learn alike.
