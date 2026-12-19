# PPO knobs: clip, batch, annealing

**Question:** Are the plateau's last points a noise floor from a constant learning rate, constant regularization, wide clip and small batch?

**Design:** Mini-game sweep, then the winner on the full game: clip 0.2 vs 0.05 vs 0.02; games per iteration 4,096 vs 16,384; learning rate on a power-law decay (lr_t = lr_0 / (1 + t/T)^0.5); alpha annealed on a power law with the magnet refreshed (annealing alpha with a fixed magnet hurt on the mini-game).

**Cost:** Low: flags exist or are one-liners.

**Counts as a yes:** Mini-game: 20%+ lower exploitability. Full game: 2+ panel points on 2 seeds.

**Depends on:** minigame-testbed. Ataraxos ablations found each schedule mattered across 3 seeds; VRPO's best clip was 0.02.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Status (2026-12-07):** clip 0.02 is in the 0125 mini sweep.
