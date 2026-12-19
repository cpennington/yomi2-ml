# EMA or averaged weights as the played net

**Question:** Does an exponential moving average of the weights (or a uniform average of the last N checkpoints) play stronger and less exploitably than the last iterate?

**Design:** Keep an EMA of the policy weights in full_stream (decay 0.99 per iteration, also try 0.995) and save ema.pt beside last.pt. As a zero-code first pass, average the weights of the last 5 kept checkpoints of an arm run with KEEP_CKPTS=1. Score last, EMA and average on the panel and with a fixed-budget exploiter.

**Cost:** A few lines in the trainer; one panel run and one exploiter per candidate (about 1.5 h each).

**Counts as a yes:** EMA beats last.pt by 1+ panel point on 2 seeds, or lowers the exploiter's win rate by 2+ points.

**Depends on:** None. Mini-game evidence: the linear average reached 0.018 exploitability vs 0.037 for the last iterate (docs/mini-game.md, Stage 4c). Ataraxos and VRPO both play an EMA.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy

**Status (2026-12-07):** built. full_stream --ema 0.99 (default) saves ema.pt and ema-<iter>.pt; arm.sh scores exp-<name>-ema on the panel. First readings: queue jobs 0106/0107 (slow magnet), 0120 (base-s2), 0150 (long stage, EMA at every 500).
