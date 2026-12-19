# Plasticity check, then reset-and-distill

**Question:** Has the long-trained main lost the ability to learn (dormant units, weight norm growth)?

**Design:** Diagnostic: fraction of ReLUs never active over 100k positions, weight norms and feature effective rank, for imitw, sp6 and the current mains. If dormant fraction is high (20%+) or rising: distill the current main into a freshly initialized net (policy KL + value), then continue self-play; compare learning speed with the original over 300 iterations.

**Cost:** Diagnostic: minutes. Distill: a few hours.

**Counts as a yes:** Distilled net gains 2+ panel points more than the original over the same 300 iterations, on 2 seeds.

**Depends on:** None. Plasticine, Reset & Distill, Lyle et al.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy
