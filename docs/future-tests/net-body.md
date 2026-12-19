# Residual + LayerNorm body and classification value loss

**Question:** Was 'wider is no better' a property of the plain ReLU MLP rather than of the game?

**Design:** Body: residual MLP blocks with pre-LayerNorm (SimBa style). Value: HL-Gauss classification over 51 bins on [-1, 1] instead of tanh + MSE. Train from the imitation warm start at 1,024 and 2,048 wide for 300 self-play iterations, 2 seeds each; compare with the current body under the same budget.

**Cost:** Low-medium: hub kernel needs LayerNorm and residual support.

**Counts as a yes:** Wider residual net beats the plain net by 2+ panel points on 2 seeds, or the value head's held-out MSE drops below the life+matchup baseline (0.721) by 10%+.

**Depends on:** None. SimBa, Stop Regressing (HL-Gauss), Lyle et al. on LayerNorm and plasticity.

Source: literature review 2026-12-07, https://claude.ai/artifact/XvaNzEYRbkvjVBY4xcbKmy
