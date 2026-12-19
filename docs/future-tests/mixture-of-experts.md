# Mixture of experts (per character or per matchup)

**Question.** Adapters add a low-rank correction to every hidden layer. A mixture of experts instead routes each position
through one of several full sub-networks (one per character, or per matchup) chosen by the character keys. Does the extra
capacity help more than low-rank corrections?

**Design.** Replace the second and third hidden layers with K expert layers selected by my character (K = 22), sharing the
first layer. Initialize each expert as a copy of the generalist layer, so the net starts equal to the generalist. Train as a
frozen-base specialist per character (only that expert learns) and compare with the adapter patch of the same character.

**Cost.** A new layer type in the trainer and the hub (Gpu.cs). Larger than the adapters change, and about 22 times the
parameters in those layers (memory is fine at 1024 hidden). Do this only if the adapter patches show a gain but a low ceiling.

**A yes looks like.** An expert patch gains clearly more than the adapter patch for the same budget.

**Depends on.** The frozen-base specialist results and the opponent and gem adapter tests.
