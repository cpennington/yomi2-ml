# Do the nets know what the opponent can still do?
Date: 2026-12-23
Jobs: 0416a-option-probe

## Setup
D r49, E r25 and R r13, about 95,000 positions each from their own games against Hard and themselves (python/option_probe.py). For six kinds of answer, the chance that the opponent holds at least one is computed exactly from the public counts. Two linear probes: can that chance be read from the net's best hidden layer (R2), and how much does it add to that layer when predicting what the opponent really holds (explained log-loss, standard error over blocks of games).

## Result
What the computed chance adds to the best layer, all positions:

| kind | D r49 | E r25 | R r13 |
|---|---|---|---|
| any block | 0.036 (0.004) | 0.036 (0.003) | 0.041 (0.006) |
| full block | -0.001 (0.006) | 0.006 (0.005) | 0.012 (0.003) |
| dodge | 0.059 (0.003) | 0.056 (0.004) | 0.068 (0.005) |
| throw | 0.044 (0.003) | 0.064 (0.003) | 0.064 (0.004) |
| reversal | 0.077 (0.006) | 0.093 (0.007) | 0.088 (0.007) |
| burst | 0.011 (0.002) | 0.015 (0.002) | 0.017 (0.004) |

Where the opening cards are picked it adds 0.034 to 0.049 for blocks, 0.023 to 0.045 for dodges, 0.011 to 0.038 for throws and 0.041 to 0.048 for reversals. The best layer holds the computed chance with an R2 of 0.76 to 0.89 for these four kinds. The raw input alone gives 0.62 to 0.66 for blocks and 0.74 to 0.91 for the other three, so only for blocks have the layers worked out clearly more than the input shows.

## Read
The hypothesis (the nets know it already, less than 0.01 added) is refuted: the bar was 0.02 at over two standard errors for two kinds in two nets, and four kinds pass in all three. Full block and burst do not pass.

The nets have a rough idea of what the opponent can still do, not the exact chance. The layer alone still predicts the opponent's cards better than the chance alone in every kind, because it also reads how the opponent has played.

Limits: a linear probe can miss knowledge held in another form, and better knowledge need not give better play. So the next step is the training arm the hypothesis named: the inputs for blocks, dodges, throws and reversals, against the same net without them.
