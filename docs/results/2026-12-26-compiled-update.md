# torch.compile makes the update faster but not the same

Date: 2026-12-26
Jobs: 1227h-compile-update, 1227i-compile-vs-fp32, 1227k-compile-vs-fp32

## Setup
torch.compile fused the small operations of the network passes in the update (branch speed/compile-update, off by default). A check compared eager and compiled passes on one batch of random rows with U r27, its adapters given random weights. Then the same league stage ran 30 iterations each: eager, compiled, compiled, eager.

## Result
The check failed: the logits differed by up to 1.78 (limit 0.05), the last hidden layer by 2.08, the worst gradient by 14 % (limit 2 %). The compiled code repeated itself exactly.

| run | iteration (s) | play | update | wait | kl in iteration 1 |
|---|---|---|---|---|---|
| eager 1 | 2.905 | 2.770 | 2.906 | 0.000 | 0.00467 |
| compiled 1 | 2.634 | 2.635 | 2.599 | 0.005 | 0.00448 |
| compiled 2 | 2.793 | 2.790 | 2.704 | 0.090 | 0.00530 |
| eager 2 | 2.905 | 2.728 | 2.906 | 0.000 | 0.00405 |

## Read
The hypothesis is refuted: the update got 7 to 11 % faster, but it is not equal up to the rounding that was allowed. The change is not merged. The check does not say which version is closer to the exact result, since bf16 rounds in both.

The follow-up 1227i measured each against fp32. On random rows compiled was 2 to 4 times further off than eager on every measure but the median gradient (1.5 times). The run on real rows stopped with an error, so its prediction is not tested; the change stays out.

1227k repeated it on 4,096 real rows. Distance from fp32, eager against compiled: mean KL 0.0015 and 0.0094, value 0.040 and 0.216, last hidden layer 0.041 and 0.092, worst gradient 0.097 and 0.246. Compiled is 2 to 6 times further off on most measures, and emulated precision casts changed nothing. Where the difference comes from is not known. Dropped: 7 to 11 % of the update's time is not worth a less exact update.
