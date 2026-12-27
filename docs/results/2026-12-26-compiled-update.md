# torch.compile makes the update faster but not the same

Date: 2026-12-26
Jobs: 1227h-compile-update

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
The hypothesis is refuted: the update got 7 to 11 % faster, but it is not equal up to the rounding that was allowed. The change is not merged. The check does not say which version is closer to the exact result, since bf16 rounds in both; 1227i-compile-vs-fp32 measures each against fp32 on real rows.
