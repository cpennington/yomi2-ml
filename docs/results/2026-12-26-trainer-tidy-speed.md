# The rearranged trainer is as fast as the old one

Date: 2026-12-26
Jobs: 1227g-trainer-tidy-speed

## Setup
full_stream.py was split into modules (match_plan.py, game_pause.py, plasticity.py, aux_losses.py) with no change in what it does. The same league stage, 40 iterations of 2,048 games, ran four times alone on the GPU: old code, new, new, old. All four used the same engine (deca390) and seed.

## Result
Medians after warm-up, in seconds:

| run | iteration | play | update | wait | decisions in iteration 1 | kl in iteration 1 |
|---|---|---|---|---|---|---|
| old 1 | 2.894 | 2.740 | 2.580 | 0.168 | 214,778 | 0.001227 |
| new 1 | 2.448 | 2.393 | 2.371 | 0.043 | 212,623 | 0.001254 |
| new 2 | 2.320 | 2.258 | 2.298 | 0.000 | 211,377 | 0.001262 |
| old 2 | 2.506 | 2.469 | 2.341 | 0.071 | 212,752 | 0.001196 |

## Read
The hypothesis held: the new code is not slower. It looks about 0.3 s faster on average, but the two old runs differ by 0.39 s, so that is no evidence of a gain. The same seed does not repeat bit for bit on the hub, because the order of rows in a batch varies with timing.
