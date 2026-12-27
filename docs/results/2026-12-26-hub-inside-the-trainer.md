# The game hub inside the trainer's process
Date: 2026-12-26
Jobs: 1227l-gpu-priority, 1227n-inproc-hub, 1227o-inproc-stage

## Setup
Today the hub (which plays the games) and the trainer are two processes that share the GPU. Branch speed/inproc-hub (2c72b9a) can run the hub in the trainer's process, where its GPU work can be given priority over the update's. The real update beside the real hub's play, U r27 with 11 of its earlier mains, 15 iterations an arm, each arm twice, first in the order two processes, normal, top, then the same again. 1227l had tried the priority with a stand-in for the hub.

## Result

| arm | iteration (s) | play (s) | update (s) | GPU time a batch (ms) |
|---|---|---|---|---|
| two processes | 3.247, 2.967 | 3.245, 2.966 | 2.693, 2.620 | 1.67, 1.70 |
| one process, normal priority | 2.681, 2.667 | 2.680, 2.666 | 2.281, 2.232 | 1.31, 1.33 |
| one process, top priority | 2.327, 2.338 | 2.177, 2.122 | 2.314, 2.325 | 0.78, 0.76 |

The fixed test call gave the same 64 games with the same hash in all six runs. 1227l's stand-in showed no gain: 19.7 ms a batch with top priority, 18.9 ms with two processes.

## Read
The hypothesis held: the iteration is 25 % shorter (3.107 to 2.333 s), and the update gets shorter as well, not longer. The two runs of each one-process arm are within 0.5 %; the two-process arm varied by 9 %, but its better run is still 0.63 s slower than top priority. With top priority the update is the longer half, so a faster hub would add nothing more in this setup.

1227l disagrees, as the log allowed for: the stand-in was launched from Python and shared its lock with the update.

Limits: 15 iterations an arm, one net, opponents of one family. Real stages on the two processes have taken 2.6 to 3.0 s, so the gain there may be smaller than 25 %. Not tested: a whole stage, memory over hours, and a crash of the hub, which would now end the trainer too. It is off by default. The measured branch is built on the split hub (tidy/hub), which measured 2.3 % slower and is not merged; all arms here used it.

## In a copy of a real stage (1227o-inproc-stage)
The arguments of U round 33's main stage with its own opponents and evaluations, 80 iterations an arm, order two processes, inside, inside, two processes; inside with top priority, on current main without the split hub.

| arm | iteration (s) | play (s) | update (s) | kl | decisions an iteration | field mean at 20, 40, 60, 80 |
|---|---|---|---|---|---|---|
| two processes | 2.429, 2.372 | 2.380, 2.356 | 1.679, 1.657 | 0.0113, 0.0113 | 157,815, 156,957 | 0.921 0.894 0.868 0.924; 0.906 0.895 0.868 0.907 |
| inside | 2.142, 2.160 | 2.135, 2.160 | 1.977, 1.904 | 0.0112, 0.0115 | 157,693, 157,560 | 0.919 0.903 0.896 0.916; 0.918 0.904 0.877 0.918 |

The iteration is 10.4 % shorter, just past the 10 % asked for, and all four stages ended normally. kl and decisions lie within 5 % of the two-process arms, the field means within 0.03, GPU memory at about 5 GB in all. Here play is still the longer half, and the update gets longer by 0.27 s, unlike in the bench. The bench's 25 % overstated the gain. Why is not settled; the bench's update took longer (2.6 s against 1.7 s).

## In a real round (2026-12-27)
U round 39's main stage ran with the hub inside the trainer, rounds 35 to 38 with two processes (medians of the iterations from 10 on):

| round | iteration (s) | play (s) | update (s) | wait (s) | kl | decisions an iteration |
|---|---|---|---|---|---|---|
| 35 | 2.486 | 2.449 | 2.067 | 0.383 | 0.0142 | 154,500 |
| 36 | 2.531 | 2.490 | 2.076 | 0.410 | 0.0126 | 154,700 |
| 37 | 2.441 | 2.401 | 2.052 | 0.330 | 0.0125 | 155,000 |
| 38 | 2.483 | 2.447 | 2.084 | 0.355 | 0.0136 | 153,700 |
| 39, inside | 2.188 | 2.047 | 2.145 | 0.000 | 0.0133 | 154,200 |

12 % shorter than the mean of the four, with the same kl, decisions and field mean, no game at the move cap and no crash. Now on for all three loops (`data/full/INPROC` is `UWX`). Limits: one round.

Since then (to 16:45): two exploiter turns of W (1.572 and 1.437 s an iteration; the last three with two processes took 1.67 to 1.90) and seven more main turns of W, X and U, with no crash, no hub timeout and no game at the move cap. Later speed parts came on in the same hours, so these times are not the hub's alone.
