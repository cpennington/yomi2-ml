# The game hub inside the trainer's process
Date: 2026-12-26
Jobs: 1227l-gpu-priority, 1227n-inproc-hub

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

Limits: 15 iterations an arm, one net, opponents of one family. Real stages on the two processes have taken 2.6 to 3.0 s, so the gain there may be smaller than 25 %. Not tested: a whole stage, memory over hours, and a crash of the hub, which would now end the trainer too. It is off by default and not merged. The branch is built on the split hub (tidy/hub), which measured 2.3 % slower and is not merged; all arms here used it.
