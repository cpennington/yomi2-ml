# Switching the compact rules engine on and off works inside a trainer

Date: 2026-12-29
Jobs: 1231t-engine-rehearsal

## Setup

A copy of U round 62's main stage, 60 iterations, compact engine on (hub 52561a3, rules engine 99cbd2c), one game in 20 played again by the old engine instead of one in 200, and the file that switches the engine off made after iteration 30.

## Result

The log shows the engine on, 2,854 games played again without a difference (6 left out), then off by the file. GPU batches went from 635 in the 31st play call to 4,271 in the 32nd, so it took effect within an iteration or two of the file. The run went on to iteration 60 on the worker processes without an error. The first call after the switch took 4.94 s, the second 3.52 s.

| play calls | mean play, s |
|---|---|
| 1 to 8, on | 2.26 |
| 9 to 20, on | 2.06 |
| 21 to 31, on | 1.55 |
| 33 to 60, off | 2.25 |

## Read

The switch and the check work. The speed part of the rule is not met over the whole of the run with the engine on: calls 9 to 31 took 1.82 s, 19 % less than after it was off, not 25 %. Calls 21 to 31 alone were 31 % shorter. In 1231r, without the check, the same stretches took 1.45 to 1.49 s (calls 9 to 20) and 1.33 s (21 to 31), so checking one game in 20 costs time, most of it early. In the loops it is one in 200; what that costs was not measured here, so the first live round has to show it.
