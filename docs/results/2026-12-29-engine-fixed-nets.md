# With fixed nets the compact rules engine plays like the old one

Date: 2026-12-29
Jobs: 1231s-engine-fixed-nets

## Setup

U r20, W r24 and X r23 with fixed weights and sampled moves, no training. 60 calls of 2,048 games an arm on the same deals: three of four games are U against the Hard AI, the others U against W, X and itself. Engine off against on (hub 63392b2, rules engine 99cbd2c), both arms side by side. The Hard AI's games are played by the old engine in both arms.

## Result

| U's wins against | games an arm | old | new | difference | z |
|---|---|---|---|---|---|
| Hard AI | 92,160 | 0.8451 | 0.8470 | +0.0020 ± 0.0015 | +1.28 |
| W | 15,360 | 0.5370 | 0.5384 | +0.0014 ± 0.0053 | +0.27 |
| X | 7,680 | 0.6034 | 0.6047 | +0.0013 ± 0.0075 | +0.17 |
| itself | 7,680 | 0.4980 | 0.5021 | +0.0040 ± 0.0076 | +0.53 |

Game length: z between -0.43 and +1.53. Decisions per game 66.975 and 67.024 (z +0.41), summed log-probability -12.264 and -12.266 (z -0.09). Over the 72 actions made at least 1,000 times the root mean square z is 0.67 and the largest 1.63.

## Read

Every part of the rule holds, so it passes. The Hard AI difference has the same sign as in 1231r but a third of its size, and lies within 2 standard errors of zero. A difference of up to about half a point is not excluded; it could not come from the new rules engine, which does not play those games. By the rule set beforehand 1231r's difference, and with it the one in KL, is taken as chance.

The z of the actions was worked out as if the arms were independent, though they share their deals, so values somewhat below 1 are expected. The times of this job (175 s and 238 s) say nothing about training: three of four games were against the Hard AI, 8 % in training.
