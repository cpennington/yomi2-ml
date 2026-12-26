# Does U learn in its adapters or in the shared net?
Date: 2026-12-26
Jobs: 1227f-adapter-swap

## Setup
The character and gem adapters and the shared net train together. Four six-gem nets: U r26, T r8 (U's start), and two mixed ones, each with the shared net of one and the adapters of the other. All pairs, 8,192 games each (standard error 0.0055), two nets of other families (E r25, R r16), and Hard AI (4,096 games).

## Result

| net | against T r8 | against U r26 | against E r25 | against R r16 | against Hard AI |
|---|---|---|---|---|---|
| T r8 | | 0.361 | 0.629 | 0.601 | 0.837 |
| new shared net, old adapters | 0.578 | 0.431 | 0.645 | 0.599 | 0.849 |
| old shared net, new adapters | 0.559 | 0.421 | 0.628 | 0.613 | 0.841 |
| U r26 | 0.639 | | 0.641 | 0.605 | 0.854 |

The two mixed nets against each other: 0.500.

## Read
The prediction held: both mixed nets land between T r8 and U r26, 0.019 apart against T r8 (allowed: 0.02). So the gain sits about equally in the shared net and in the adapters, as the movement of the odds does (research log, same date). The shares nearly add up (0.078 and 0.059 against 0.139 for both), so the parts are not strongly tuned to each other.

U r26 beats T r8 clearly (0.639), but against the two other families it gained little over T r8: +0.012 on E r25 and +0.004 on R r16. Against the older sealed nets of other families it did gain: U r27 is 0.04 to 0.06 above T r8 on E r14, F r18, H r8, J r20 and K r21, and level on R r5.

Limits: this says where the gain sits, not that adapters are needed for it. A net without adapters might put the same gain in its shared part. That takes two nets trained alike, with and without.
