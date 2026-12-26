# Are island D's thinned nets really duplicates?
Date: 2026-12-25
Jobs: 1223-thin-confirm-d

## Setup
Nets whose panel row is close to a newer net's are left out of the pool as near-duplicates. This is the cross-play check for island D: eight thinned mains (rounds 34 to 41) against the kept one (round 42), 256 games a seat head to head, and both against eight older reference nets. A pair is a duplicate if the rows differ by under 0.03 and the older net wins at least about 0.43 of the games between them.

## Result
| round | row difference | wins against r42 | verdict |
|---|---|---|---|
| 34 | 0.031 | 0.348 | different |
| 35 | 0.022 | 0.389 | different |
| 36 | 0.015 | 0.404 | different |
| 37 | 0.007 | 0.387 | different |
| 38 | 0.016 | 0.420 | different |
| 39 | 0.028 | 0.453 | duplicate |
| 40 | 0.020 | 0.434 | duplicate |
| 41 | 0.023 | 0.492 | duplicate |

## Read
Five of eight are not duplicates and stay in the pool. Results against older nets do not show it: r37 has nearly the same row as r42 and still loses 61% of the games to it. Only the last three rounds before the kept net are near-copies. A closeness of rows is a reason to check a pair, not to drop it. Island D is paused, so no running training changes.
