# Stage 1: scripted bots and engine fuzzing

`src/Yomi.Headless/Scripted.cs` adds five hand-written styles, usable as `--agent0/--agent1` in `batch`:

| Style | Openers | Other card choices |
|---|---|---|
| `aggro` | highest-damage attack, else throw | highest damage |
| `block` | a random block or dodge | random |
| `throw` | a throw, else highest-damage attack | random |
| `greedy` | highest damage (ties: fastest) | highest damage |
| `speed` | fastest attack | highest damage |

Every non-card decision is uniform random over the legal moves, skipping `c_undo`/`c_cancel` when
anything else is legal. Summaries: `python python/attic/batch_summary.py data/<run> ...`.

## Results (2026-12-02, game version 3203, random matchups per seed, 16 processes)

Mirrors, 2,000 games each (seat 0 win share; draws are double KOs or time-outs on equal life):

| Style | P0 share | Draws | Avg turns | Games/s |
|---|---|---|---|---|
| aggro | 0.510 | 2 | 14.6 | 973 |
| block | 0.496 | 84 | 36.2 | 526 |
| throw | 0.505 | 2 | 14.4 | 1,098 |
| greedy | 0.501 | 1 | 13.2 | 1,121 |
| speed | 0.501 | 1 | 14.5 | 1,048 |

Against the built-in Hard AI, 1,000 games per seat (style's win share, as P0 / as P1):
aggro 0.179 / 0.191, block 0.074 / 0.090, throw 0.124 / 0.131, greedy 0.180 / 0.174,
speed 0.230 / 0.244, random 0.118 / 0.115.

- 0 engine exceptions in 24,000 games. All mirrors are within 1 point of 50% (2,000 games give
  about ±2.2 points at 95%).
- `block` mirrors time out (second deck reshuffle) far more often: nobody attacks.
- **Built-in AI bug found.** In `ContinueCombo` (phase 31) the Hard AI sometimes returns a card that is
  not legal (5 times in 10,000 games: 4 Menelker, 1 Gwen). The engine ignores the move, so the
  old runner looped until the 5,000-move cap. `batch` now checks every agent move against the legal
  set, substitutes `c_done` (else a random legal move), and records the original as `"illegal"` on
  that decision.
- Game end rules seen: KO, double KO (draw, winner 2), and time-out after a player's second deck
  reshuffle, decided by life (equal life is a draw).
