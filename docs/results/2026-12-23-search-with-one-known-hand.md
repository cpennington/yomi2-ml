# Can search at the table make a net harder to exploit?
Date: 2026-12-23
Jobs: none (mini-game, CPU only: `Yomi.Mini handsearch`)

## Setup
The mini-game has an exact answer, so the exploitability of a net with search on top can be computed (0 is optimal, uniform random play 0.22 at hand 3 and 0.32 at hand 4). Earlier tests (docs/mini-game.md, stage 5) solved a turn for all hands of both players at once. In the real game a player knows its own hand and can only sample the rest, so here every hand of the searching player is solved on its own.

- Known hand: only my real hand is in the solve. This is what the full game's opener search does.
- Range: my other possible hands are in it too, so the opponent's reply cannot depend on the hand I hold. With the gadget (an opponent hand may take the net's value instead of entering), several continuations for the opponent at the horizon, and a pull towards the net's own mix.

## Result
Exploitability after search (hand 3 supervised net, 100 to 200 iterations):

| search | exploitability |
|---|---|
| none | 0.058 |
| known hand, every opponent hand | 0.139 |
| range, every hand | 0.069 |
| range, gadget, continuations | 0.036 |
| the same with pull 0.05 | 0.028 |
| pull 0.1, 8 hands sampled a side | 0.040 |
| pull 0.1, 4 hands sampled | 0.050 |

Hand 4 (cards only, pull 0.1): the supervised net goes from 0.047 to 0.038 with every hand, and to 0.067 with 8 sampled hands (0.056 with pull 0.3). The self-play net goes from 0.102 to 0.097 with 8 sampled hands.

Sampled runs average 8 searches with their own samples, as an opponent would meet them. My real hand enters at its own probability: as one of the samples it drew the opponent's reply onto itself, which cost about 0.01 in three of four comparisons.

## Read
Search with only the known hand is harmful: the opponent in the solve answers as if it saw the hand. That is a likely reason why the full game's opener search never helped, besides its values.

With both ranges, the gadget, the continuations and the pull, search roughly halves the exploitability on the small game, and takes a fifth off on the larger one. That needs nearly every hand. With 8 sampled hands a good net gets worse on the larger game, and the real game has far more hands than either. So it is not worth building for the full game as it stands. It would first need a cheap way to cover the range, such as solving once for the public state and scoring many hands with one pass of the net.
