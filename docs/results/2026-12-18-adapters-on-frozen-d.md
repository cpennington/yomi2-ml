# Per-character adapters on a frozen D (Gwen, Bigby, Rook)
Date: 2026-12-18
Jobs: 0350-0352

## Setup
D's round-39 main frozen, except the low-rank adapter slots keyed by the net's own character (`--char-adapters --adapter-rank 16,8 --adapter-keys mine`). One adapter per character, trained with that character forced for the net, against the pool. Measured against D with the character forced, versus Hard AI (8,192 games per net, noise about +-0.006) and head to head, and over all characters (`scripts/spec_d.sh`, ladders `data/full/exp/ladder-specd-<char>[-all].log`).

## Result
| Character | D vs Hard AI | Adapter vs Hard AI | Gain | Adapter vs D head to head | All characters, D then adapter |
|---|---|---|---|---|---|
| Gwen | 0.662 | 0.703 | +4.1 | 53.0% | 0.766, 0.754 |
| Bigby | 0.761 | 0.803 | +4.2 | 50.2% | 0.763, 0.755 |
| Rook | 0.812 | 0.846 | +3.4 | 50.9% | 0.768, 0.755 |

## Read
The correction picks up about 4 points over Hard AI in its own character and costs 1 to 1.5 points over all characters. Head to head against D the gain is real for Gwen (53%) and within the noise for Bigby and Rook, so part of the gain is a better fit to Hard AI's play, not a stronger player. Follow-ups: matchup adapters and stacked adapters (jobs 0370 to 0374), longer runs for Bigby and Rook (0395, 0396).
