# Full fine-tuned copies of D per character, and per matchup
Date: 2026-12-19
Jobs: 0353-0358

## Setup
Whole-net fine-tuning of D's main (not just adapters), one copy per character (Gwen, Bigby, Rook; jobs 0353 to 0355) and one per matchup with the opponent character forced as well (Gwen vs Rook, Bigby vs Gwen, Rook vs Gwen; jobs 0356 to 0358; `scripts/spec_d_full.sh`). Scored like the adapters: versus Hard AI over 8,192 games (+-0.006), head to head against D, and over all characters. Matchup ladders used D's latest round at that time (r40 to r42), so rows are not strictly comparable across matchups.

## Result
Own character, versus Hard AI:

| Character | D | Copy | Copy vs D head to head | All characters, D then copy |
|---|---|---|---|---|
| Gwen | 0.663 | 0.695 | 54.1% | 0.760, 0.729 |
| Bigby | 0.768 | 0.797 | 53.5% | 0.764, 0.751 |
| Rook | 0.816 | 0.840 | 51.4% | 0.769, 0.744 |

Matchup copies, versus Hard AI in the matchup:

| Matchup | D | Copy | Copy vs D head to head | All characters, D then copy |
|---|---|---|---|---|
| Gwen vs Rook | 0.469 | 0.470 | 53.2% | 0.760, 0.775 |
| Bigby vs Gwen | 0.837 | 0.875 | 54.7% | 0.757, 0.672 |
| Rook vs Gwen | 0.877 | 0.913 | 51.4% | 0.757, 0.684 |

## Read
A full copy gains 3 to 4 points over Hard AI in its own setting, about the same as the adapter of the same scope (see 2026-12-18-adapters-on-frozen-d.md), and pays for it elsewhere: 1 to 3 points over all characters for the character copies, 8 to 9 points for two of the three matchup copies. Adapters cost about 1 to 1.5 points, so they are the better form of the same gain. Gwen vs Rook gains nothing against Hard AI (0.469 to 0.470) though the copy beats D head to head (53.2%), so that matchup may be limited by something other than fit. The odd all-characters row for that copy (0.775 against D's 0.760) is unexplained.
