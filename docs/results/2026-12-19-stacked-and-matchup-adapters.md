# Stacked and matchup adapters on a frozen D
Date: 2026-12-19
Jobs: 0370-0374

## Setup
Written up on 2026-12-23 from the stored results.

Stacked is 0370, its control 0371, the matchups 0372 to 0374. All start from D's round-43 main, 600 iterations of 4,096 games, one seed, D's pool and 34% Hard AI (`scripts/spec_d.sh`).
- Stacked (0370): D frozen; every adapter slot (own character, own gem, opponent's character, opponent's gem) learns over all characters. Control (0371): the same recipe with the whole net learning.
- Matchup (0372 to 0374): D frozen; only the own-character and opponent-character slots learn, with both characters forced.

Each ladder: 8,192 games a net against Hard AI (standard error about 0.005) and 1,024 games a pair head to head (about 0.016). D is measured again in each ladder, so compare within a row.

## Result
Stacked and control:

| Net | Games | D vs Hard | Net vs Hard | Gain | Net vs D |
|---|---|---|---|---|---|
| Stacked | all characters | 0.752 | 0.772 | +0.020 | 0.507 |
| Whole net (control) | all characters | 0.761 | 0.779 | +0.018 | 0.495 |
| Stacked | own Gwen | 0.641 | 0.656 | +0.015 | 0.496 |
| Stacked | own Bigby | 0.758 | 0.762 | +0.004 | 0.484 |
| Stacked | own Rook | 0.795 | 0.813 | +0.018 | 0.510 |

Matchup adapters against Hard AI, beside the character's own adapter (0350 to 0352, trained on D round 39):

| Matchup | D | Matchup adapter | Character adapter | Matchup adapter vs D |
|---|---|---|---|---|
| Gwen vs Rook | 0.471 | 0.540 | 0.507 | 0.521 |
| Bigby vs Gwen | 0.838 | 0.880 | 0.865 | 0.533 |
| Rook vs Gwen | 0.878 | 0.917 | 0.912 | 0.537 |

The same matchup adapters outside their matchup:

| Adapter | Own character, any opponent: D, adapter | All characters: D, adapter |
|---|---|---|
| Gwen vs Rook | 0.644, 0.676 | 0.754, 0.761 |
| Bigby vs Gwen | 0.753, 0.775 | 0.757, 0.753 |
| Rook vs Gwen | 0.792, 0.826 | 0.760, 0.764 |

## Read
The log entry asked whether stacking gains more than plain extra training. It does not: +0.020 against the control's +0.018, and neither beats D head to head. The gain per character is also below what one dedicated adapter gave (+3.4 to +4.2 points in 0350 to 0352).

Matchup adapters gain 4 to 7 points against Hard in their matchup, 0.5 to 3.3 more than the character's own adapter, though that one started from an older D. They cost nothing measurable elsewhere (-0.4 to +0.7 points over all characters), unlike the full matchup copies, which lost 8 to 9. Head to head against D they win 52 to 54%: 1.3 to 2.3 standard errors each, all three in the same direction.

So the shared net gives up a little in single matchups that small add-ons can win back, but most of it shows against Hard AI rather than against D. With 484 ordered character pairs at about two hours each, one adapter per matchup is not practical. No follow-up planned.
