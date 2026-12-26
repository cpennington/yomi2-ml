# Do card attributes carry learning over to characters never trained on?
Date: 2026-12-26
Jobs: 1224-attr-transfer

## Setup
New nets copy T r14's odds from its own games (150 blocks of 2,048 games, two seeds). Three arms on the same number of rows: plain (scores card slots, as all our nets do) and attr (adds how well a card's kind, speed, damage, knockdown and so on fit what the net wants) never see a position with Grave, Setsuki, Rook or Valerie; all is the plain net with every character. KL is the distance to the teacher's odds, lower is closer.

## Result
| on the four held-out characters | plain | attr | all |
|---|---|---|---|
| KL, all choices | 1.049, 1.037 | 0.935, 0.924 | 0.112, 0.112 |
| KL, combat card | 1.274, 1.259 | 0.951, 0.949 | 0.254, 0.255 |
| same favorite combat card | 51%, 51% | 57%, 57% | 78%, 78% |
| wins against the teacher (se 0.006) | 0.317, 0.322 | 0.346, 0.350 | 0.472, 0.478 |
| wins against Hard AI (se 0.006) | 0.641, 0.636 | 0.704, 0.690 | 0.796, 0.788 |

On the trained characters plain and attr are the same distance from the teacher (0.106 and 0.107). Playing against a held-out character, attributes do not help (0.290 and 0.291).

## Read
In between, short of the hypothesis: 11% less KL where 15% was asked for, about an eighth of the gap to the all arm where a quarter was asked for, and +0.029 wins against the teacher in both seeds where +0.03 was. It is not refuted either: the gain is clear in both seeds, largest where expected (a quarter less KL on combat cards) and worth 6 points against Hard AI.
So a net does learn something general from attributes, but most of how to play a character has to be learned from that character. In the league all 22 characters are in training, and on trained characters the attributes add nothing to a copy. By the rule set beforehand that is too weak for an island.
Not shown: whether a net that learns from play, from a random start, gets there faster with them. They would matter most if new characters were added.
