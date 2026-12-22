# Character technique audit, first character: Setsuki's draw-4 trigger

Date: 2026-12-22
Jobs: none (CPU analysis of the games job 0007-ledger recorded)

## Setup
Rules-review idea 4. Speed of the Fox: at the start of either player's turn Setsuki draws 4 if she holds 4 or fewer cards. `python/technique_audit.py` reads each turn start from the change in deck and hand between two turns, over E round 25's 12,000 games against Hard and 12,000 against D round 43 (1,072 with E on Setsuki, 1,118 with its opponent on her). The reading agrees with the rule (4 or fewer cards if and only if she drew) at 99.5% of the starts or more. The opponents are read only at the starts of E's turns, so compare them with E's "the other turn" row.

## Result
| Setsuki played by | against | drew 4, start of her own turn | drew 4, start of the other turn |
|---|---|---|---|
| E r25 | Hard | 24% | 22% |
| E r25 | D r43 | 19 to 20% | 17 to 19% |
| Hard | E r25 | not read | 19% |
| D r43 | E r25 | not read | 22 to 23% |

Near misses: E starts a turn with exactly 5 cards 12 to 19% of the time, about as often as with exactly 4 (9 to 13%); there is no pile-up at 4. In 22 to 34% of the 5-card starts E had a choice between cards in a combo that turn, in 4 to 8% it passed up a power-up, in 1 to 2% the ability. E almost never stops a combo early with 5 or more cards in hand while a card can be played (1% or less).

Win rate at the start, above what life, the opponent's hand and meter predict: 4 cards -0.005 (se 0.017), 5 cards -0.011 (0.018), 6 cards -0.002 (0.017), 3 cards +0.037 (0.021), 2 cards +0.035 (0.024).

## Read
The nets fire the trigger about as often as Hard or a little more often. They do not visibly steer to 4 cards: a net that aimed for it would hold 4 much more often than 5. But the data show no cost for missing it: starts with 4 cards, which draw 4, win no more than starts with 5, though this compares different situations and its error (about 0.025 on the difference) would hide an effect of a few points. An upper bound on what is left: 5-card starts with a combo choice are about 4% of her turn starts, under half a chance per Setsuki game. That does not justify branching runs or an extra input for Setsuki alone; the combo planner (idea 3) prices the same choice if its leaf counts the coming draw. The other characters' triggers (Jaina, Grave, DeGrey, Midori) are not audited yet.
