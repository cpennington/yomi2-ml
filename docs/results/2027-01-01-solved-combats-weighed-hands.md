# Solved combats with weighed hands: 31 a minute, and the hands are a fifth closer to the real ones

Date: 2027-01-01
Jobs: 1304a-weighed-combats

## Setup
U r93's own games; U r93 and W r58 price the end states; 6 hands a side; hidden hands dealt by how their owner has played, from 300 or 1,000 shuffles. Five minutes each on 14 threads, same seed. Then 50 steps of opener_train.py on 48 positions, only to see that it runs.

## Result
| Shuffles | Positions | A minute | Error when counting cards | Error when weighed | Better by |
|---|---|---|---|---|---|
| 300 | 154 | 30.8 | 0.130 | 0.105 | 0.026 (se 0.003) |
| 1,000 | 69 | 13.8 | 0.126 | 0.100 | 0.026 (se 0.005) |

(Error: squared error of the guessed chance that the opponent holds a card.)
- On the same 69 positions 1,000 shuffles are better by 0.0034 (se 0.0017, 1.97 standard errors).
- Combats passed over because a known card is in the hand or on top of the deck: 17 of 172 with 300 shuffles.
- The trial of the training ran through. Its numbers (48 positions, 64 games) say nothing about its use.

## Read
The prediction held: 20 to 40 a minute, and weighing beats counting by far more than two standard errors with both. By the rule 300 shuffles are used: 1,000 are just short of two standard errors better and take more than twice as long.
Cost of the large run: 4,000 positions 2.2 h, 400 unseen ones for checking 0.2 h, training and its test games about 0.6 h (as 1227b): about 3 h on GamingRig with training paused. Then one exploitability measurement of the best copy on the Mac, about 4.6 h, only if the copy is not weaker than U r93.
