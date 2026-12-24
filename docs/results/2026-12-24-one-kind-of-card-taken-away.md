# Do our nets play the fast attacks and reversals too often? No

Date: 2026-12-24
Jobs: 0418p-thin-cards

## Setup
Five nets against themselves. In one seat one kind of combat card is taken out of the choices, and its odds go to the net's other moves in proportion. The other seat does not react. 16,384 games an arm on the same deals. The number is the change of that seat's win rate; standard error 0.005.

## Result
| Without | D r56 | E r25 | F r27 | J r46 | G r9 |
|---|---|---|---|---|---|
| attack of speed 0-3 | -0.005 | -0.014 | -0.012 | -0.018 | -0.006 |
| attack of speed 4-6 | -0.048 | -0.039 | -0.043 | -0.045 | -0.037 |
| attack of speed 7-10 | -0.076 | -0.083 | -0.067 | -0.083 | -0.074 |
| attack above speed 10 | -0.046 | -0.047 | -0.049 | -0.060 | -0.026 |
| all attacks from speed 7 | -0.105 | -0.115 | -0.099 | -0.124 | -0.122 |
| throw of speed 0-6 | -0.031 | -0.032 | -0.053 | -0.056 | -0.026 |
| throw from speed 7 | -0.028 | -0.022 | -0.023 | -0.022 | -0.019 |
| dodge | -0.053 | -0.027 | -0.055 | -0.072 | -0.075 |
| low block | -0.000 | -0.017 | -0.023 | -0.027 | -0.022 |
| high block | -0.003 | -0.020 | -0.013 | -0.024 | -0.019 |
| full block | -0.002 | -0.007 | -0.010 | -0.017 | -0.004 |

- No net gains from giving up any kind of card.
- By character (mean of the five nets, standard error 0.011, 22 characters and 11 arms): nothing gains clearly. Without attacks above speed 10, Vendetta is level (+0.004) and Troq loses 0.081.
- D r56 loses nothing without the low or the high block.

## Read
- The hypothesis did not hold. It asked for a gain of 0.01 without the attacks above speed 10 in three nets, and in the weaker G, J or F; all five lose 0.026 to 0.060. Its second half held: without attacks of speed 4 to 6, or dodges, every net loses more than 0.01.
- So the fast attacks (speed 7 to 10) and the reversals (above 10) are not overplayed on the whole. Exploiters and stronger nets play fewer of them, probably because of what the one opponent does.
- Limit: the test counts every choice, also those where the fast attack is plainly the best card and the rest is poor. Too many fast attacks in the close choices only could hide behind that. It would take a run that thins only the choices where the net itself is unsure.
- Slow attacks (below speed 7) earn their place too: without speed 4 to 6 every net loses 0.037 to 0.048.
- Corrected 2026-12-24 (Cale): this note first called the attacks above speed 10 slow. A higher speed is faster: below 7 slow, 7 to 10 fast, above 10 a reversal. The numbers were by speed and do not change.
- D r56 gives up either block for free against itself, though exploiters block more against it. One block can stand in for the other here; both were not taken away together.
