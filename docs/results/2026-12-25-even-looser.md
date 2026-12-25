# Over one turn, no pull at all is best

Date: 2026-12-25
Jobs: 0418qb3-even-looser

## Setup
Fourth step of the unstick test. From island U's round-1 main, 500 iterations at learning rate 3e-5: a second seed with a pull of 0.01, and one seed each with 0.003 and with no pull. All nets played 8,192 games against each of six exploiters, the same deals for every net (standard error 0.003 over the four, 0.004 over the two).

## Result
Win rate of the net against the exploiters, and the sealed score.

| Pull | seed | four it met | two it never met | sealed |
|---|---|---|---|---|
| 0.1 (the island's) | 1 | 0.430 | 0.519 | 0.653 |
| 0.1 (the island's) | 2 | 0.434 | 0.519 | 0.658 |
| 0.01 | 1 | 0.534 | 0.546 | 0.656 |
| 0.01 | 2 | 0.536 | 0.547 | 0.649 |
| 0.003 | 1 | 0.574 | 0.560 | 0.656 |
| none | 1 | 0.604 | 0.566 | 0.656 |

Without a pull the net wins 0.592 against the strongest exploiter of its pool, 0.386 with the island's settings. No move or turn caps in any arm.

## Read
The first part of the hypothesis held: the pull of 0.01 repeats, 0.10 more than the island's settings against the exploiters it met and 0.028 more against those it never met, with the sealed score 0.007 lower on average.

The second part failed. Below 0.01 there was still much to gain, and with no pull the sealed score did not fall. Less pull was better at every step.

One turn cannot show the danger the pull is there for, a net that runs in circles over a long time. 0418qd2 continues the no-pull and the 0.01 net for three more turns each. No pull has one seed so far.
