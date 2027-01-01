# A character attacked again is a new hole, and closing the first one opened it

Date: 2027-01-01
Jobs: 1302a-forget

## Setup
15 characters were attacked twice by the same loop (U 5, W 4, X 6). Both exploiters of each character play the loop's mains from before the first attack to now, 2,048 games a pair (se 0.011). The main always plays that character. 24 characters attacked once are measured the same way. Seats are shared equally, eight gems.

## Result
Win rate of each exploiter against the main of that moment, mean of 15 characters:

| Exploiter | Before the 1st attack | After it | Before the 2nd attack | After it | Now |
|---|---|---|---|---|---|
| First | 0.766 | 0.431 | 0.339 | 0.420 | 0.374 |
| Second | 0.510 | 0.665 | 0.759 | 0.421 | 0.395 |

- The main against itself with the same character loses 0.47 to 0.49 on average throughout, so the character's own strength does not explain the changes.
- First exploiter before the second attack: below 0.5 for 15 of 15; more than 0.03 above its value after the first attack for 1 of 15.
- Second exploiter over the rounds of the first attack (7 rounds on average): +0.155 (se 0.024), up for 15 of 15. In the 32 rounds after that: +0.094 (se 0.022), up for 13 of 15.
- First exploiter over the second attack: +0.081 (se 0.013), up for 15 of 15, still below half on average.
- By loop, the second exploiter's jump over the first attack: U 0.06, W 0.22, X 0.19. The first exploiter's rebound over the second attack: U 0.02, W 0.14, X 0.09.
- Attacked once (24): 0.435 after the attack, 0.395 now.

## Read
No forgetting: that half of the hypothesis held. The other half did not. The second hole was mostly not there before the first attack (0.51, near even). It appeared while the first was being closed, and grew afterwards. Closing the second gives back a part of the first.
So the main answers an exploiter by moving too far: it beats that exploiter well (0.34 against about 0.49 for itself) and becomes weak against the opposite play. That is a cycle with shrinking swings at best, not yet a mix that holds against both. U, the oldest loop, swings least.
Limits: an exploiter is at its best against the net it was trained on and loses some of it against any other. But the main of before the first attack is only about 7 rounds from the one after it, and the one after it is 32 rounds from the exploiter's own target, so distance alone would give the opposite pattern. Only characters that were picked twice are in this, and they were mostly picked for being weak again.
