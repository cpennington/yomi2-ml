# Attacking the same character again at once: most of the shrinking was exploiters that were not done

Date: 2027-01-01
Jobs: 1303a-repeat-geiger, 1303b-repeat-valerie, 1307a-longer-exploiters

## Setup
Start W r63. Five exploiters in a row against one character, each from the same general exploiter (W r62), 800 iterations against the main of the moment; its win rate (16,384 games) is the size of the hole. After each of them the main trains 2 x 500 iterations. Two arms from the second hole on: "all", every exploiter of the character so far shares the 30 % of the games equally; "new", only the newest has the 30 %, the older ones are in the pool. One run per character.

## Result
Size of each hole, and the main against itself with the character at that moment:

| Character, arm | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Geiger all: hole | 0.746 | 0.626 | 0.635 | 0.635 | 0.625 |
| Geiger all: itself | 0.533 | 0.544 | 0.547 | 0.554 | 0.563 |
| Geiger new: hole | 0.740 | 0.647 | 0.603 | 0.595 | 0.583 |
| Geiger new: itself | 0.538 | 0.537 | 0.530 | 0.561 | 0.538 |
| Valerie all: hole | 0.725 | 0.616 | 0.601 | 0.582 | 0.590 |
| Valerie all: itself | 0.490 | 0.497 | 0.501 | 0.515 | 0.527 |
| Valerie new: hole | 0.730 | 0.610 | 0.565 | 0.545 | 0.525 |
| Valerie new: itself | 0.475 | 0.497 | 0.508 | 0.503 | 0.496 |

- Mean of the last two holes: Geiger all 0.630, new 0.589; Valerie all 0.586, new 0.535. Over both: 0.608 and 0.562.
- What the newest exploiter still wins after its closing (second, third, fourth): all 0.520, 0.517, 0.603 (Geiger) and 0.510, 0.482, 0.554 (Valerie); new 0.529, 0.469, 0.452 and 0.484, 0.477, 0.462.
- Older exploiters stay beaten in both arms. Largest comeback in "new": 0.046 (Geiger's third).
- W's 17 older exploiters win 0.399 to 0.404 in every arm, as at the start. Six strong nets W never met: 0.631 to 0.635 (start 0.630, se about 0.004).
- The late exploiters were not done. They start further behind (the general exploiter wins 0.64 to 0.67 against the start net, 0.20 to 0.34 against the later ones) and still climb at 800 iterations: Valerie new, the fifth, 0.50 around iteration 600 and about 0.54 over the last 100. The first ones are nearly flat after 400.

### The first and the fifth exploiters with 1,000 more iterations (1307a)
Same mains, 16,384 games a number:

| Exploiter | after 800 | after 1,800 | the main itself |
|---|---|---|---|
| Geiger first | 0.746 | 0.785 | 0.541 |
| Geiger all, fifth | 0.629 | 0.789 | 0.577 |
| Geiger new, fifth | 0.586 | 0.734 | 0.546 |
| Valerie first | 0.737 | 0.770 | 0.485 |
| Valerie all, fifth | 0.597 | 0.759 | 0.519 |
| Valerie new, fifth | 0.520 | 0.688 | 0.511 |

Over both characters: first 0.777, fifth of all 0.774, fifth of new 0.711. In training games the last 200 iterations added 0.01 or less to every one of the six. Read beyond the main itself: 0.264, 0.226 and 0.182.

## Read
With enough iterations the fifth hole of "new" is 0.066 below the first, and that of "all" is as big as the first. After 800 iterations the same differences were 0.19 and 0.13. So about two thirds of the shrinking in "new", and nearly all in "all", was exploiters that needed longer, not a main with smaller holes. What four closings bought is that an exploiter needs longer to find a hole, and with "new" a hole somewhat smaller.
"New" stays ahead of "all" by 0.063, with both characters, one run each.

## Read before 1307a (kept as written; its first sentence did not hold)
Every hole after the first is smaller, and nothing else got weaker. The biggest step is the first closing. Against the prediction "new" did better than "all", with both characters, by more than the 0.04 of the rule. A likely reason, not tested: equal shares spend games on exploiters that are long beaten (0.23), so the newest gets a fourth of the 30 % and its hole is hardly closed.
How much of the shrinking is real is open, because the fifth exploiters were still climbing. The comparison of the arms has the same flaw: the curves of "new" climb more at the end. Job 1307a lets the first and the fifth exploiters go on for 1,000 iterations. No proposal before that.
Limits: one run each, two characters, one start net.
