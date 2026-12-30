# Where an iteration goes, and the resource ledger's share

Date: 2026-12-30

Job 1234a-loop-parts: copies of U round 80's fourth exploiter turn ("ex") and main, 60 iterations an arm, two arms each, read from iteration 8 on. Code bb2c712 (base) and 541dc56 (new, keep), hub 015bc35, rules engine 1d6bfe4.
"new": python/ledger_log.py draws its sample first and fetches only those rows and the ones before them. "keep": new, and the freed GPU memory is kept between updates.

| copy, arm | plain iteration, two arms | against base | ledger | KL, two arms | entropy, two arms |
|---|---|---|---|---|---|
| ex base | 1.521, 1.357 s | | 0.243 s | 0.0352, 0.0356 | 0.2523, 0.2555 |
| ex new | 1.288, 1.214 s | -13.1 % | 0.018 s | 0.0366, 0.0371 | 0.2565, 0.2523 |
| ex keep | 1.360, 1.196 s | -11.2 % | 0.018 s | 0.0373, 0.0374 | 0.2586, 0.2500 |
| main base | 1.543, 1.423 s | | 0.265 s | 0.0162, 0.0163 | 0.1682, 0.1696 |
| main new | 1.293, 1.285 s | -13.1 % | 0.023 s | 0.0153, 0.0161 | 0.1644, 0.1694 |
| main keep | 1.291, 1.292 s | -12.9 % | 0.032 s | 0.0162, 0.0159 | 0.1696, 0.1650 |

The first arms ran beside tests of mine on the CPU, so the second arms are the better guide: 10.5 % (ex) and 9.7 % (main).

## Against the rule

Times: both arms of new are shorter than both base arms on both copies. keep is not 1 % below new, so it stays out.

KL and entropy: not met as written. The rule asked for values within the spread of the two base arms. The exploiter's KL is above it (new and keep together 0.0017 higher, standard error over iterations 0.0006, which leaves out the difference between runs), the main's KL and entropy each have one arm below it. Two arms were too few for such a spread, and I should have seen that when I wrote the rule.
So I checked whether the change can reach the training at all. After five calls of the old and the new record() on the same rows, the rows were unchanged and the random states of Python, numpy and torch were the same in both. record() returns nothing that the trainer uses. What differs is its duration, and with it the order in which games arrive, which differs between any two runs.

Decision: new goes to all loops, on that check and not on the KL comparison. KL of the first turns with it is to be looked at beside earlier turns.

## What is left of an iteration (new, seconds)

| part | ex | main |
|---|---|---|
| gradient steps | 0.990 | 1.082 |
| critic, magnet and guesser targets before the steps | 0.112 | 0.156 |
| decoding the rows | 0.059 | 0.064 |
| copying the net for the next games | 0.016 | 0.036 |
| ledger | 0.018 | 0.023 |
| the games, beside the update | 0.709 | 1.108 |
| an evaluation and the iteration after it, together, beyond two plain ones | 0.53 | 0.98 |

At one evaluation every 10 iterations that last line is 4 % (ex) and 8 % (main) of the time.
