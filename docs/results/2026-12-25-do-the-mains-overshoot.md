# Do the mains overshoot when they answer an exploiter?
Date: 2026-12-25
Jobs: 0418qk-overshoot

## Setup
Ten mains of T (rounds 2 to 14) and six of U (rounds 2 to 7) against thirteen exploiters of T and two of U, 2,048 games a pair (standard error 0.011), `python/overshoot.py`, blob `overshoot-tu`. A main of round r has trained against the exploiters of the rounds before r.

## Result
Mean change of a T main since the main before it:

| exploiters | change |
|---|---|
| just met (since the last main) | +0.009 |
| met earlier | +0.019 |
| not met yet | +0.002 |

No round lost more than 0.013 on average against the exploiters it had not met.

Win rate of the newest mains:

| against | T r8 | T r14 | U r7 |
|---|---|---|---|
| T r8's exploiter | 0.360 | 0.451 | 0.578 |
| T r10's exploiter | 0.281 | 0.379 | 0.513 |
| T r14's exploiter | 0.364 | 0.371 | 0.465 |
| U r7's exploiter | 0.325 | 0.362 | 0.477 |

The worst exploiter leaves U r7 0.465, the best mixture of all sixteen mains 0.465 (0.94 of it U r7), an even mixture 0.367 and T r14 0.362.

By the main's character: correlation of the change against exploiters just met with that against those not met -0.09 (198 changes, standard error 0.07). This part cannot tell: the spread of both changes is no larger than the games' noise.

## Read
Overshooting is not supported. Its second prediction failed: a mixture gains nothing over the newest U main (the bar was 0.03). Its first was below what this test can see for a single character; on average nothing is lost against exploiters not met yet. If anything T's mains move too little: +0.009 against the exploiter they just met.
U r7 is ahead of T r14 against all fifteen exploiters, those of T's rounds 9 to 14 included, which U never met. Those were trained against T's mains, which helps U; but U r7's own exploiter, trained against U, also does better against T r14 (0.638) than against U r7 (0.523).

Limits: exploiters of one line descend from each other; none was trained against a mixture; whether a new exploiter finds less against U r7 is measured by the Mac's runs.

## The net's weakness or the character's?
Cale's question, answered from the same games and the mains' self-play rows (`stage_matchups`, "net vs net", mirror matches left out). A character's win rate when one net plays both sides is mostly the character; what it loses beyond that against exploiters is the net. Mean of T r12 to r14 against T r9, r10, r13, r14 and U r7's exploiters, about 1,400 games a character (standard error 0.013).

| character | net against itself | against the exploiters | drop |
|---|---|---|---|
| BalBasBeta | 0.546 | 0.359 | 0.187 |
| River | 0.458 | 0.271 | 0.187 |
| Gloria | 0.419 | 0.283 | 0.137 |
| Troq | 0.602 | 0.476 | 0.127 |
| Argagarg | 0.585 | 0.458 | 0.126 |
| Onimaru | 0.534 | 0.425 | 0.109 |
| mean of 22 | 0.50 | 0.38 | 0.122 |

The self-play order is nearly the same in D, E and F, three separate starts (correlations 0.89 to 0.97), and has nothing to do with the drop (correlation 0.03). So BalBasBeta is a good character that the net plays badly against an exploiter, and Gloria is a weak one. A mistake that all our nets share would still count as the character's.
