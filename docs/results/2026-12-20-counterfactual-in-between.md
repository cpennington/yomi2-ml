# Do in-between choices change the next combat? Counterfactual rollouts
Date: 2026-12-20
Jobs: none (run by hand: `Yomi.Headless counterfactual`, python/cf_analyse.py)

## Setup
1,500 Hard-vs-Hard games. At a random 6% of seat 0's decisions outside the combat openers (up to 4 per game), the real game state (hidden hands included) is copied once per legal option and played forward to the end of the next combat, 8 repeats per option, both seats on the builtin AI with 10% random moves (the builtin AI is deterministic, so without them the repeats are identical). The repeats share random streams across options. Measure: damage dealt minus damage taken over that combat (life points; life is about 55 to 70). 3,348 decisions with 2 or more options. This measures what the choices do under Hard-style continuation, not under a trained net, and only to the end of the next combat.

## Result
| Phase | Decisions | Options | Best minus worst (life) | Between-option variance | Noise variance |
|---|---|---|---|---|---|
| 12 main phase (done, exchange, power-up, gem storm, ability) | 1,236 | 3.3 | 5.4 | 15.8 | 2.1 |
| 31 card play after a combat result | 342 | 4.0 | 13.2 | 59.2 | 2.9 |
| 21 / 27 card selections | 596 | 6 to 7 | 5.2 | 8 to 10 | 2.0 |
| all phases | 3,348 | | 5.7 | 17.1 | 2.1 |

The spread between options is clearly above noise in 53% of decisions (55% in the main phase). Mean advantage over the decision's average option, main phase: ability +0.7, gem storm +0.3, power-up +0.2, exchange -0.2, end phase -0.4 (spread of single decisions 3 to 3.5). Phase 31: stopping (c_done) costs 6.6 life against playing a card.

## Read
In-between choices move the next combat by several life points in most positions (about 10% of a life bar), far above the rollout noise, so there is signal to learn from. No option type is better on average (all within half a point), so which exchange or power-up helps depends on the position, which is what a value or search signal would have to see. The big average gap in phase 31 is combo damage taken now, which is exactly the tradeoff of damage now against options later: a next-combat damage measure rewards it fully and cannot see what it costs afterwards. Not measured: the options a choice leaves open (blocks and dodges in hand, for instance) and play by a trained net instead of Hard.
