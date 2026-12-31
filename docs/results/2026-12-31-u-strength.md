# U's lower sealed score is a real but small loss against nets it does not train on

Date: 2026-12-31
Jobs: 1301a-u-strength

## Setup
U r74 to r80 (early) and r82 to r88 (late), seven mains each, on fresh seeds: 4,096 games a pair, 8,192 against the Hard AI. Opponents: twelve nets that were never in U's pool, the eight sealed nets, four old U nets, the Hard AI, and every early round against every late one (about 200,000 games). Standard errors are over the rounds; neighbouring rounds share weights, so the true errors are larger.

## Result
| Against | early | late | change | se |
|---|---|---|---|---|
| twelve outside nets | 0.6608 | 0.6546 | -0.0062 | 0.0012 |
| the same, no River or Midori | 0.6618 | 0.6566 | -0.0052 | 0.0013 |
| eight sealed nets, plain mean | 0.6726 | 0.6649 | -0.0077 | 0.0018 |
| U r20, r35, r50, r65 | 0.5850 | 0.5840 | -0.0010 | 0.0022 |
| Hard AI | 0.8726 | 0.8754 | +0.0028 | 0.0014 |

- All twelve outside nets do better against the late rounds, by 0.001 to 0.011.
- Head to head the late rounds win 0.530 (se 0.003); every one of the 49 pairs goes their way.
- Against U's own past the change runs from -0.0115 (r20) over -0.004 (r35) and +0.002 (r50) to +0.0095 (r65).
- Outside mean by round, r82 to r88: 0.659, 0.655, 0.655, 0.654, 0.652, 0.653, 0.654. No further fall since r86.
- By character: Gwen -0.029, Persephone -0.016, Setsuki -0.015, Vendetta -0.013 (se 0.004); 18 of 22 down.
- Exploitability over the same stretch: 0.532 at r78, 0.528 at r86.

## Read
By the rule set beforehand the loss against outside nets is real, and it is about half of what the corrected sealed score shows (-0.013). The hidden-card fix for River and Midori explains little of it.
The head-to-head part of the hypothesis was wrong: the late rounds beat the early ones. That is no proof that they are stronger, because U's pool holds its own earlier rounds, so the late nets trained against the early ones. Together with the past nets this looks like a shift towards the opponents U meets now (its recent self and the exploiters) and away from the wider field.
Not shown: the cause. U's fixed 30 % exploiter share began at r79, which fits the timing, but nothing here separates it from other changes. Job 1297a (held) compares the shares and the number of games.
