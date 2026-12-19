# Gem adapters

**Question.** Gems (6 kinds, each player picks one) change how a character plays. Do gem-keyed adapters carry knowledge,
or is each gem's play too sparse to learn from?

**Design.** Frozen-base arm training only the "my gem" slots (and, separately, "opponent's gem"), with the gem forced
(a YOMI_FORCE_GEM next to YOMI_FORCE_CHAR). Measure vs Hard AI with that gem forced and over all gems. Also try a
character-by-gem key if my-gem alone gains little.

**Cost.** A small engine and trainer change, then about 1.5 hours an arm for each gem tested (try the three most played).

**A yes looks like.** A gem patch gains vs Hard AI when that gem is used, with no loss under the others.

**Depends on.** The frozen-base specialist results.
