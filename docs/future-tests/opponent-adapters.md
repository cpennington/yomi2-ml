# Opponent-keyed adapters

**Question.** Playing well often depends more on who is across the table than on who I am. Do adapters keyed by the
opponent's character (and no other key) let the net hold opponent-specific knowledge, such as how to play against a
character whose moves it handles badly?

**Design.** Frozen-base arm as in scripts/spec_frozen.sh, but train only the opponent-character slots (adapter keys
"opp"; the slot layout in python/char_adapter.py is my character, opponent's character, my gem, opponent's gem). Force
the opponent character instead of mine (needs a YOMI_FORCE_OPP_CHAR next to YOMI_FORCE_CHAR in src/Yomi.Headless/Program.cs).
Same budget, seed and measurement as the specialist tests.

**Cost.** A small change to the engine and trainer, then about 1.5 hours an arm. Test on the three characters used so far
(as opponent: Gwen, Bigby, Rook).

**A yes looks like.** The patch gains vs Hard AI when the opponent is that character, with no loss against the others.

**Depends on.** The frozen-base specialist results; if frozen my-character patches don't gain, this probably won't either.
