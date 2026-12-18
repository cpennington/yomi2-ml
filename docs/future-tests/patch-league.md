# Patch league: generalist alternating with per-character patches

**Question.** If a frozen-base patch for one character gains as much as a full fine-tune with no cost elsewhere, can a
league train a generalist net on ordinary self-play and keep one patch per character on top, alternating the two?

**Design.**
1. Generalist: ordinary league rounds (current A, B or C), with the patch slots zeroed or off.
2. Patches: for each of the 22 characters, train the my-character slots on games where the net plays that character,
   against the league, with the base frozen (scripts/spec_frozen.sh as a template; --adapters-only --adapter-keys mine).
3. Retrain the generalist with the patches in place (patches fixed), so the generalist stops trying to learn what the patches carry.
4. Repeat. Gems and opponent slots join later (see opponent-adapters, gem-adapters).

**Cost.** 22 patches at about 1.5 hours each is a day and a half of one GPU. Cheaper first version: a patch only for the
5 or 6 weakest characters (Gwen, Persephone, Menelker, Gloria, Geiger, DeGrey by the character table).

**A yes looks like.** The assembled net (generalist plus all patches) beats the generalist alone on the panel and head to head
by more than the noise (about 0.01), and loses to no character's separate fine-tune.

**Depends on.** The frozen-base specialist results.
