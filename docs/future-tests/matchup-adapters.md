# Matchup adapters

**Question.** The current adapters add one correction for my character and one for the opponent's, so a matchup's
correction is their sum. Some matchups are special beyond that sum (A counters B). Does a dedicated correction for each
(my character, opponent character) pair do better?

**Design.** A third adapter family keyed by the pair: 22 x 22 = 484 slots at a small rank (2 to 4), so about as large as
the rest of the adapters together. The one-hot for the pair is the product of the my-character and opponent-character
one-hots, so the encoder or the adapter mask needs a product key (python/char_adapter.py mask(), and the hub's ad_mask
kernel in src/Yomi.Headless/Gpu.cs). Test as a frozen-base patch for one matchup at a time (force both characters), then
for the full pair table.

**Cost.** A kernel change in the hub plus parity checks (python/nets_check.py), then a few arms. Training data per pair is
thin (about 4 games per pair per 2,048-game iteration), so forced-matchup training is the only way to feed it.

**A yes looks like.** A forced-matchup patch beats both separate patches (my-character and opponent-character) in that matchup.

**Depends on.** opponent-adapters.
