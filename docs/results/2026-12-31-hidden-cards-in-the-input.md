# Hidden cards in the nets' input: River in a stance, Dragon Midori

Date: 2026-12-31
Jobs: 1238c-river-leak

## Setup
In Finesse and Hyper Finesse the engine sets River's normal hand aside in the stance zone, and the encoder wrote that zone for the opponent. `leakcheck` deals everything a player cannot know again at every decision and wants the same input, for all 22 characters. 1238c: U r79 on both sides, River in seat 1, each character in turn in seat 0, 10,919 deals in three arms: seat 0 with its input as it was, with the mean over 16 redraws of the hidden hand, and with one redraw.

## Result
- Two leaks and no others: River in a stance (stance zone, unseen cards, card properties) and Dragon Midori's effect tags HH and HD (a hash of the whole hidden hand and deck, noise to a net).
- River is in a stance in 0.32 of seat 0's decisions. Without the real hand 0.024 of the odds move, and the first choice changes in 5,714 of 224,575.
- Seat 0 wins 0.5628 with the real hand, 0.5620 with the mean, 0.5609 with a wrong hand: real minus mean +0.0008 (se 0.0064), real minus wrong +0.0019 (se 0.0064).
- After the fix no input changes in 155,093 decisions and 55,245 other face-down openers; the compact engine's own test found the same two.

## Read
The hypothesis held: the look was worth less than 1 point, in fact nothing measurable. The numbers of U r79 against River stand. Other nets were not measured. The fix goes live for all loops at once, with a new hub and a new compact engine.
