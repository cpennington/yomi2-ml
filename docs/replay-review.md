# Replay review: what the net would have done, and why

`src/Yomi.ReplayReview` reads a recorded game and writes, for every choice of one player, the net's odds over the legal options and a score for the ones worth a look. CPU only; about 45 s a
game at 48 play-outs an option and three threads.

```
.venv\Scripts\python.exe python\export_netbot.py --ckpt data\full\exabT\r08-reader-main\best.pt --out data\netbot\T-r8 --features 2515 --env YOMI_SPEED_INPUTS=1 --opt no-backout=1 --opt turn-budget=50
dotnet build -c NetCheck -p:Optimize=true src\Yomi.ReplayReview
src\Yomi.ReplayReview\bin\NetCheck\net8.0\Yomi.ReplayReview.exe <file.replay> --net data\netbot\T-r8 --player <0|1|name> --out data\replays\reviews\<name>.json
```

The output is derived from the game and from somebody's match: it stays in `data/` (git-ignored), and in the replay site's `replay_reviews` table, where only the account it was made for can read it.

## How it works

- **The moves (Matcher.cs).** A replay holds the state after each step, not the moves. For each step a search over both players' legal moves, shortest first, looks for the sequence that gives the
  next state. The clocks and the order of the hand do not count. Where the client saved a state in the middle of a move, only what the players have is compared ("nearly").
  `--moves --diff` prints what is left.
- **The odds (Review.Look).** One forward pass on what the player could see. Moves that only back out are left out, as in play.
- **The scores (Review.One).** Each option the net gives at least 2%, and the one played, is played on in copies of the game through two combats with the net on both sides; the state after them is
  priced in life points (`StatePrices.Ledger`; a won or lost game is 100). The cards the player could not see are redrawn, the same way for every option. In a combat the opponent's card in a copy
  comes from the net's odds with the redrawn hand, never from the recorded game. A score is against the average of the net's own range.
- **Why.** In a combat the scores are also split by what the opponent turned out to play, with how often the net plays each kind in their place.
- **Yomi levels (Levels.cs).** A table scores each of the player's cards against each kind of answer (attack, reversal, throw, dodge, block), playing this combat out 32 times a cell. Level 0 is the
  best card with no read: against every kind the opponent may hold, weighted by how often a redrawn hand holds it. Level n is the best card against the other side's level n-1, up to 3. A card belongs
  to the level at which it does relatively best, if it gets at least halfway there from the average card to the best; otherwise it is a hedge. With other redraws the label of the card played came out
  the same in 26 of 29 combats (`--seed`). The table uses the player's real hand, which the opponent does not know.

## How to read it

- The net mixes. An option it gives 10% is part of its play, not a mistake. The site only marks options under 5%, and calls one costly only if it also scored more than 3 points worse, by more than
  two standard errors.
- Low odds alone say little: two of our strongest nets have the same favorite combat card only half the time, and a third of what one plays is under 5% for the other (2026-12-25).
- The scores assume that both sides go on like the net. They say nothing about a read on this opponent, and a net can be wrong: a trained exploiter still beats our best nets about half the time or more.
- Where the scores and the odds disagree (the net's favorite scores below another option by more than the error), trust neither much.
- The nets know six gems. With Orange or Diamond in the game the file says `unknownGem`.

## Requests from the site

The replay site's "Request analysis" button puts a request in a queue that a worker on the training PC answers (scheduled task "Yomi replay analysis", code in the site's repository). It runs a copy of
the program, so after a change here, or to use a newer net (`YOMI_REVIEW_NET`), stop the task, copy `src\Yomi.ReplayReview\bin\NetCheck\net8.0` over `data\review-tool`, and start the task again.

## Many games at once

`Yomi.ReplayReview <file.replay>... --net <dir> --odds <file.jsonl>` writes only the odds, for both players (about 2 s a game). `python/human_odds.py` sums them up. The replay site's
`scripts/fetch-study.mjs` copies the shared games that may be studied, with every name replaced by a code first; they and everything read from them stay in `data/`.
