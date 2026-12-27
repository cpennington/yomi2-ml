# Training dashboard

A live local web page that charts every training, solve and search run in the run database
(`data/full/yomi.db`). Standard library only, so there is nothing to install.

```powershell
py -3 python/dashboard.py
```

Then open http://localhost:8765. The page polls every 5 seconds and redraws only what changed.
Use `--host 0.0.0.0` to look at it from a phone or laptop on the same network, `--port` to change the
port, and `--dump` to print the parsed data as JSON (all of the scan).

The code: `python/dashboard.py` is the web server, `dash_scan.py` puts together all runs, game batches and queue
jobs, `dash_islands.py` what is shown about the league's islands, `dash_gems.py` the best-gem chart, `dashdelta.py`
what changed since the page last asked, and `dash_files.py` parses files that are not in the database yet. The page
is `python/dashboard.html`.

## What it shows

Per mini-game variant (tabs; a tab with a running job is marked live):

- **Tiles**: the exact CFR+ exploitability (from `summary.json`), the best trained policy, the best result
  after search, and either the live runs or the 1% gate.
- **Exploitability during training**: log-scale curves for the ticked runs (up to 8), average policy as a
  solid line and last iterate dashed, against iteration or wall time, with the 1% gate (0.02) and the exact
  CFR+ value as reference lines. Hover for values. The table under it lists every run with last, average
  and best exploitability and doubles as the chart's table view. By default the chart follows the 5 latest runs (live first, then most recently written); ticking a run by hand switches to "my picks" until "latest 5" is chosen again.
- **Search**: one row per search setting, a gray dot for the blueprint's exploitability and a colored dot
  (safe, unsafe, safe with multi-valued leaves) for the result after per-turn re-solving. Results from logs
  without the `br0/br1` fields are from before the 2026-12-03 safety-gadget fix and are hidden unless you
  tick "include pre-fix runs".

- **Island** tab (next to Overview, 2026-12-16): one island at a time, picked in the selector. Its header (rounds, settledness signals, pool, near-duplicates, character
  opponents), the **character matchups** card (moved here from the overview), the **opponent mix** (a stacked bar per round of who the main played, by owner of the opponent
  net; click a round for the table of opponents with games, share and win rate), every **panel run** of the island's nets (with each panel opponent's win rate; "only the round
  series" by default), the latest **panel by character and gem**, and a **round by round** table. The data is `/api/island?letter=X`, built from the run database only
  (aggregated in SQL by `dashboard.island_detail`, cached until the island's rows change).
- **full** tab: full-game training runs (`data/full/*/metrics.jsonl`), one small chart per logged metric
  (win rate vs the Hard AI overall and per seat, self-play first-seat win rate, entropy, KL, decisions/s).
- **Game data** tab, grouped by source: self-play training games (the `games` key a trainer logs each
  iteration, summed), imitation data (Hard vs Hard results in `*.res`, int32[games, 8] = game, seed,
  winner, turns, c0, c1, g0, g1, names from `data/full/vocab.json`), and engine validation runs
  (`Yomi.Headless batch` shards, labelled as not training data). For the chosen run or group: games, decisions and turns per game, first-seat win rate, draws/unfinished/errors, a
  character-by-character matchup matrix (colored by games played, or by the row character's win rate,
  faded when there are few games), seats and win rate per character, agent pairings and gem mix. While a
  batch is writing, the tab is marked live and shows games per second.

- **Predicted tournament meta** (Game data tab): fits a per-game model to the selected games, logit
  P(c with g beats d with h) = A[c,d] + (U[c,g,h] - U[d,h,g]) / 2, where A is the shrunk character
  matchup and U is a character's gem-vs-gem advantage, shrunk toward its own-gem and facing-gem effects
  and the all-character gem-vs-gem table (smoothing = prior games). It then plays out best-of-3/5/7 sets
  with characters locked, game-1 gems blind (solved as a matrix game), and after each game either the
  loser counter-picks a gem seeing the winner's, both re-pick blind, or gems stay locked. The blind
  character pick between the resulting set-win matrices is solved by regret matching; the pick rates
  are its equilibrium. With "Characters: loser may switch", options are (character, gem) pairs: game 1 is
  picked blind, then the winner keeps both and the loser re-picks character and gem after seeing them;
  the table shows game-1 pick rates and each pick's most damaging counter-pick. Everything runs in the browser. Ranges
  come from 40 parametric resamples (every win count redrawn as Binomial(decisive games, observed rate), same
  game counts) re-solved in the background: 90% range of each pick rate, how often a character makes the
  meta, and which character is the top pick how often.

- **League loop** (`python/league_loop.py`, removed 2026-12-06; its runs still show; full tab): every nested `metrics.jsonl` is its own run, so
  `full/league1` (one row per round: exploit_best, exploit_last, field and Hard AI results, round time) sits next to
  `full/league1/rNN-exploiter` (vs_target) and `full/league1/rNN-main`. Tick them in the run table. The
  exploit_best chart, one point per round, should fall if the loop is working. A main run whose rows carry a
  `league` key (`{"opponent": [games this iteration, learner wins, running win rate]}`) also gets a stacked chart
  of each iteration's league games by opponent (7 most-played, the rest as "other") and the learner's win rate
  per opponent.

- **League trends** tab: every league run's per-round summary (any run logging `exploit_best` or
  `steady_/reader_exploit_best`) on one time line, by league round or by days: the exploiter's best win rate
  against each round's main (lower is better), field score, vs Hard AI, field worst case, reader vs steady, and
  round time. A one-population league's main and the steady population share a line; dashed vertical lines mark
  where each run starts. These summaries are small and are always sent in full. Below them, the head-to-head ladder (`data/full/ladder.json` from `python/ladder.py`, which the league reruns every few rounds) as Bradley-Terry Elo per net with standard errors, Elo by twopop2 round per population, the per-round slope, and each net vs Hard AI on fixed seeds.

- **Experiments** tab: the test queue (`data/full/queue/*.sh`, `done/`, `hold/`, with each job's first comment line,
  its arms from `arm.sh <name> <iters>`, iteration progress from `data/full/exp/<name>/metrics.jsonl`, and the last
  log line), the held-out panel results (`data/full/panel.jsonl`, tags `exp-<arm>`, `-best`, `-<iteration>`) grouped by option
  (`rv-<option>-s<seed>`, seeds averaged) with the delta against a chosen reference option and per-opponent cells, the
  panel score of the checkpoints scored along the way, and the head-to-head ladders of arms (`data/full/exp/ladder*.json`)
  as Elo. Differences smaller than the largest spread between seeds are greyed as likely noise. Each queued job also gets a time estimate and expected finish (the queue runs one job at a time in name order): training time per 1000 games from the arms that finished (their own option first, else the median, with the fastest and slowest as the range), a running arm at its own pace, a couple of minutes per net scored, and fixed guesses for specialist tests (two 800-iteration arms plus measuring) and the ladder job. The GPU is shared, so treat it as rough.

- **Island history** tab: one island (A twopop2, B, C, D fresh, and the older leagues) with all its rounds chained
  end to end, so every metric is a single line over the island's whole life instead of a chart per round. The
  rounds' mains' field score, vs Hard and field worst case (by training iterations, round or days; one point per
  round as the mean of its evals, every eval, or an EWMA with a 1, 3 or 10-round half-life drawn over the faint raw evals), the held-out panel after each round (mean, held-out only or one
  opponent), the exploiters' best result, ladder Elo for island A, and a round-by-round table.

A run counts as live when the database says that it is running and a row arrived in the last 3 minutes.

The page polls `/api/delta?since=<version>`, which answers with only the runs, batches, islands and other sections that
changed since the version it has (`python/dashdelta.py`), and it does not poll while its tab is hidden. Before
2026-12-25 it took everything again every 5 s, 11 MB or 70 MB on the Game data tab, and the browser was slow to free it.

`/api/data` is gzipped and carries an ETag, so a poll while nothing changed is an empty 304 (the page shows
the time of the last check itself). To stay light on a phone it sends full points only for live runs and the
runs named in `?full=id,id` (the page asks for its ticked runs and the open tab's latest), every other run's
last point plus `lastv`/`maxv` (last and best value of each metric), and the per-batch game count tables only
with `?games=1` (while the Game data tab is open); `?full=*` sends every run in full. One scan is
shared by all pages; when it is over 15 seconds old, a background thread makes the next.

## How runs get on it

The trainers write their rows to the run database themselves (`python/runlog.py`), so their runs need nothing. Other
files get in with `python -m yomi sync`, which walks `data/` (skipping `dataset` and `replays`) and stores what
`python/dash_files.py` reads from:

| File | Written by | Parsed lines |
|---|---|---|
| `<run>/metrics.jsonl` | `python/runlog.py` or anything writing the same shape | `{"step": N, "t": unix_s, "seconds": s, "<metric>": number}` |
| `*.log` | stdout of `mini_selfplay.py`, `Yomi.Mini solve`, `Yomi.Mini search` | `iter N  Ts  exploitability last X, average Y`; `iter N  Ts  value(P0) V  exploitability E`; `== <policy> depth N`, `blueprint: exploitability X`, `per-turn subgame solve (...): exploitability X ... [Ts]` |
| `<run>/curve.json` | `mini_selfplay.py` at the end of a run | `curve[]` |
| `<variant>/summary.json` | `Yomi.Mini solve` | `curve[]` and the final exploitability (reference line) |
| `<run>/metrics.jsonl` `games` key | `python/runlog.py` (`games_summary()`), per trainer iteration | `{"games", "turns", "decisions", "errors", "unfinished", "matchups": {"P0char\|P1char": [games, p0 wins, p1 wins, draws]}, "gems", "agents"}` |
| `*.res` | imitation dataset dump | int32[games, 8]; rows with 0 turns (not yet written) are skipped |
| `<run>/part-*.jsonl.gz` | `Yomi.Headless batch` | `players` (character, gem, agent), `winner`, `turns`, decision count; a truncated shard end is skipped |

A `foo.log` next to a `foo/` run directory is the same run; the fuller source wins. The variant is the
first directory named like `v1` or `v1-grave-h4`, otherwise a `vN` in the file name (`search/v1-fixed.log`).

To get a run in, either tee its stdout into a `.log` under `data/` and run `python -m yomi sync`:

```powershell
py -3 python/mini_selfplay.py ... | Tee-Object data/mini/v1/my-run.log
```

or log from Python:

```python
from runlog import RunLog
log = RunLog(out_dir, config=vars(args), game="v1")
log.log(step=it, exploitability=expl, avg_exploitability=aexpl)
```

## Finish notifications

`python/queue_events.py` prints what finished in the experiment queue since its last run (a job moved to `queue/done`,
an arm scored on the panel with its change against the base arm, a job whose log says "failed") and is silent when
nothing changed. State is kept in `data/full/queue-events.json`; `--peek` reads without remembering. A scheduled check in the
Claude thread runs it every 20 minutes and, when it prints something, posts to the thread, pushes a phone
notification and tells the training thread. That schedule lives in the Claude session (gone when it ends, expires after 30 days).
