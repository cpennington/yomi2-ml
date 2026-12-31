# Running the league without chat

The league runs under one supervisor, `python -m yomi supervise` (python/yomi/supervisor.py; the old bash version's design notes are in docs/supervisor-design.md). It trains one round at a time, forever, and resumes
where it left off after any stop. It runs three island leagues in turn: A (the main line, `data/full/twopop2`),
B (seeded from sp6, `data/full/islandB`) and C (seeded from the vs-Hard specialist, `data/full/islandC`). Each
island's mains join the other islands' training pools. After every round, both new mains play the held-out panel
(`python/panel.py`, results in `data/full/panel.jsonl` and `panel.log`), which no island trains against. Control it from PowerShell in the repo folder, or with the buttons at the top
of the dashboard (`python python/dashboard.py`, then http://localhost:8765).

```powershell
.venv\Scripts\python.exe python\trainctl.py status
```

| Command | What it does |
|---|---|
| `status` | Shows whether the league is running or paused, the current round and stage, the latest iteration, and free disk space |
| `pause` | Training holds at its next iteration. GPU work stops, but the trainer keeps its GPU memory. The game watcher leaves a pause made by hand alone. |
| `resume` | Lifts a pause, including one the game watcher set |
| `stop` | Finishes the current round (up to about an hour), then stops |
| `stop --now` | Stops at once. The stage that was cut off restarts from scratch at the next start; finished stages are kept. |
| `start` | Starts the league and the game watcher, or cancels a pending `stop` |

The game watcher (`scripts/gamewatch.sh`) pauses training while Madden, eFootball, Minecraft or any Steam game runs. It lifts the pause 3 minutes after the
game closes.

## Test queue

Put a job script in `data/full/queue/` (for example `010-hard34.sh`). Experiments come first: before every island round the
supervisor runs all queued jobs, oldest first (islands train only while the queue is empty), logs it to `queue/<job>.log`, and moves it to `queue/done/`. Jobs are usually
fixed-budget A/B arms made with `scripts/arm.sh` (see its header for options), each scored on the held-out panel
with the tag `exp-<name>`. Use two or more seeds per option. A job cut off by a stop runs again at the next start.

## Training code: smoke test and pinning

Stages, panels and test arms run from a pinned copy of the training code (`data/code/<hash>/python`, named in
`data/code/current.txt`), not from `python/` itself. The copy holds only the files league stages import:
`python python/pinned.py` lists them (the import closure of league_two_pop, full_stream, panel, ladder, char_breakdown
and early_check). Editing anything else in `python/` (the dashboard, mini-game scripts, analysis tools,
`python/attic/`) does not start a smoke test. When one of the pinned files changes, the supervisor's next turn first runs a
smoke test of the new code: a one-round league at toy sizes, started from A's newest mains, that exercises
everything the league uses (exploiters, both mains with adapters, the oracle critic, the hand guesser, magnet
refreshes, and the head-to-head). It takes about 10 minutes.
- If the smoke test passes, the new copy becomes the pin.
- If it fails, training keeps running on the old copy. The supervisor logs the failure and writes
  `data/full/CODE-WARNING`, which `trainctl status` shows. The log is `data/code/<hash>.smoke.log`. That code is not
  tested again; the next edit to a pinned file gets a new test.

To change a script while a queue job may be running it, write the new version as `scripts/<name>.sh.next`. The
supervisor swaps it in at the start of its next turn.

## Named nets, pools and the standard recipe

`python/registry.py` is the one place for the fixed nets (sp6, twopop r04 steady/reader, imitw, sp1, sp2, vshard),
the BASE pool every training pool starts with, the eval field, the panel's net opponents, the islands (directory,
seed, first round, anchoring), how a league round's / an arm's / a spec test's pool is built, and the training
recipes. the supervisor (python/yomi/supervisor.py), arm.sh and the spec scripts call its CLI (`python python/registry.py pool A 38`,
`arm-pool`, `field`, `recipe league`, ...; see the module docstring); league_two_pop and panel import it.

`full_stream --recipe league` starts from the standard main-stage flags (hub, 24 workers, 1024x3, GAE 0.95,
league 0.4 / uniform 0.3, Hard AI 10%, eval scale, the field, evals every 50 with 512 games, oracle critic from
column 2515 with the hand guesser at 0.5); explicit flags override it. `--recipe exploiter` is the fixed-pool
exploiter stage. The scripts print the same flags with `registry.py recipe <name>` rather than pass `--recipe`, so
they also work with an older pinned copy.

## Disk

Each round keeps about 170 MB. Before each round, the supervisor checks free space on D:.
- Below 20 GB, it deletes per-eval checkpoints and hub caches.
- Below 10 GB, it stops and writes the reason to `data/full/STOP`. Free some space, then run `start`.

## Files (data/full)

| File | Purpose |
|---|---|
| `PAUSE`, `PAUSE.user` | A pause; `PAUSE.user` marks one made by hand |
| `STOP` | Stop after the round; its text says why |
| `CODE-WARNING` | New training code failed its smoke test; the league still runs the old copy |
| `league.log` | The supervisor's log: rounds, hooks, disk cleanup |
| `twopop2.log`, `islandB.log`, `islandC.log` | Per-round results per island |
| `panel.log`, `panel.jsonl` | Held-out panel after each round (general strength) |
| `ladder-rNN.log` | Ladder after rounds 30, 34, 38, ... |
| `hooks/after-rNN.sh` | A one-off job that runs after round NN, such as the Gwen specialist test after round 30 |

## Learning-rate schedule and EMA in the league (from 2026-12-09)

Main stages (not exploiters) run a global learning-rate schedule: 3e-4 falling linearly to 3e-5 over the first 6,000 main-stage
iterations the league trains (all islands and both populations count), then constant 3e-5. Each stage starts at the rate where
the previous ones stopped; `data/full/lr-schedule.json` holds each stage's first global iteration and iterations run (a stage that
is re-run after a crash keeps its start). To restart or change the schedule edit that file, or pass `--lr-sched START,END,OVER`
(`""` for the old constant rate) to python/league_two_pop.py.

Main stages also keep an EMA of the weights (`--ema 0.99`, saved as ema.pt). When a main stage finishes, last.pt and ema.pt each
play Hard AI and the field (1,024 games per opponent); if the EMA scores higher it replaces best.pt (the previous one is kept as
best-raw.pt), so it is what enters the pool, migrates to the other islands and gets the panel score. The result is in the stage's
ema-pick.json and the round's metrics (`<pop>_last_field`, `<pop>_ema_field`, `<pop>_published`). `--no-ema-publish` keeps best.pt
as is; `--ema 0` turns the average off. Evidence: rv-lrdecay s1/s2 and rv-lr1e4 (data/full/panel.log, docs/future-tests).
