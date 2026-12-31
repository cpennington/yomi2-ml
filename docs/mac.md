# A Mac as a second trainer

Goal: a MacBook Pro runs exploiters against frozen nets while the desktop trains the islands. Cale runs it by hand (2026-12-24): no agent, hub or
remote control on the Mac, so everything is one folder, two commands and one file to carry back.

## What runs where

- **Games**: `selfplay-hub` runs the networks on the CPU when there is no NVIDIA GPU (`--backend cpu`, or
  `YOMI_HUB_BACKEND=auto|cuda|cpu`; auto is the CPU on macOS). `src/Yomi.Headless/CpuNet.cs` computes the first layer
  from the nonzero inputs only and hands the rest to Apple's Accelerate library. `YOMI_BLAS=managed` uses our own loop instead
  (what other systems always use: right answers, but slow), `YOMI_HUB_CPU_THREADS` the threads for the per-row work.
- **Updates**: `ppo_update.pick_device()` takes CUDA, else the Mac's GPU ("mps"), else the CPU; `YOMI_DEVICE` names one.
- With an NVIDIA GPU nothing changes: the same code path and the same numbers.
- Rows from the hub go through the rows file, as named shared memory exists only on Windows.

## The speed test

    python python/mac_package.py --zip      # on the desktop: data/mac/yomi-mac.zip (contains game files: never publish it)
    bash run.sh                             # on the Mac, in the unpacked folder

`run.sh` makes a Python environment in the folder (needs Python 3.11 or newer, or uv; macOS 15 or newer for PyTorch 2.15), signs the engine for this Mac
and runs `python/speedtest.py`. First the checks: games end in the same states as on the desktop, the encoder, the hub's
network and one update step against the CPU. Then the times: play per number of workers, the update in fp32 and bf16, and both side by side
for three minutes, because a laptop that heats up slows down. It ends with the share of the desktop's speed and writes `speedtest-<time>.json`.
`--quick` only shows that everything runs. A failed bf16 check is not fatal: fp32 is used.

The result decides: at a third of the desktop's exploiter speed or more, whole islands are worth looking at; below that, exploiter runs only,
if any. A Metal version of the hub's network is worth writing only if play, not the update, sets the iteration time and the
network is most of play.

If macOS says it cannot check the files (they were not made by a registered Apple developer), run
`xattr -dr com.apple.quarantine .` inside the package folder, and nowhere else. On a managed Mac, ask its administrator instead.

First result (2026-12-25, M4 Max, 12+4 CPU cores, 40 GPU cores, macOS 27.2, PyTorch 2.15): all checks passed, all 400 engine games as on the desktop.
Alone, play took 3.9 s (16 workers, nearly all of it the hub's networks on the CPU) and the update 3.5 s (bf16; fp32 4.0 s). Side by side an iteration
took 5.3 s at first and about 8 s after two minutes, heat or a tool scanning the 180 MB each iteration writes to disk (not settled): 24% of the desktop on exploiter runs, so exploiters only.

First profile (same day, job mac-d43-from-e): 5 s per iteration for two minutes, 7 s at thermal pressure level 2, then steady at 6 s at level 1: about 35% of
the desktop. Heat, not scanning (XProtect used under one core; iterations hardly changed when it ended). All disk traffic on the Mac was 65 MB/s, so off
Windows the hub now sends the game rows (146 MB per iteration) through stdout instead of a file (`rows_pipe`; the same bytes as the desktop's shared
memory, checked with YOMI_ROWS_PIPE=1). Weights and checkpoints still go to disk, about 60 MB per iteration.

The CPU networks' own loops (first layer, adapters) take four inputs per pass since then: on the desktop's CPU 1.1 s where the old ones took 2.8 s, same answers
as PyTorch with and without AVX. `bash run.sh tune` (python/mac_tune.py) times hub threads and game workers beside an update, three rounds in turns, and
`train` uses the newest result; the hub's profile now has cpu_first, cpu_linear, cpu_rest and cpu_sample.

First tuning (same day, High Power mode on): 4 hub threads and 16 workers stay, 5.5 s per iteration (play 5.5 s, update 4.5 s side by side), about 38% of the
desktop. More threads did not help: the first layer and adapters took as long with 8 or 12. Disk traffic fell from 65 to 29 MB/s. A Metal hub network
would gain perhaps 10 to 15%, since the update comes next (an estimate).

First job (same day): mac-d43-from-e reached the desktop run's win rate (47.4% and 47.5% against the target, iterations 401 to 600; docs/research-log.md).
Its last session, with the faster networks, took 4.7 s per iteration (44% of the desktop), 4.4 s at first and 5.2 s when warm.

## Exploiter jobs

    python python/mac_queue.py add NAME TARGET START ITERS SEED    # on the desktop (START `-`: a random start; --first: before the others)
    bash run.sh watch                                              # on the Mac, after a passed speed test: takes jobs as they come
    python python/mac_queue.py list                                # on the desktop: the queue and what the Mac is doing
    python python/mac_queue.py collect                             # on the desktop: finished runs into data/full/exp/ and the run database

The queue is `queue/` in the desktop's shared folder: `<name>.json`, written last, and `nets/<hash>.pt`. The Mac looks there once a minute when idle and
between jobs, checks each net's hash, and keeps a copy in `jobs/`, so it goes on without the connection. `remove NAME` takes a job out; one the Mac has
begun still finishes. A failed job sends its log and is not tried again until the next start; the others go on. Only a running job keeps the Mac awake.
`bash run.sh train --hours 8` runs the same queue and stops when it is empty or the time is up.

The queue also holds analyses (`"kind": "look"`, python/looks.py): python/same_spot.py on two exploiters of a loop, minutes instead of hours, put first by the
loops themselves. An analysis that is cut off starts again. `collect` stores the result in the run database only; `python python/looks.py show` prints it.

While a job runs, the last line of the window is a bar with the percentage, the time left and when it will be ready, from the last 100 iterations (new every half minute); every five minutes
the training log's newest line comes above it. `mac_queue.py list` on the desktop shows the same line.

Results copy themselves to the desktop's shared folder when it is connected (`/Volumes/mac-results`, python/mac_share.py); `bash run.sh send` copies
what is missing later. On the desktop that folder is `mac-results`, outside the repo.

Connect the folder once in Finder (Cmd+K) and let macOS save the password in the Keychain. The script notes the address in `.share` on the Mac, never
the password, and from then on connects again by itself: at the start of every command, between jobs or once a minute while `watch` waits, and every five
minutes during a run, with the status line. A folder that hangs, as after the desktop slept, holds up neither a run nor the watch. It asks
macOS only when the desktop answers, and a `watch` gives up after three failed tries until the next start, because each can leave a window on the screen.

`python/mac_run.py` runs the jobs in the queue's order with the workers and precision the speed test found fastest. It stops after `--hours`, right after
a checkpoint, and the same command goes on from there (`full_stream.py --resume`: weights, optimizers and random state, so the next update is
bit for bit the one an uninterrupted run would make). It waits while the Mac is on battery (`--on-battery` turns that off) or `pmset -g therm`
reports heat; how that report looks on an Apple chip is untested. `--workers` below the tested number leaves the Mac cooler.

`bash run.sh train --profile` also records, for the first 15 minutes, which programs use the CPU, disk totals and heat next to each iteration's time
(python/mac_profile.py; program names only), and copies `profile-*.json` to the shared folder while training goes on.

Every command first updates the package from `update/` in the shared folder (python/mac_update.py: hashes checked, all files or none, results untouched).
To publish: `python python/mac_package.py --zip --send D:/mac-results/update`, with `--keep-engine` when no C# changed, and `YOMI_NETS` naming the main checkout.
`watch` looks for a new version between jobs and restarts itself with it.

The compact rules engine is private and not in the package. When `engine/` in the shared folder holds another version than the Mac uses, `watch` and `train` build it before the next job
(python/mac_engine.py, about two minutes), replay the recorded games beside it, and use it only if all of them are the same; the report goes back to `engine/`. Its file `hub` is the SHA-256 of the package's
`bin/Yomi.Headless.dll` it belongs to, and the build waits until that package is installed. So the engine is sent first, then the package. A failed build stops nothing and is tried again at the next start.

The queue also takes trials (`python python/mac_queue.py trial NAME NET`, python/mac_trial.py, about four minutes, first in line): whether a shorter form of the
update is the same step on the Mac, and what an iteration gains. With `--on-engine 4` it does so beside games on the compact engine, with 4 hub threads. With `--engine` it times the compact engine instead
(python/mac_engine_trial.py), which must be on the Mac already: it is private, never in the package. With `--threads 4,6,8` it times numbers of hub threads instead, and network batches on the graphics cores beside the update (python/mac_threads_trial.py). `collect` stores the result in the run database as `data/full/exp/NAME.json`.

`python/mac_import.py` checks the file (contents, job name, the hashes of the nets it trained against, all iterations there), puts it in
`data/full/exp/NAME` and writes its rows to the run database, so `exploit_curve.py` and the dashboard read it like a run made here.

Runs there use other arithmetic (Metal, perhaps fp32), so the first use of a Mac-trained net needs an entry in docs/research-log.md.
