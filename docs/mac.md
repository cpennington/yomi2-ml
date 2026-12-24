# A Mac as a second trainer

Goal: a MacBook Pro runs exploiters against frozen nets while the desktop trains the islands. Nothing here has run on a Mac yet.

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

## Not built yet

The exploiter runner for the Mac, and bringing its results into the desktop's database. A run there would use other arithmetic
(Metal, perhaps fp32), so its first use needs an entry in docs/research-log.md.
