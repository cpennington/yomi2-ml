# Environment variables

Every environment switch the code reads (C# `src/`, `python/`, `scripts/`; `python/attic/` not included), with
its default. List them again with `grep -rhoE "YOMI_[A-Z0-9_]+" src python scripts | sort -u`.

Encoder layout and what workers play. These change the games or the features, so the hub passes them on to
remote workers (`RemoteWorkers.WorkerEnv`); a net only works with the layout it was trained on.

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_SPEED_INPUTS` | off | `=1`: the encoder's speed inputs (the league and every arm run with it; 2515 public columns instead of 2503) |
| `YOMI_ORACLE` | off | `=1`: the encoder appends the hidden-information block (hands, draws) for the oracle critic and the hand guesser; the policy never sees it. Required by `--oracle-from`; evaluations unset it (`YOMI_ORACLE=`). In the mini solver (`Yomi.Mini`): exact leaf values instead of the value net |
| `YOMI_OPTION_INPUTS` | off | `=1`: eight more public columns after the speed (and gem) block, the chances that the opponent holds a block, dodge, throw and reversal (2523 public columns with the speed inputs; give `--oracle-from 2523`) |
| `YOMI_SET_INPUTS` | off | `=1`: set-play inputs (earlier games of a set); only for set-trained nets |
| `YOMI_FORCE_CHAR` | none | a character name: the net always plays it (spec_test.sh, spec_frozen.sh) |
| `YOMI_FORCE_OPP_CHAR` | none | with YOMI_FORCE_CHAR: the other seat always plays this character (matchup specialists, spec_d_full.sh with OPP) |
| `YOMI_DLL_AI` | off | set: the built-in AI is the engine's own AIMove instead of our port (FastAI; same moves, checked by aicheck) |

Which engine and where the repo is.

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_EXE` | `auto` | the Yomi.Headless.exe to run; `auto`: the published engine (`data/engine/current.txt`, read again at each hub start), else the Release build (python/engine.py) |
| `YOMI_ROOT` | the repo above `python/` | where `data/` is; the scripts set it so the pinned code copy (`data/code/<hash>/python`) finds it |
| `YOMI_IGNORE_PAUSE` | off | `=1`: evaluations do not wait while `data/full/PAUSE` exists (a light CPU-only job) |
| `YOMI_CLIENT_OUTPUT` | off | set: keep the engine's display-only work for the game client (command strings, phase texts, AI timers and descriptions) |
| `YOMI_ENC_CHECK` | off | `=1`: the encoder's incremental game summary also re-reads the whole log every time and fails on any difference |

The hub (selfplay-hub) and its game workers.

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_HUB_LISTEN` | from `data/remote-workers.txt` (`LISTEN=`), else off | `host:port`: take remote workers and GPU hosts; `off`: never. Evaluations, checks and the scripts' one-off hubs set `off` |
| `YOMI_HUB_TOKEN` | from `data/remote-workers.txt` (`TOKEN=`) | the remote workers' password (needed to listen beyond this PC) |
| `YOMI_HUB_WORKERS` | from `data/remote-workers.txt` (`WORKERS=`) | `off`: serve downloads and reports only, refuse every worker (the laptop's engine checks) |
| `YOMI_HUB_TF32` | off | `=1`: the hub's GEMMs in TF32 (faster; not the same games as fp32) |
| `YOMI_HUB_INPROC` | off | `=1`: the trainer (full_stream.py, updbench.py) runs the hub inside its own process (python/inproc_hub.py, Windows); the supervisor sets it for the islands in `data/full/INPROC`; every other hub stays a process of its own |
| `YOMI_START_SOONER` | off | `=1`: the trainer starts the next games before it decodes this iteration's rows. This and the next three are the speed parts of job 1229e2; the supervisor sets them from `data/full/SPEED`, one line a part: `sooner`, `once`, `priority`, `cores`, `behind` (job 1229f) or `graph` (`YOMI_STEP_GRAPH`), then the islands and maybe one round (`once UWX`, `cores U 40`) |
| `YOMI_UPDATE_ONCE` | 0 (off) | rows a batch in which the magnet's log-probabilities and the hand guesser's targets are worked out once before the update's epochs (the supervisor's `once`: 16384); about 0.5 GB more GPU memory |
| `YOMI_STEP_GRAPH` | off | `=1`, with `YOMI_UPDATE_ONCE`: the update's step is recorded once as a CUDA graph and replayed for every full minibatch (python/graph_step.py); only for the loops' plain update (no learning-rate schedule), on an NVIDIA GPU; `=critic`: only in stages with a critic, the exploiters; the supervisor's `graph` and `exgraph` in `data/full/SPEED` |
| `YOMI_LIVE_COLUMNS` | off | `=1`, with `YOMI_STEP_GRAPH`: the recorded step leaves out the input columns that are zero in every row of the update (about 1,300 of 2,795); the supervisor's `live` in `data/full/SPEED` |
| `YOMI_ONE_PASS` | off | `=1`, with the recorded step and `YOMI_LIVE_COLUMNS`: the critic's, the magnet's and the hand guesser's passes before the steps run together, on the used input columns (python/one_pass.py); `onepass` in `data/full/SPEED` |
| `YOMI_STEPS_AHEAD` | off | `=1`, with `YOMI_STEP_GRAPH`: the sizes of an epoch's minibatches are read back once, so Python does not wait for the GPU between steps, and the inputs are filled in the networks' precision; same bits; `steps` in `data/full/SPEED` |
| `YOMI_STEPS_CAP` | 0 | with `YOMI_STEPS_AHEAD`: the most steps of the update handed to the GPU and not done yet (0: no limit); same bits; `cap` in `data/full/SPEED` sets 2 |
| `YOMI_STANDBY` | set by the supervisor | the folder of the process that waits with torch loaded (python/standby.py), which league_two_pop.run hands its trainer to; the supervisor keeps one while the file `data/full/STANDBY` exists |
| `YOMI_UPDATE_PRIORITY` | 0 (off) | `1` or `2`: Windows priority "above normal" or "highest" for the update's two threads (python/cpu_share.py); ignored off Windows |
| `YOMI_WORKER_CORES` | off | `=1`: the trainer's game workers keep off the last quarter of the hardware threads (16: they use 0 to 11); ignored off Windows and below 8 threads |
| `YOMI_ENGINE` | off | `=1`: the hub plays the games itself, the Hard AI's seats too, with the compact rules engine, a DLL outside this repository (docs/compact-engine.md) |
| `YOMI_ENGINE_DLL` | path in `data/engine/yomi2_engine.txt` | that DLL; while `<dll>.off` exists the engine is not used |
| `YOMI_ENGINE_CHECK` | 200 | one game in so many is played again by the old engine, and a difference stops the compact one; `=0`: none |
| `YOMI_ENGINE_HARD` | on | `=0`: games with the Hard AI in a seat and augmented starts stay with the worker processes |
| `YOMI_ENGINE_K`, `_GATHER`, `_HARD_JOB`, `_PROCS`, `_HARD_CHUNK` | 256, 1, 64, 6, 16 | games in flight per job of the engine; share of its jobs a batch waits for; its games per job with a Hard AI seat (at most 8 jobs a spec); worker processes for the games that stay with them, and their games per job |
| `YOMI_HUB_STREAM_PRIORITY` | plain streams; `top` with the in-process hub | `top` or `normal`: priority of the hub's CUDA streams |
| `YOMI_HUB_WATCHDOG` | 600 in the trainer, off elsewhere | seconds a hub call may take before the process ends itself (exit code 70); `0` = never |
| `YOMI_HUB_GRAPHS` | on | `=0`: no CUDA graphs for the hub's forward passes |
| `YOMI_HUB_LANES` | 4 | GPU streams on which a batch's nets run side by side; 1: one after another |
| `YOMI_HUB_TRACE` | off | a file: every 16th batch runs kernel by kernel with a GPU clock after each, one JSON line a call (src/Yomi.Headless/HubTrace.cs); for measuring only |
| `YOMI_HUB_DIRECT` | off | `=1`: a batch's inputs and answers are moved between host and GPU by a small kernel, not by the copy engine, where they wait behind the update's work; `=up`: only the inputs. The same games |
| `YOMI_HUB_PIPE` | off | `=1`: overlap batches in the hub loop (timed no faster) |
| `YOMI_HUB_RECYCLE` | on | `=0`: a net that is not loaded gets new GPU buffers and graphs, read one after another; on: files are read side by side and a net takes over the buffers and graphs of a loaded one of the same shape that the call does not use |
| `YOMI_CAPTURE_LOCK` | on | with the hub inside the trainer, the two never record a CUDA graph at the same moment (python/capture_lock.py); `=0` turns the lock off, only for the test python/capture_lock_check.py |
| `YOMI_HUB_LOADLOG` | off | `=1`: the hub prints where the time of each net load went (always for loads over a second) |
| `YOMI_HUB_POOL` | on | weights are read into arrays used again, so the garbage collector has less to clear (GPU nets loaded with `YOMI_HUB_RECYCLE` on); `=0`: new arrays each time |
| `YOMI_HUB_REGRAPH` | off | `=1`: the hub records every graph again before each use; only for python/capture_lock_check.py |
| `YOMI_ROWS_BEHIND` | off | `=1`, with `YOMI_START_SOONER=1`: the hub replies before it has written the recorded rows out, so the next games start sooner still (Windows; the supervisor's `behind` in `data/full/SPEED`) |
| `YOMI_HUB_KEEP_NETS` | by GPU memory: 8 from 10 GB, 5 from 6 GB, else 3 | opponent nets kept loaded on the GPU |
| `YOMI_CUDA_DIR` | `<repo>/cuda`, else torch's lib folder in `.venv` | where the CUDA DLLs are (also publish_engine.py and the worker launcher) |
| `YOMI_CUDA_ARCH` | `auto` (from the device) | the NVRTC target, e.g. `compute_75` |
| `YOMI_MAX_MOVES` | 1000 (the worker's) | moves before a game is cut off with no winner (passed to workers as `--max-moves`) |
| `YOMI_TURN_BUDGET` | 200 (the worker's) | moves by a net seat in one turn before the built-in AI finishes the turn (`--turn-budget`) |
| `YOMI_TRACE_AT` | none | workers print 40 moves of any game reaching this many moves (`--trace-at`) |
| `YOMI_WORKER_PGO` | on | `=0`: workers without tiered compilation and dynamic PGO |
| `YOMI_SAMPLE_DIR` | none | a folder: each worker job writes a sampling profile there |
| `YOMI_BELIEF` | none | a hand-guesser weights file (python/belief.py, full_stream `--belief-aux` writes `*.belief.bin`): opener search redraws hidden hands with it instead of uniformly. A hub whose workers use it takes no remote workers |
| `YOMI_BELIEF_MIX` | 1 | scales the guesser's logits (0.5: halfway between uniform and the guesser) |

Remote workers and GPU hosts (other PCs; docs/remote-workers.md).

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_REMOTE_MODE` | `auto` | `gpu`: play whole jobs on this PC's GPU; `cpu`: every network call on the hub; `auto`: gpu when CUDA is usable |
| `YOMI_REMOTE_CHUNK` | 32 | (on the hub) games of a job a remote worker takes at a time |
| `YOMI_REMOTE_KEEP` | off | `=1`: a GPU host keeps running when the hub has a different build (it exits by default) |
| `YOMI_REMOTE_DELAY_MS` | 0 | test delay per message (a slow network) |
| `YOMI_BUILDID_VERBOSE` | off | `=1`: print each part's hash of the build id (to find what differs between two PCs) |
| `YOMI_LAPTOP_DIR` | `data/laptop-worker` | what the hub serves at `/worker.zip`, `/check.zip` |
| `YOMI_CHECKS_DIR` | `data/laptop-checks` | where the hub keeps engine-check reports |

Training and profiling.

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_UPD_TRACE` | off | `=1`: full_stream logs the update's parts (prep, critic prepass, GAE, PPO, post) to metrics |
| `LEAGUE_TRAINER` | `full_stream.py` | the trainer league_two_pop runs for every stage |
| `HUB_CHUNK` | 64 | games per hub job (python/hub.py) |
| `HUB_PROF` | off | set: the hub times each call's parts (hub.prof) |
| `AIPROF_DUMP`, `AIPROF_DUMP_SITE` | 0, 3 | `aiprof` debugging: dump decisions at a site |

Mini-game solver (`src/Yomi.Mini`, research switches).

| variable | default | what it does |
| --- | --- | --- |
| `YOMI_NETEVERY` | 10 | re-query the value net every k solver iterations |
| `YOMI_BPALT` | off | set: no continual re-solving gadget (the blueprint's values for the opponent's alternatives) |
| `YOMI_TARGET` | both seats | `0` or `1`: safe re-solving for that seat only |
| `YOMI_DIAG` | off | set: print the opponent's counterfactual best-response values per subgame root before and after |

Removed 2026-12-09: `YOMI_FRESH` and `BRIDGE_STDERR` (the Python pipe driver full_bridge.py, replaced by the hub).
`YOMI_FORCE_GEM` is only a proposal in docs/future-tests/, not switches.
