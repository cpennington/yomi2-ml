# Remote game workers (selfplay-hub on more than one PC)

The hub (`selfplay-hub`, driven by `python/hub.py`) keeps the networks, the GPU and the training on the hub machine. Another
PC on the LAN can lend it CPU: it runs `Yomi.Headless.exe remote-workers`, which starts game workers
(`selfplay-serve`) there and carries their frames to the hub over TCP. To the hub they are workers like its own; the
games, results and recorded rows are the same games whoever plays them.

## How the hub uses them

- Remote workers connected when a `play` call starts play in that call next to the local ones (those that join during
  a call play from the next). The prof of every call says how many: `local`, `remote`, `remote_games` (games a
  remote worker finished first), `backups` / `backup_wins`, `aborted`, `remote_dropped`, `remote_pool`.
- A remote worker takes at most `YOMI_REMOTE_CHUNK` games (default 32) of a queued job; the rest stays in the queue.
- **Backups.** When the queue is empty and a local worker is idle, it plays a copy of the oldest unfinished remote
  job. Whichever copy finishes first counts; the other is told to abandon the job (the worker protocol's `n = -1`)
  and its results and rows are dropped. So a slow or stalled remote PC never makes a call slower than the local
  workers alone would; at worst its work is wasted.
- A remote worker that disconnects or errors is dropped; its job goes back to the front of the queue (unless its
  backup is already running) and its partial results and rows are dropped. A call never fails because of a remote
  worker. At the end of a call, a remote worker still abandoning a copy finishes that in the background and rejoins
  the pool.
- Each job's results and rows are counted once: a local worker's only copy writes straight into the call's results
  (as before), a remote or backup copy keeps its own until it is the first to finish.
- With listening off, the hub plays exactly as before.

## On the hub machine

Listening is off unless set, by environment variables or (so a running league's next stage picks it up without a
restart) by the git-ignored file `data/remote-workers.txt`:

    LISTEN=0.0.0.0:7788
    TOKEN=<the same token as the laptop's>

or `YOMI_HUB_LISTEN=0.0.0.0:7788` and `YOMI_HUB_TOKEN=...` in the environment of the process that starts the hub
(they win over the file; `LISTEN=off` or deleting the file turns it off). A token is required unless the address is
a loopback one. Every hub started from then on listens: a stage's hub, but also an eval or panel hub started while one
is running; the second one finds the port taken, logs `not listening for remote workers` and plays with its own
workers.

The hub must run an engine build that has this feature: the published one (`data/engine/current.txt`) is used by
training, so publish one first (`python python/publish_engine.py`).

**Firewall:** the first time a hub listens on a non-loopback address, Windows asks whether to allow
`Yomi.Headless.exe` on the network. Allow it on **private** networks. Each published engine folder is a new
executable path, so Windows may ask again after a publish; until it is allowed, the laptop's log shows `TimedOut`
or `ConnectionRefused` and retries. To allow the port once for all builds instead (admin PowerShell):

    New-NetFirewallRule -DisplayName "Yomi hub remote workers" -Direction Inbound -Protocol TCP -LocalPort 7788 -Action Allow -Profile Private

The hub's log (the training log) shows `listening for remote workers on ...`, then a line per worker that joins or is
refused (wrong token, different build, version), with the reason.

### Serve-only (downloads and engine checks, no remote play)

A line `WORKERS=off` in `data/remote-workers.txt` (or `YOMI_HUB_WORKERS=off`) keeps the listener for the HTTP
downloads and `/report` but refuses every worker and GPU host, with a reason that starts `serve-only`. The log then
says `serving downloads and reports only (WORKERS=off) on ...`. `remote-workers` exits with code 5 on that refusal and
the launcher (`-Role worker`) asks again only every 10 minutes, so an old worker setup does not hammer the hub. This is
the mode for the laptop's engine checks: it never plays training games (on Wi-Fi it slowed training).

### Engine checks from the laptop (`-Role check`)

`publish_engine.py` also builds the **engine check package** `data/laptop-worker/yomi-check-<build id>.zip`: the
same source built against the game's own rules DLL (self-contained, with `YomiRulesAssembly.dll` and the other game
DLLs from the install), served at `GET /check.zip`. A launcher started with `-Role check` never joins as a worker; for
each new hub build it downloads the worker zip and the check package and compares, on fresh random seeds, at Idle
priority (`-Jobs` processes at a time, default 3; `-Scale` multiplies the game counts):

- `rand`: per-game state digests (`enginebench --digestout`) of random games, source engine vs the game's DLL;
- `ai`: games against the built-in AI, the engine's AI on both sides;
- `prod`: our ported Hard AI on the source engine (what training plays) vs the game's AI on the game's DLL;
- `aicheck` in the DLL build: the ported Hard AI's move vs the game's, decision by decision.

A new build gets a batch of 5000 random games and 600 for each AI check (about 80 s on an 8-core hub with 2 jobs), then
rounds a fifth that size run on new seeds until the next publish. For a game whose digests differ it replays that seed
move by move (`enginebench --moveout`) to find the first move where the builds part. Reports (JSON: build, seeds
checked, per-set counts, mismatches with seed, move index and both sides' move and state hash, failed checks) are
POSTed to `/report?token=T` (the new-build batch at once, background rounds every 30 minutes, any mismatch or failure
at once). The hub appends each to `data/laptop-checks/reports.jsonl`, keeps a report with mismatches whole as
`data/laptop-checks/mismatch-<time>-<build>.json`, and logs `ENGINE CHECK MISMATCH ...` in its log. With no hub up the
launcher keeps checking the newest build it has and holds reports in `<root>\reports\pending` until a hub takes them;
mismatches also go to `<root>\MISMATCHES.log`.

    powershell -NoProfile -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\YomiWorker\launcher.ps1" -Hub <hub address>:7788 -Token <token> -Role check

## On the laptop

### Launcher (downloads the hub's build by itself)

The hub's listening port also answers plain HTTP (`src/Yomi.Headless/HubHttp.cs`), token required (403 without it):

- `GET /build?token=T`: the hub's build id (16 hex digits, as the logs print it)
- `GET /worker.zip?token=T`: the laptop worker zip whose `yomi-worker/buildid.txt` is the hub's build id
  (`data/laptop-worker/yomi-worker-<id>.zip`, else `yomi-worker.zip`); 404 and a hub log line if none matches, so a
  mismatched zip is never served
- `GET /launcher.ps1?token=T`: the launcher (from that zip, else `scripts/yomi-worker-launcher.ps1`)

Requests run on the listener's connection threads, never on the play loop. One-time setup on the laptop, in
PowerShell (a folder of your choice; the hub must be up, i.e. a stage running with a build that has this):

    $r="$env:LOCALAPPDATA\YomiWorker"; md $r -Force >$null; iwr -UseBasicParsing "http://<hub address>:7788/launcher.ps1?token=<token>" -OutFile "$r\launcher.ps1"; powershell -NoProfile -ExecutionPolicy Bypass -File "$r\launcher.ps1" -Hub <hub address>:7788 -Token <token> -N 7

and afterwards only the last part (`powershell ... launcher.ps1 ...`). The launcher loops: asks `/build`; if
`<root>ersions\<id>` is missing, downloads `/worker.zip`, checks it (length, a zip, `buildid.txt` = the id), unzips
it there and keeps the last 2 versions; runs that version's `remote-workers`. When the hub refuses those workers as a
different build (a publish; `remote-workers` then exits with code 3 instead of retrying), the loop fetches the new
build at once. Hub unreachable (between stages) or workers exited otherwise: waits 5 s doubling up to 60 s. A newer
launcher inside a downloaded build replaces `launcher.ps1` and takes over. Its log is `<root>\launcher.log`.

### By hand

The worker folder is built on the hub machine with

    dotnet publish src/Yomi.Headless -c Release -r win-x64 --self-contained -p:RulesSrc=true -o data/laptop-worker/yomi-worker

plus `dumps/`, `data/full/vocab.json` and an empty `yomi2.sln` (marks the folder as the repo root) copied into it.
`python/publish_engine.py` does all this after every publish (and zips it to `data/laptop-worker/yomi-worker.zip` and
`yomi-worker-<build id>.zip`, the last 3 kept, adding `buildid.txt` and `launcher.ps1` and keeping
`start-worker.cmd`), so after a publish the launcher picks it up by itself, or the folder can be copied by hand.
It is self-contained (no .NET install needed, about 80 MB). Copy the whole folder to the laptop and run

    Yomi.Headless.exe remote-workers --hub <hub address>:7788 --token <token> [--n N]

(or `start-worker.cmd` in the folder). `--n` is the number of worker processes (default: logical processors - 1).
Each waits for the hub between frames, so on Wi-Fi a little more than one per core can pay off; watch Task Manager's
CPU graph. Each connection reconnects by itself (1 s backoff growing to 30 s) when the hub is not there, restarts
between stages, or drops; leave it running.

- **Address:** the hub machine's LAN address (`ipconfig` on it), or its Tailscale (or other VPN) address from
  anywhere, at the cost of more latency. Every frame waits for a reply, so latency
  matters more than bandwidth: wired Ethernet (a USB adapter) beats Wi-Fi.
- **Traffic:** frames are deflated (about 6x smaller); about 65 KB per game, so 30 games/s is about 16 Mbit/s.
- **Same build:** the hub refuses workers whose build differs, and `remote-workers` then exits with code 3
  (`YOMI_REMOTE_KEEP=1`: keeps retrying every minute instead; `start-worker.cmd` then stops at its `pause`). The build covers the engine's and the game's code, `dumps/` and the
  encoder's vocab; `YOMI_BUILDID_VERBOSE=1` prints each part's hash on either side). After publishing a new engine, the
  launcher fetches the new folder (or copy it by hand). The encoder's switches (`YOMI_ORACLE`, `YOMI_SPEED_INPUTS`, ...) come
  from the hub, so the laptop needs no settings.
- A hub whose workers use `YOMI_BELIEF` (a local file) refuses remote workers.

## GPU hosts (a PC with an NVIDIA GPU plays whole jobs)

In per-move mode every move of every game waits for a round trip to the hub, so on Wi-Fi a remote worker mostly
waits (about 10 ms a frame). A PC with a usable NVIDIA GPU instead joins as a **GPU host**: `remote-workers` starts
its own `selfplay-hub` (the same code, on that PC's GPU and its CPU workers) and the hub sends it whole jobs. Its
N slots are remote workers to the hub (same queue, chunks, backups, drops and prof counts). Each job is one message:
the spec's agents, games, seeds and settings, plus the nets by SHA-256. A net's weights (about 30 MB) are sent once
per connection, on a writer thread so the play loop never waits for them, and the host keeps them in
`data/hostcache` (the 24 used last). The host plays the jobs that arrive together in one call of its hub (grouped by
learner and settings) and sends back the results and learner rows of all of them in one deflated message (about
20 KB a game). The hub gives each job's results their spec and game numbers and the rows their keys.

- **One copy counts.** A game played on another GPU (other batching, another sampling seed per job) is not the
  same game as a local copy of it, so as for any remote job only the first copy to finish counts, whole. A host's job
  cannot be stopped; a result that comes after its backup won is ignored.
- **Mode:** `remote-workers --mode auto|gpu|cpu` (or `YOMI_REMOTE_MODE`). auto (the default) plays on the GPU when the
  CUDA DLLs load and NVRTC can target the device, otherwise per move. When the local hub fails to start three times in
  a row, it falls back to per move.
- **CUDA DLLs:** the hub's own (`cudart64_13`, `cublas64_13`, `cublasLt64_13`, `nvrtc64_130_0`,
  `nvrtc-builtins64_132` from torch in .venv: CUDA 13.2). `publish_engine.py` packs them once into
  `data/laptop-worker/cuda-<id>.zip` (about 480 MB); the hub serves `GET /cuda` and `/cuda.zip`. The launcher, on a
  PC with an NVIDIA GPU, downloads the package once into `<root>\cuda\<id>` and passes it as `YOMI_CUDA_DIR`
  (`Cuda.DefaultDir`: `YOMI_CUDA_DIR`, else `<folder>\cuda`, else .venv's). CUDA 13.2 needs a driver whose nvidia-smi shows CUDA Version 13.2 or higher (the laptop: 595.79)
  and a GPU of compute capability 7.5 (Turing, e.g. GTX 16xx) or newer.
- **Any NVIDIA GPU:** the hub compiles its kernels for the device it finds (`Cuda.DeviceArch`: the device's compute
  capability, or the newest NVRTC target below it; `--arch` or `YOMI_CUDA_ARCH` override it). Its log says
  `GPU target compute_XX`.
- **GPU memory:** nets kept loaded (`YOMI_HUB_KEEP_NETS`) default by the GPU's memory: 8 from 10 GB, 5 from 6 GB,
  else 3 (about 100 MB each with their graphs). Playing takes well under 1 GB on a 4 GB card.
- The host's log prints a line per batch (`played 7 jobs, 224 games in 1.8 s ..., sent 4.2 MB`); the hub's log prints
  `GPU host NAME joined with N slots` and, if it goes, `GPU host NAME lost: ...` (its jobs go back to the queue).

## Protocol

See `src/Yomi.Headless/RemoteWorkers.cs`: hello (magic `YRW1`, version 2, 32-byte build id, flags, token, name, and for
a GPU host, flag 2, its slot count), the hub's answer (status, then the workers' environment or the reason for
refusing). Then, for a per-move worker, its frames (deflated) one way and the hub's actions the other, exactly as over
a local worker's pipes. For a GPU host, messages (int32 type, int32 length, payload: net, job, done batch); see
`SelfPlayHub.GpuHosts.cs` and `GpuHost.cs`.

`YOMI_REMOTE_DELAY_MS` (tests only) makes remote-workers wait before passing each message from the hub to its worker.
