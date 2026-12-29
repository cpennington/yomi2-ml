# The compact rules engine in training

Games of nets against nets and against the Hard AI can be played inside the hub by a second, faster rules engine, a DLL that is not part of this repository (it is derived from the game's rules: never commit, publish
or package it). It makes the Hard AI's moves too, the same as the old engine's (interface version 2; `YOMI_ENGINE_HARD=0` leaves those games with the worker processes). Off unless switched on. Copy of a real U round (job 1231r): iterations 22 % shorter.

## Before the first use

- Publish a build of this repository that has `SelfPlayHub.EngineCheck.cs` (`python python/publish_engine.py`). Publishing changes nothing while the switch is off.
- Copy the DLL to `data/engine/yomi2_engine-<commit>.dll` and write its full path into `data/engine/yomi2_engine.txt`. A loaded DLL cannot be replaced: a new version gets a new name and the text file is changed; hubs started after that use it.
- The hub and the DLL must have the same interface version (`EngineLib.Version`, `VERSION` in the engine's ffi.rs), or the hub logs "compact engine off" and plays as before. Hub 0a6428a has version 1 (DLL 99cbd2c); hubs with
  the Hard AI in the engine have version 2. So change `yomi2_engine.txt` at the same moment as the published build; a loop whose round is running keeps what it has loaded.
- A supervisor started before this change does not know the switch `engine`; it must be restarted once.

## On

Add a line to `data/full/SPEED`: `engine U` (one island), `engine U 70` (only its round 70), `engine UWX` (all three). It takes effect when the island's next round starts. The trainer's log then has
"compact engine on: <dll>". "compact engine off (...)" there means the hub could not use it and plays as before.

## Off

- From the next round: remove the line.
- At once, without a restart: make the file `<dll>.off` (the DLL's full name with `.off` added). Every hub looks for it at each play call, that is once an iteration, and gives all games to the worker processes from then on.
  Delete it to allow the engine again, for hubs started after that.

## The check while it runs

One game in 200 (`YOMI_ENGINE_CHECK`) is played again by an ordinary worker process with the same deal and actions: every decision's seat, inputs and legal moves and the result must be equal.
At the first difference the hub writes `<dll>.off` with the seed, the job and the actions, so every loop stops using the engine, and logs "IT DIFFERS FROM THE OLD ENGINE". The games of that one iteration have
been played by then. If the check itself fails, that hub stops using the engine too, without the file. "N games played again by the old engine, no difference" is logged every 500 games and at the hub's end.

To test a build by hand: `python/hub_engine_same.py` (same games from the same seeds) and `python/hub_engine_fixed.py` (averages over many sampled games).
