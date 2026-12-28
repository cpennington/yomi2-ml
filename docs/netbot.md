# Playing against the network in the game (NetBot plugin)

A BepInEx 5 plugin (`src/Yomi.NetBot`) lets a trained policy network play the CPU seat in the real game client,
in place of the built-in AI. Personal, offline use only.

## How it works

- The client asks the AI for a move with `YRulesGame.AIMove(p)` on a copy of the live game (`GameUI.DoAIMove`).
  A Harmony prefix answers that call with the network's move.
- Features come from the same `FullEncoder.cs` (linked into the plugin), so the network sees exactly what it saw in
  training, including the combat history and game summary. Actions are mapped as in `selfplay-serve`: one action
  per rank, the first legal copy is played, and moves sampled from the softmax over legal actions (temperature 1).
- Dead-end pruning as in `selfplay-serve`: within a turn, a move after which the bot could only cancel or undo is
  dropped from its later choices. A prefix on `GameUI.PlayMove` records who moved last.
- The forward pass runs on the CPU (sparse first layer), about 2 ms per decision under .NET 8.

Guards (any failing guard, or any exception, hands the move back to the built-in AI):
- `Yomi2.gameMode` must be `SingleMatchVsCpu` (or `Career` if `AllowCareer`); online modes are refused outright.
- No tutorial, the CPU seat must be `PlayerType.AI` facing a `Local` player, at the configured difficulty
  (`ReplaceLevel`: comma-separated levels or `Any`; default `Hard`, e.g. `Hard, Unfair` for both).
- Unfair gives the CPU 20% more max life (`YPlayer.GetMaxLife`). The network keeps it by default; with
  `UnfairLifeBonus = false` a postfix on `GetMaxLife` gives it normal life. Headless, the net with the bonus beats
  Hard AI 0.846 (512 games, `Yomi.NetBotCheck ... 512 4 Unfair`) vs 0.783 without.
- Over 300 decisions in one turn falls back to the built-in AI.

Config (`BepInEx\config\local.yomi2.netbot.cfg`, written on first run): `Enabled`, `ReplaceLevel`, `UnfairLifeBonus`, `AllowCareer`,
`Temperature`, `LogMoves` (each move, its probability and the value estimate go to `BepInEx\LogOutput.log`).

## Building a package

```
dotnet build src\Yomi.NetBot -c Release
.venv\Scripts\python.exe python\export_netbot.py --ckpt data\full\twopop2\r08-reader-main\best.pt
```

This writes `data\netbot\YomiNetBot\` (plugin DLL, `net.bin`, `vocab.txt`, `fixture.bin`, `source.txt`).
Compile-time references: BepInEx.Core 5.4.21 from nuget.bepinex.dev (not shipped) and the game's assemblies in place.

Check it outside the game (forward pass against torch, then games vs Hard AI from both seats):

```
dotnet build src\Yomi.NetBotCheck -c NetCheck -p:Optimize=true
src\Yomi.NetBotCheck\bin\NetCheck\net8.0\Yomi.NetBotCheck.exe data\netbot\YomiNetBot 1024 4
```

(Its own configuration, so it never rebuilds `src\Yomi.Headless\bin\Release`.)

## Installing

In PowerShell, from the repo folder, with `$Game` set to your Yomi 2 folder (Steam: Manage > Browse local files):
```
$Game = "C:\Program Files (x86)\Steam\steamapps\common\Yomi 2"
```

1. BepInEx 5.4.23.6, x64, extracted into the game folder:
   ```
   Invoke-WebRequest https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.6/BepInEx_win_x64_5.4.23.6.zip -OutFile $env:TEMP\BepInEx_win_x64_5.4.23.6.zip
   Expand-Archive $env:TEMP\BepInEx_win_x64_5.4.23.6.zip -DestinationPath $Game
   ```
2. Start the game once from Steam and quit. This creates `BepInEx\plugins` and `BepInEx\config`.
3. Copy the plugin folder:
   ```
   New-Item -ItemType Directory -Force "$Game\BepInEx\plugins\YomiNetBot"
   Copy-Item data\netbot\YomiNetBot\* "$Game\BepInEx\plugins\YomiNetBot" -Force
   ```
4. Play a single match vs CPU on Hard. `BepInEx\LogOutput.log` should say `NetBot loaded` and then list its moves.

Before playing online, turn BepInEx off (the plugin already refuses online modes; this keeps the client stock):
```
(Get-Content "$Game\doorstop_config.ini") -replace '^enabled\s*=.*','enabled = false' | Set-Content "$Game\doorstop_config.ini"
```
(`enabled = true` turns it back on.) To remove everything, delete the files the zip added to the game folder (`winhttp.dll`,
`doorstop_config.ini` and the others at the top of the zip) and the `BepInEx` folder.

Updating the network later: rerun `export_netbot.py` with another checkpoint and repeat step 3.

## Drop-in build: one winhttp.dll, no BepInEx (2026-12-17)

`data\netbot\dist\winhttp.dll` (about 21 MB) is the whole bot: copy it next to `Yomi2.exe`, delete it to uninstall.

- `UnityPlayer.dll` imports `WINHTTP.dll` and Windows looks in the exe's folder first. The loader
  (`native\dropin\loader.c`) forwards all 70 winhttp exports to the system DLL and, in `Yomi2.exe` only, starts a
  thread that waits for the game's Mono to load Assembly-CSharp, attaches, loads the embedded managed payload from
  memory and calls `Yomi.DropIn.Entry.Init`. Our own code, no Doorstop.
- Payload (`src\Yomi.DropIn`, `YomiBot.dll`): NetBot + BotHost (same patches as the BepInEx plugin), HarmonyX 2.10.2
  with MonoMod and Cecil embedded as resources and resolved from memory; the `System.Reflection.Emit*` facades they
  reference map to the game's mscorlib. The exported net (`net.bin`, `vocab.txt`) is embedded too.
- `GameUI.PlayMove` is patched on the bot's first move, not at start: preparing it runs UI static constructors.
- The encoder is built on the first move, after the game's rules engine global init (character and gem lists).
- Log: `YomiBot.log` next to `Yomi2.exe`, fresh each launch. Optional `YomiBot.ini` there (`name = value`):
  `Enabled`, `ReplaceLevel` (default Hard), `UnfairLifeBonus`, `AllowCareer`, `Temperature`, `LogMoves`.

Build (needs `pip install ziglang` in the venv):

```
.venv\Scripts\python.exe python\export_netbot.py --ckpt data\full\seedE\r23-reader-main\best.pt --out data\netbot\E-r23 --features 2515 --env YOMI_SPEED_INPUTS=1 --opt no-backout=1 --opt turn-budget=50
.venv\Scripts\python.exe python\build_dropin.py --net data\netbot\E-r23 --test
```

`--test` builds `native\dropin\testhost.c` as a scratch `Yomi2.exe` that hosts the game's own Mono runtime and
Managed folder (read only), loads the drop-in and passes when `YomiBot.log` says the patches went in. The play rules
match selfplay-serve for the current nets: speed inputs on, no back-outs while anything else is legal, turn budget 50
(then the built-in AI finishes the turn), toggle cap 8, dead-end pruning. E r23 headless: 0.760 vs Hard over 1,024
games (`Yomi.NetBotCheck data\netbot\E-r23 1024 4`).

### Bug found 2026-12-17: gem one-hot layout in the client
The client calls `YRulesGame.SetValidGemsForRandomSelect(YGemColorEx.AllAvailable(ownsExpansion))`, 8 gems with
the expansion, while training (headless) keeps the engine's default 6. The encoder took its gem one-hot order from that
list, so in the game every feature after the gem block was shifted: the first in-game match (Cale, 12-17) had the
net playing on garbage inputs (it took 2,521 features and used the first 2,515). Headless with the client's gem list
the old export wins 0.270 vs Hard (256 games); exports now carry the training orders (`C`, `G` lines) and width
(`F`), and NetBot refuses a different width: 0.723 under the same conditions (`Yomi.NetBotCheck ... Hard clientgems`).
The headless training harness was not affected. Orange and Diamond gems were never seen in training (they encode as
Red). Nets of loop U from round 11 on know them: export those with `--features 2521 --env YOMI_SPEED_INPUTS=1 --env YOMI_GEM_INPUTS=1`
and check them with `YOMI_GEMS8=1` set too (2026-12-28; it then reports a gem order mismatch, which is expected).

## Mac build: YomiBot.dylib (2026-12-27)

The Mac game (Unity Mono, Intel and Apple Silicon) is signed with entitlements that allow `DYLD_INSERT_LIBRARIES` and
unsigned libraries, so nothing in the game has to be changed. `yomibot.sh`, set in Steam's launch options, starts the
game with `YomiBot.dylib` (`native/dropin/mac/loader.c`): the same steps as the winhttp loader and the same managed
payload. It starts the game's Intel version, through Rosetta on Apple Silicon, because MonoMod 22 patches x86_64 code
there reliably. `install.sh` copies the two files and shows the launch option.

```
.venv\Scripts\python.exe python\build_mac_bot.py --net data\netbot\U-r7 --name U-r7
```

`tests/macbot/run.sh` tests loader, launcher and installer on a Mac with a stand-in for the game (no game code), and
the `mac-bot` workflow runs it on Apple Silicon and Intel. It does not test the bot in the real game: the Mac game's
managed DLLs differ from the Windows ones, so play a match on a Mac before a release. U r7 did on 2026-12-27: one full
match against a person, no errors or fallbacks in the log.

## Planner mode (2026-12-23)

Off by default. With `Planner = true` (in `YomiBot.ini`, or the BepInEx config's `Planner` section) the bot does not play its first idea at a choice between combats (draws, discards, power-ups,
abilities; not the combat cards, not combos). It plays every legal move on in 16 copies of the game through the next two combats, with the cards it cannot see redrawn and its own network on both
seats, and takes another move only when that one ends better by two standard errors in the ledger's prices (`src/Yomi.NetBot/NetPlanner.cs`; the measuring version is in the game workers).

- `PlannerSeconds` (default 4): longest think per choice. A repeat not finished in time is dropped for every move; under 6 full repeats the network's own move is played.
- `PlannerThreads` (default 0 = half the processor's threads, at most 8), at lower priority. The client asks for AI moves on a worker thread, so the picture keeps running.
- The log says for each planned choice whether the move changed, the repeats and the time. Any error plays the network's own move.

Checks: `Yomi.NetBotCheck.exe data\netbot\D-r39 2 1 Hard planner=4,8` plays games with it and reports time per choice, illegal moves and changes to the live game (must be 0).
`python\build_dropin.py --net data\netbot\D-r39 --selftest` plays part of a game in the game's own Mono runtime: 1.4 s per choice on average, 2.5 s at most, with 8 threads on the
Ryzen 7 5800XT while training ran. Each player has about 25 to 40 such choices a game.

Strength (headless, D round 47 and E round 25 with their own net as the model of the opponent): +0.05 against F round 25, +0.11 and +0.17 against D round 43
(docs/results/2026-12-22-main-planner-own-net.md). Against Hard, with D round 39: no gain (-0.001, standard error 0.012;
docs/results/2026-12-23-planner-vs-hard.md). The gain needs an opponent that plays like the net. Against people: not measured, and nothing says it helps.
