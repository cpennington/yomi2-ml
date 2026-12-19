# Headless rules host

The game's own `YomiRulesAssembly.dll` runs unmodified in a plain .NET 8 console process. No Unity,
no BepInEx and no changes to the game folder are needed.

## Layout

| Path | What |
|---|---|
| `src/Yomi.AssetDump` | Read-only extractor for the two data blobs the engine needs from `Yomi2_Data/sharedassets1.assets` |
| `src/Yomi.Headless` | Host: `Engine.Init`, `Match.Create/Actor/AIMove/PlayAI`, CLI with `play` and `selftest` |
| `Directory.Build.props` | `YomiGameDir` / `YomiManagedDir`; game DLLs are referenced in place (copied only into `bin/`) |
| `dumps/` (git-ignored) | `cards.csv`, `characterInfos.json`, `version.txt` |

## Setup (once per game patch)

`python python/setup_game.py [--game "<Yomi 2 folder>"]` does all of it. By hand:
```
dotnet build yomi2.sln -c Release
set T=src\Yomi.AssetDump\bin\Release\net8.0\Yomi.AssetDump.exe
set SA="<Yomi 2 folder>\Yomi2_Data\sharedassets1.assets"
%T% textasset %SA% "Diamond Gem" dumps\cards.csv
%T% charinfo  %SA% dumps\characterInfos.json
```
`dumps\version.txt` holds the game's version number (the `version` TextAsset; 3203 as of
2026-12-02). It is written into serialized states, so set it to match the installed build.

How the extraction works:
- `textasset` finds the `CardData` TextAsset (the card CSV) by a string inside it and walks back to
  its length prefix.
- `charinfo` finds `MainConfig.characterInfos` (23 entries) by the serialized `"Grave"` name with
  `yCharacter == 0` and decodes each element in `CharacterInfo` field order. Unity serializes bools
  as 4 aligned bytes, `Sprite` as a PPtr (4+8 bytes) and `Color` as 4 floats. The rules read only
  `comboPoints` and `normalBlocksCanFullPunish`. The other fields are kept for reference.

## Use

```
src\Yomi.Headless\bin\Release\net8.0\Yomi.Headless.exe play --c0 Grave --g0 Red --c1 Rook --g1 Blue --ai0 Hard --ai1 Hard --seed 7 --games 10 [--moves]
src\Yomi.Headless\bin\Release\net8.0\Yomi.Headless.exe selftest --games 30
```
Unspecified characters and gems are drawn from a seed-derived RNG. Seed 0 is rejected because the
engine treats 0 as "seed from a GUID".

Driver loop (same as the game's own `RulesTest.AIPlayGame`, except the AI runs on a copy as in
`GameUI.DoAIMove`. Unlike the client, it does not sync the AI's plan effects and RNG back into the live
game; `Match.AIMoveLikeClient` does, for fidelity with real games. Both are deterministic):
```
g = Match.Create(setup)              // InitGame(..., randomSeedNum) + HandleMove("")
while ((p = Match.Actor(g)) >= 0)    // honors Mistress Command; -1 at GameOver
    g.HandleMove(Match.AIMove(g, p), p, false, out _)
```

## Results so far (2026-12-02, Ryzen 7 5800XT, one thread)

- `selftest --games 30`: all pass. Checks the same seed gives the same final state, replaying the
  recorded move list from a fresh game gives the same state, and serialize → deserialize →
  serialize is identical at every step (~3,600 states).
- Throughput, Hard vs Hard: about 40 games/s and 4,600 moves/s per thread. Almost all of that
  time is the built-in AI. With 16 logical cores, a parallel runner should do several hundred
  games/s locally.
- Sanity: Hard beats Easy 75–25 over 100 games, and Hard vs Hard is 102–98 over 200 games.
- No `UnityEngine.Debug` call has fired so far. Those calls are error paths only, and none were hit.

## Not yet verified

- Determinism against the real client: replay a recorded `*.replay` file (gzip text of
  serialized states) through the host and compare states step by step.
- Behaviour of the code paths that call `Debug.LogError` outside Unity (they would likely throw).
- Rulesets other than `Normal`, ability-character and extra-gem variants.
