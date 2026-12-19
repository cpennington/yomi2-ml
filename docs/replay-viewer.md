# Replay viewer card data (`src/Yomi.ReplayExport`)

The replay viewer site ([yomi-replays](https://github.com/cpennington/yomi-replays)) reads `.replay` files in the
browser: a replay stores the full game state at every step plus the game log, so no rules engine is needed there.
What a replay does not hold is the game's codes (characters, gems, ranks, log event types) and the cards' names and
stats. `Yomi.ReplayExport` writes those from your own game setup:

```
dotnet build -c Release src/Yomi.ReplayExport
src/Yomi.ReplayExport/bin/Release/net8.0/Yomi.ReplayExport.exe --card-table cards.json
```

Upload `cards.json` with the site's `scripts/upload-cards.mjs`, and again after a game update that changes cards.
The file is derived from the game: keep it out of the repository (write it outside, or under the git-ignored
`data/`).

`Yomi.ReplayExport <file.replay> out.json` decodes a replay with the game's own engine into the site's JSON game
record. It is a checking aid: the site's `scripts/check-parse.mts` compares its browser parser against these records,
for instance after a game update changes the replay format. Its output is derived from the game too.
