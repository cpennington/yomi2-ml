# yomi2

Offline machine-learning research around the rules engine of Yomi 2:
a headless match runner, self-play training of policy networks, and a bot that lets a trained network play the
CPU seat in the real game client, offline.

**You need your own copy of Yomi 2.** This repository holds no code, data or assets of the game. Everything the
build needs from the game (its DLLs, card data, and the decompiled rules engine the fast engine is built from) is
made on your machine, from your install, by `python/setup_game.py`. Not affiliated with Sirlin Games; see
[NOTICE.md](NOTICE.md).

## Setup

Needs Windows, the .NET 8 SDK, Python (3.14 is what it is tested with; training also needs PyTorch, see
docs/python-bridge.md) and, for the fast engine, ilspycmd:

    dotnet tool install -g ilspycmd --version 8.2.0.7535
    py -3.14 -m venv .venv
    .venv\Scripts\pip install -r python\requirements.txt
    .venv\Scripts\python python\setup_game.py [--game "C:\Program Files (x86)\Steam\steamapps\common\Yomi 2"]

`setup_game.py` finds the game (or takes `--game`), points the build at its DLLs in place (`game.local.props`),
dumps the card data into `dumps/`, and, if the game's rules DLL is a build listed in `patches/supported.json`,
decompiles it into `decompiled/` and rebuilds the fast rules engine (`src/YomiRules`) and the Hard AI port
(`src/Yomi.Headless/FastAI`) from it with `python/ypatch.py`. The patches hold only this project's own lines;
every other line comes from your decompile, and they refuse to apply to a different one.

Then build:

    dotnet build src\Yomi.Headless -c Release -p:RulesSrc=true    (the fast engine; what training uses)
    dotnet build src\Yomi.Headless -c Release                     (against the game's own DLL)

If your game build isn't supported yet, setup says so and everything still works against the game's DLL and its
own AI, about a quarter slower. Every build of the fast engine can be checked against the game's DLL move by move
(`bash scripts/check.sh`, docs/checks.md).

## Never share generated files

`decompiled/`, `dumps/`, `game.local.props`, the rebuilt `src/YomiRules/*.cs` and
`src/Yomi.Headless/FastAI/{OpenerAI,ComboAI,ComboMoveAI}.cs`, anything under `bin/` or `data/`, and the remote
worker zips (which bundle the game's DLLs) are derived from your copy of the game. They are git-ignored; keep it
that way.

Setup also turns on a commit guard (`scripts/hooks/pre-commit`) that refuses those files even with `git add -f`,
any staged line holding a value from your git-ignored `scripts/local.env` (archive host, machine addresses) or your
git email, and `patches/` that no longer rebuild the engine sources on disk.

## Editing the fast engine or the AI port

`src/YomiRules/*.cs` and the three FastAI port files are git-ignored: edit them as usual, then run
`python python/ypatch.py refresh` and commit `patches/`. `ypatch check` (step 0 of `scripts/check.sh`, and the
commit guard) fails while they disagree.

## Docs

- `docs/headless.md`, `docs/full-game.md` - the headless engine and the full-game training setup.
- `docs/netbot.md` - playing against a trained network in the game client (offline modes only).
- `docs/api-map.md` - notes on the rules engine's API, in our own words.
- `docs/env-vars.md` - every environment switch, with its default.
- `docs/checks.md` - `bash scripts/check.sh`: the equivalence checks every change must pass before it is merged.
- `docs/design/` - dated design and research write-ups.
- `docs/research-log.md` - the reproducibility log. Every change to how networks are trained must add a dated
  entry there in the same commit; see its "How to add an entry".

## For maintainers: a new game build

On a game update, decompile the new DLL into `decompiled/`, port the engine changes, run `ypatch refresh`, and add
the DLL's sha256 to `patches/supported.json`. `ypatch stats` shows how much of the patches is our own text.

## License

The code in this repository is MIT licensed ([LICENSE](LICENSE)). That covers this project's own work only, not
Yomi 2 or anything generated from it.
