# Notice

Yomi 2 is a game by Sirlin Games. "Yomi" and the game's characters, card names and artwork belong to their owners.
This project is an unofficial fan research project: it is not affiliated with, endorsed by or supported by
Sirlin Games.

This repository contains no code, data or assets of Yomi 2: no game DLLs, no decompiled code, no card data, no
replays. It needs a copy of the game that you own. `python/setup_game.py` reads what the build needs from your own
install, on your own machine:

- the build references the game's DLLs where they are installed; they are never copied into the repository;
- the card data is dumped into `dumps/`;
- the fast rules engine and the Hard AI port are rebuilt from your own decompile of the game's rules DLL. The
  `.ypatch` files in `patches/` hold only this project's own changes: each rebuilt line is either copied from your
  decompile by file, line and character position, or written by this project.

Everything generated that way is derived from the game and is git-ignored. Do not commit, upload or share it.

The NetBot plugin and the drop-in bot are for offline play against the CPU only; they refuse online modes.
Character names and game identifiers appear in the code where it has to refer to them.

The MIT license in LICENSE covers this project's own work only.
