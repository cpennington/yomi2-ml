# Python bridge

The bridge has three parts:
- `Yomi.Headless serve` is a JSON-lines worker on stdin/stdout. The protocol is documented at the
  top of `src/Yomi.Headless/Worker.cs`.
- `python/yomi2_env.py` is a gym-style wrapper with `reset`, `step`, `legal_actions`,
  `observation`, `state` and `close`. It uses the standard library only.
- `python/example_random.py` runs a random agent against the built-in Hard AI.

## Quickstart (Windows, PowerShell)

```powershell
winget install Python.Python.3.14                   # once
py -3.14 -m venv .venv                              # in the repo folder (.venv is git-ignored)
.\.venv\Scripts\Activate.ps1
dotnet build src\Yomi.Headless -c Release
python python\example_random.py --games 100         # random agent vs the built-in Hard AI
```

```python
import sys; sys.path.insert(0, "python")
from yomi2_env import YomiEnv
with YomiEnv(me=0, opponent="builtin") as env:
    obs, info = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(info["legal"][0])
```

## Semantics

- `YomiEnv(me=0, opponent="builtin")`: you play seat `me`. The worker plays the other seat's
  decisions automatically, so after `reset` and after every `step` it is your turn, or the game has
  ended.
  - Mistress Command: when you control the opponent's choices, those decisions are yours too.
- `opponent="none"`: you drive both seats. `info["actor"]` names the player to act, and the
  observation is that player's masked view.
- Actions are move strings from `info["legal"]`. An illegal move raises `YomiError`, and the state is
  unchanged.
- `reward` is +1 or -1 for `me` at the end of the game, and 0 otherwise.
- `obs` is `Observation.For(game, actor)`: it hides the opponent's hand, the deck order, and the
  face-down table (`docs/actions-observation.md`). `state()` returns the full unmasked engine state,
  for debugging only.
- Character, gem and AI difficulty can be set per env or per `reset`. Use `c0`, `g0`, `c1`, `g1`,
  `ai0` and `ai1` with the engine's enum names, e.g. `c1="Grave", g1="Red", ai1="Hard"`. Any of these
  left out is derived from the seed.

## Status (2026-12-03, Python 3.14.10, venv at .venv)

- `example_random.py --games 100`: a random seat 0 vs the built-in Hard AI. 5,134 steps, 0 errors.
  The random agent won 11/100. Throughput was 1,302 steps/s through the bridge, single worker, with the
  opponent's AI moves included in each step.
- Two-seat mode (`opponent="none"`): 50 random-vs-random games, 6,717 steps, 0 errors.
  Wins were P0 29 / P1 21. The observation was always the actor's, and illegal moves raised `YomiError`.

For bulk data, use `batch` (`docs/batch.md`) rather than the bridge.