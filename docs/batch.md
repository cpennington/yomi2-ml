# Batch self-play runner

```
Yomi.Headless batch --games 100000 [--seed 1] [--procs 16] [--out data/<run>]
                    [--record none|obs|state] [--agent0 builtin|random] [--agent1 builtin|random]
                    [--c0 Grave --g0 Red --c1 ... --ai0 Hard --ai1 Hard]
Yomi.Headless batchdigest <dir>        # order-independent SHA-256 of a run
Yomi.Headless batchdiff <dirA> <dirB>  # first differing decision per game
```

Output goes to `data/` (git-ignored) as gzip'd JSON Lines shards `part-*.jsonl.gz`, one line per game:

```json
{"seed":17,"version":3203,
 "players":[{"character":"Grave","gem":"Red","agent":"builtin"},{"character":"Bigby","gem":"Green","agent":"builtin"}],
 "decisions":[{"p":0,"ph":"5","t":1,"legal":["play A1","play B0", "..."],"move":"play B0", "obs":{"...":"..."}}, "..."],
 "winner":1,"turns":14,"life0":0,"life1":31}
```

- `p`: the acting seat. `ph`: the phase id. `t`: the turn number.
- `legal`: `Actions.Legal`. `move`: the chosen move.
- `obs` (`--record obs`): the actor's masked observation (`docs/actions-observation.md`).
- `state` (`--record state`): the full `YRulesGame.Serialize()` instead.
- `error`: present only if the engine threw.

Without recording, a game is reproduced exactly from `(seed, setup, moves)`. Replay the moves
on `Match.Create(setup)`.

Seeds are `seed .. seed+games-1`. When characters and gems are not given, each seed picks them from
a hashed-seed RNG (`SetupFor`), so a run's content is fully determined by its arguments.

## Parallelism: processes, not threads

The rules DLL keeps static scratch buffers that the AI writes during a move:
- `YPhase_Injunction.valueForRank_cached` (Bigby)
- `YPlayer.dataAndBottomData_cached` (card + Quince bottom move; written for every character)
- `YPhase_Gimme_A_Jackpot.possibleTypes` (Lum)

Games on several threads of one process therefore race. In a 1,000-game test on 16 threads, one
game (Gloria vs Bigby) diverged at a main-phase decision. So `batch` runs one game at a time in
each of `--procs` worker processes (default: logical core count), each over a contiguous seed range.
`--threads N` (in-process) is kept only for measurement and is not deterministic.

The client itself runs the AI on a `Task.Run` thread while the UI thread also calls into the rules.
These static buffers may therefore also explain some replay differences (`docs/replay-check.md`).

## Throughput (2026-12-03, Ryzen 7 5800XT, 8 cores / 16 threads, 2,000 games)

| Agents | Recording | Processes | Games/s | Decisions/s | Output |
|---|---|---|---|---|---|
| Hard vs Hard | none | 1 | 48.8 | 5,692 | 3.5 MB |
| Hard vs Hard | none | 4 | 110.6 | 12,900 | 3.5 MB |
| Hard vs Hard | none | 8 | 152.7 | 17,813 | 3.5 MB |
| Hard vs Hard | none | 16 | **176.0** | 20,535 | 3.5 MB |
| Hard vs Hard | obs | 16 | 153.9 | 17,962 | 30.4 MB |
| Hard vs Hard | state | 16 | 158.0 | 18,436 | 22.2 MB |
| random vs random | none | 16 | 913.0 | 128,686 | 4.1 MB |

The `batchdigest` values for 1, 4, 8 and 16 processes are identical. That is about 630k Hard-vs-Hard
games per hour on this PC, or about 15 KB per game with observations.
