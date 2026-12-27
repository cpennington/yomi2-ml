# Checks: the merge gate

    bash scripts/check.sh            # about 2.5 min: every fast equivalence check; after the builds, four parts at the same time
    bash scripts/check.sh --smoke    # plus the league smoke test (about 10 more minutes, GPU)
    bash scripts/check.sh --quick    # fewer games in the engine and AI checks

Run it before merging anything into main; it exits 0 only if every check passed. Run `--smoke` too when the change
touches a file the league stages import (`python python/pinned.py` lists them): that is the test the supervisor
runs anyway before it pins new training code (docs/training-control.md), so running it first keeps a failing
change off main.

The script checks the code of the tree it lives in (so a worktree checks its own `src/` and `python/`), with data
and the Python environment from `YOMI_ROOT` (default: the tree itself if it has `data/`, else the main tree of the worktree).
Scratch output goes to a temporary folder (kept when something fails; the last line names it). Hubs it starts do not
listen for remote workers. The GPU checks are small (seconds of GPU time), so they can run while the league trains.

| check | what must hold | reference |
| --- | --- | --- |
| build | Yomi.Headless builds against the source rules engine (`-p:RulesSrc=true`) and against the game's own rules DLL | the game install (Directory.Build.props) |
| enginebench digests | per-game state hashes after every move are the same for both builds: 1,000 random games, 150 vs the engine's Hard AI, 150 vs our ported AI, 300 random games with undo | the game's DLL |
| aicheck | our ported Hard AI picks the engine's own move at every decision (both seats Hard AI, 200 games), in both builds | the engine's AIMove |
| encbench | FullEncoder's features equal FullEncoderRef's bit for bit (100 games) | FullEncoderRef |
| replaycheck | both builds reproduce the same transitions of the reference client replay, at least 102 of 108 (docs/replay-check.md) | a real client replay |
| ppo_update_check | the PPO update leaves bit-identical weights to the pre-refactor loop on every path the league uses | the old loop, kept in the script |
| nets_check | the hub's C# network gives the same logits and value as nets.Net (plain, move-feature head, adapters, both) | nets.Net |
| smoke (`--smoke`) | one league round at toy sizes (exploiters, both mains with adapters, oracle critic, hand guesser, EMA, head to head) finishes, on the tree's pinned files | — |

Other checks that exist but are not in the gate: the laptop's continuous engine checks (`-Role check`,
docs/remote-workers.md), `python/early_check.py` (an arm's early stop), `python/gns_check.py`, and
`python/mini_exploit_check.py` (the mini game).
