# python/attic

Finished one-off analysis scripts, kept for reference. Nothing live (the league, queue jobs, the dashboard) uses them,
and they are not part of the league's pinned training code (the supervisor (python/yomi/supervisor.py) code_check copies only what the league
stages import). They find the live modules one level up, but some were written for the old pipe workers
(full_bridge.run / Worker) and may not run as they are any more.

| script | what it was for |
| --- | --- |
| balance_report.py | Character, gem and seat win rates from logged full-game data, per source, with 95% intervals. |
| batch_summary.py | Summarize batch runs: wins per seat, errors, unfinished games, game length. |
| belief_classes.py | How well does the hand guesser read *kinds* of cards (the way human players do)? On held-out games: cross-entropy of |
| full_eval.py | Grade a full-game checkpoint against the built-in Hard AI, with and without opener search. |
| full_imitate.py | Warm start: train the full-game network to copy Hard AI's moves (and predict the result) from |
| hindsight.py | Is ~75-77% vs Hard AI a ceiling set by the cards? Replay the same deals (same seeds: characters, gems, shuffles) |
| input_use.py | Does a network use its newer inputs? Three checks on a checkpoint: |
| meta_nash.py | Nash mixture of a population from the ladder's payoffs (PSRO's meta-solver): a symmetric zero-sum game where |
| mix_eval.py | Safe-exploitation test without training: play a blend of a steady net (no trend inputs) and a reader net, |
| search_eval.py | Does opener search make a net stronger in general, not just against Hard AI? The searching net plays Hard AI and |
| value_record.py | Record positions for a value network: play games between strong nets (and against Hard AI), keep every net |
| value_signals.py | How well do simple state signals (life, hand size, meter) predict who wins? Logistic fits on Hard vs Hard |
| value_train.py | Train a standalone value network on positions from value_record.py, and compare it on held-out games with |
