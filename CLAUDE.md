# Agent guidance

- Every change to the training procedure (trainer, recipe or flags, opponent pools/mix, islands or seeds, warm starts, net architecture, encoder inputs, engine game-flow caps, LR schedule, supervisor scheduling, net selection/publishing) must add a dated entry to `docs/research-log.md` in the same commit, following its "How to add an entry" section.
- See README.md for the merge gate (`bash scripts/check.sh`) and docs/ for everything else.
- When a queue experiment finishes, add a write-up `docs/results/YYYY-MM-DD-name.md` (template in docs/results/README.md: setup, a table of numbers, what it means). The dashboard's Experiments tab and the clean repo carry them.
