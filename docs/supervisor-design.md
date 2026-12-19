# Supervisor design notes (from the header of the retired scripts/league.sh, 2026-12-18)

The bash supervisor was replaced by python/yomi/supervisor.py (`python -m yomi supervise`); its header is kept here because it records the design and its history.

```
The league supervisor: island leagues, one round at a time in turn, forever, until data/full/STOP exists.
Start, stop and pause it with python/trainctl.py (or the dashboard's controls), not by hand.

  bash scripts/league.sh            # normally started by: python python/trainctl.py start

Islands (each a two-population league: steady + reader, with exploiters):
  A  data/full/twopop2   the main line (rounds 27+), reader anchored to steady
  B  data/full/islandB   seeded from sp6 (early self-play lineage), reader not anchored
  C  data/full/islandC   seeded from the vs-Hard specialist (exp/vshard), reader anchored
Migration: every island's training pool also holds the other islands' mains, so each has to beat styles it did not
make. B and C start once the round-30 hook (the Gwen test) has run; until then only A trains.
Pools (python/registry.py pool_for) hold the island's own earlier mains and exploiters too. Until 2026-12-09 a `seq -w`
padding bug left them out of B's and C's rounds 2-5; fixed from each island's round 6 (A, at 27+, was never affected).
After each round both mains play the held-out panel (python/panel.py -> data/full/panel.jsonl): opponents no island
trains against, the measure of general strength. A ladder runs after A's rounds 30, 34, ...
Test queue: experiments come first (from 2026-12-07): before every island round the supervisor runs ALL queued jobs, oldest first; islands train only while the queue is empty. (It used to be one job per turn of the islands.) The oldest job in data/full/queue/*.sh runs (one per turn), then
moves to queue/done/. Jobs are usually fixed-budget A/B arms (scripts/arm.sh); output goes to queue/<job>.log. A job
cut off by a stop runs again at the next start (finished arms are reused).
The supervisor restarts itself at the next round boundary when this file changes, so edits take effect without a stop.
Each round resumes where the island's last finished one left off (the first round without r<N>-reader-main/last.pt);
a stage that was cut off restarts from scratch, finished stages are reused.
Stopping: a stage runs at least 300 iterations, then stops after 20 evals (200 iterations) without a new best
(was 6 evals and no minimum until 2026-12-07; mains cap at 1000, exploiters at 400).
Recipe: Hard AI in 10% of main-stage games (from round 28; was 34%), breakpoint inputs (reader only; steady is limited to the original 1,413 inputs), oracle critic and joint
hand guesser in every stage. Hooks: once A's round N is finished, data/full/hooks/after-r<N>.sh runs before the next
round (then it is renamed .done; if stopped during it, it runs again at the next start). Disk guard: below 20 GB free
it deletes per-eval checkpoints and hub caches; below 10 GB it stops.
```
