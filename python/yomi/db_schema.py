"""The tables of the run database (python/yomi/db.py). connect() creates the missing ones; a column that came later goes at the end of its table here and
into ADDED_COLUMNS, for the databases that have the table without it."""

STAGES = """
-- one training or exploiter stage or experiment arm; dir is its folder under data/full
CREATE TABLE IF NOT EXISTS stages(
  id INTEGER PRIMARY KEY, dir TEXT UNIQUE, island TEXT, round INTEGER, pop TEXT, role TEXT, name TEXT, config TEXT, game TEXT,
  t_start REAL, t_first REAL, t_last REAL, rows INTEGER DEFAULT 0, last_step INTEGER, status TEXT);
CREATE INDEX IF NOT EXISTS stages_island ON stages(island, round, pop, role);

-- a stage's logged rows, one per step: the common columns
CREATE TABLE IF NOT EXISTS iters(
  stage_id INTEGER, step INTEGER, t REAL, seconds REAL, games INTEGER, decisions INTEGER, kl REAL, entropy REAL, p0_win REAL,
  belief_gain REAL, vs_hard REAL, vs_target REAL, field_mean REAL, field_min REAL, field_worst TEXT, eval_games INTEGER, extra TEXT,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
-- 2026-12-18: the keys nearly every row has
CREATE TABLE IF NOT EXISTS iter_run(
  stage_id INTEGER, step INTEGER, t REAL, play_seconds REAL, decisions_per_s REAL, draws REAL, wait_seconds REAL, update_seconds REAL,
  league_hard_share REAL, league_wr_hard REAL,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
-- the other keys of a row, one each (vs_<opponent>, dormant_l0, holdout_nll, ...)
CREATE TABLE IF NOT EXISTS iter_extra(
  stage_id INTEGER, step INTEGER, t REAL, key TEXT, value,
  PRIMARY KEY(stage_id, step, t, key)) WITHOUT ROWID;
-- the hub's profile of a row's play call (seconds and counts), for the hub speed work
CREATE TABLE IF NOT EXISTS hub_calls(
  stage_id INTEGER, step INTEGER, t REAL, total REAL, nets REAL, setup REAL, loop REAL, write REAL, wait REAL, gpu REAL, cpu REAL,
  build REAL, fill REAL, up REAL, netq REAL, post REAL, batches REAL, decisions REAL, worker_cpu REAL, hub_cpu REAL, local REAL,
  remote REAL, remote_games REAL, backups REAL, backup_wins REAL, aborted REAL, remote_dropped REAL, remote_pool REAL, gpu_timed REAL,
  gpu_in_ms REAL, gpu_run_ms REAL, gpu_wall_ms REAL,
  PRIMARY KEY(stage_id, step, t)) WITHOUT ROWID;
-- the row's league dict as logged: games, wins and the running win rate against each opponent
CREATE TABLE IF NOT EXISTS league_opp(
  stage_id INTEGER, step INTEGER, t REAL, opp TEXT, games INTEGER, wins INTEGER, rate REAL,
  PRIMARY KEY(stage_id, step, t, opp)) WITHOUT ROWID;
-- per step: games and wins against each league opponent
CREATE TABLE IF NOT EXISTS league_play(
  stage_id INTEGER, step INTEGER, opp TEXT, games INTEGER, wins INTEGER,
  PRIMARY KEY(stage_id, step, opp)) WITHOUT ROWID;

-- a stage's game mix summed over its steps; counted_to = the metrics.jsonl byte offset it covers. A row here means that the stage is stored in the table format
CREATE TABLE IF NOT EXISTS stage_totals(
  stage_id INTEGER PRIMARY KEY, games INTEGER, turns INTEGER, decisions INTEGER, errors INTEGER, unfinished INTEGER, counted_to INTEGER);
-- kind: gems, agents (a = count), chargems, chargemopp (seats, wins, decisive), gempairs (games, wins 0, wins 1, draws)
CREATE TABLE IF NOT EXISTS stage_tally(
  stage_id INTEGER, kind TEXT, key TEXT, a REAL, b REAL, c REAL, d REAL,
  PRIMARY KEY(stage_id, kind, key)) WITHOUT ROWID;
-- character a against b, summed over the stage. label: 'all' = the games.matchups of every row; the others are from matchups_by (since 2026-12-11)
CREATE TABLE IF NOT EXISTS stage_matchups(
  stage_id INTEGER, label TEXT, a TEXT, b TEXT, n INTEGER, wins_a INTEGER, wins_b INTEGER, draws INTEGER,
  PRIMARY KEY(stage_id, label, a, b)) WITHOUT ROWID;
-- 2026-12-18: self-play ("net vs net") games by both characters and both gems, summed over the stage
CREATE TABLE IF NOT EXISTS stage_pairs(
  stage_id INTEGER, c0 TEXT, g0 TEXT, c1 TEXT, g1 TEXT, n INTEGER, wins0 INTEGER, wins1 INTEGER, draws INTEGER,
  PRIMARY KEY(stage_id, c0, g0, c1, g1)) WITHOUT ROWID;

-- the format before 2026-12-18, JSON in columns (with iters.extra); db.to_tables moves a stage out of it
CREATE TABLE IF NOT EXISTS stage_curve(stage_id INTEGER PRIMARY KEY, games_json TEXT, counted_to INTEGER);
CREATE TABLE IF NOT EXISTS iter_league(stage_id INTEGER, t REAL, league TEXT, PRIMARY KEY(stage_id, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS iter_hub(stage_id INTEGER, step INTEGER, prof TEXT, PRIMARY KEY(stage_id, step)) WITHOUT ROWID;
"""

ISLANDS = """
-- an island's own summary rows: one per round and key
CREATE TABLE IF NOT EXISTS round_stats(island TEXT, round INTEGER, t REAL, key TEXT, value REAL, text TEXT);
CREATE INDEX IF NOT EXISTS round_stats_i ON round_stats(island, round, key);
-- per island: beta > 0 draws league opponents by skill with the dealt character and gem (python/charskill.py; default off); blocks = characters drawn per iteration (0 = all)
CREATE TABLE IF NOT EXISTS char_opps(island TEXT PRIMARY KEY, beta REAL, blocks INTEGER);
-- cross-island guests: sent at round % 3 == 0 and kept in the island's pool for every later round (registry.guests)
CREATE TABLE IF NOT EXISTS guests(island TEXT, round INTEGER, path TEXT, PRIMARY KEY(island, round, path));
-- islands hidden from the dashboard (python -m yomi archive); data and nets stay
CREATE TABLE IF NOT EXISTS archived(island TEXT PRIMARY KEY, t REAL);
"""

NETS = """
-- every .pt in a stage folder. kind: best, best-raw, last, ema, iter, ...; state: present, missing, archived (moved to the host in archive)
CREATE TABLE IF NOT EXISTS nets(
  path TEXT PRIMARY KEY, island TEXT, round INTEGER, pop TEXT, role TEXT, kind TEXT, bytes INTEGER, mtime REAL, has_belief INTEGER,
  state TEXT, archive TEXT);
CREATE INDEX IF NOT EXISTS nets_i ON nets(island, round, pop, role, kind);
-- near-duplicate mains (python/yomi/thin.py)
CREATE TABLE IF NOT EXISTS thinned(path TEXT PRIMARY KEY, island TEXT, round INTEGER, twin TEXT, dist REAL, t REAL);
-- per island: 1 = pool_for leaves the thinned nets out (default off)
CREATE TABLE IF NOT EXISTS pool_thin(island TEXT PRIMARY KEY, on_ INTEGER);
-- thinned nets that a cross-play check found different: never thinned again
CREATE TABLE IF NOT EXISTS thin_keep(path TEXT PRIMARY KEY, t REAL);
"""

PANEL = """
-- held-out panel rows, and each row's win rate per opponent
CREATE TABLE IF NOT EXISTS panel(
  id INTEGER PRIMARY KEY, line INTEGER UNIQUE, t REAL, tag TEXT, name TEXT, path TEXT, engine TEXT, arm TEXT, variant TEXT, raw TEXT,
  panel_mean REAL, held_out_mean REAL, worst TEXT, hard REAL);
CREATE INDEX IF NOT EXISTS panel_tag ON panel(tag, name);
CREATE INDEX IF NOT EXISTS panel_arm ON panel(arm, variant);
CREATE TABLE IF NOT EXISTS panel_opp(panel_id INTEGER, opp TEXT, win REAL, PRIMARY KEY(panel_id, opp)) WITHOUT ROWID;
-- sealed panel members (python/panel_members.py): strong nets that no pool contains; retired = unsealed, may join pools again
CREATE TABLE IF NOT EXISTS panel_sealed(name TEXT PRIMARY KEY, path TEXT, since REAL, retired REAL, note TEXT);
-- panel generations: a new one whenever the sealed set changes; line = the newest panel row then
CREATE TABLE IF NOT EXISTS panel_gen(gen INTEGER PRIMARY KEY, t REAL, members TEXT, note TEXT, line INTEGER);
"""

EXPLOITERS = """
-- each island round's exploiter result (the log line "round N: exploiter vs <pop> best X")
CREATE TABLE IF NOT EXISTS exploit_results(island TEXT, round INTEGER, pop TEXT, best REAL, PRIMARY KEY(island, round, pop)) WITHOUT ROWID;
-- an exploiter that trains across rounds (key: dir/reader-exploiter, dir/league-exploiter1, xexp/e1); was a .state file
CREATE TABLE IF NOT EXISTS exploit_state(
  key TEXT PRIMARY KEY, cont TEXT, chunks INTEGER, iters INTEGER, gen INTEGER, since INTEGER, snap REAL, win_rate REAL, round INTEGER, t REAL);
-- its win rates this run (scope '' = the run's own measure, else one target island)
CREATE TABLE IF NOT EXISTS exploit_hist(key TEXT, scope TEXT, ix INTEGER, win_rate REAL, PRIMARY KEY(key, scope, ix));
-- the win rate of the last snapshot (scope '' or a target island)
CREATE TABLE IF NOT EXISTS exploit_snap(key TEXT, scope TEXT, win_rate REAL, PRIMARY KEY(key, scope));
-- a shared exploiter's current target set
CREATE TABLE IF NOT EXISTS exploit_target(key TEXT, ix INTEGER, island TEXT, PRIMARY KEY(key, ix));
-- the islands that a shared exploiter's snapshot joined (registry.pool_for)
CREATE TABLE IF NOT EXISTS snapshot_targets(stage TEXT, island TEXT, PRIMARY KEY(stage, island));
-- python/shared_exploiter.py: one row per chunk of a shared exploiter (status: running, training, snapshot, dropped)
CREATE TABLE IF NOT EXISTS shared_exploit(
  k INTEGER, gen INTEGER, chunk INTEGER, t REAL, stage TEXT, targets TEXT, iters INTEGER, status TEXT, win_rate REAL, per_target TEXT,
  PRIMARY KEY(k, gen, chunk));
"""

JOBS = """
-- the experiment queue (data/full/queue and its done and hold folders); meta = the job script's facts (comment, arms, progress log, ...), JSON
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, state TEXT, file TEXT, description TEXT, expect TEXT, owner TEXT, result TEXT, mtime REAL, meta TEXT);
-- python/progress.py writes here: {done, total, unit, stage, started, updated, finished}
CREATE TABLE IF NOT EXISTS job_progress(job_id TEXT PRIMARY KEY, t REAL, body TEXT);
-- the supervisor streams a queue job's output here: JSON list of its last 200 lines
CREATE TABLE IF NOT EXISTS job_log(job_id TEXT PRIMARY KEY, t REAL, body TEXT);
-- the entries of docs/research-log.md and the write-ups in docs/results, with the queue jobs they name: the dashboard's experiment history
CREATE TABLE IF NOT EXISTS experiments(day TEXT, title TEXT, tags TEXT, body TEXT, jobs TEXT, PRIMARY KEY(day, title));
-- small results that other tools write and read (ladders, mixtures): JSON
CREATE TABLE IF NOT EXISTS blobs(name TEXT PRIMARY KEY, t REAL, body TEXT);
-- the byte offset up to which each jsonl file has been imported
CREATE TABLE IF NOT EXISTS import_state(path TEXT PRIMARY KEY, offset INTEGER, size INTEGER);
"""

SCHEMA = STAGES + ISLANDS + NETS + PANEL + EXPLOITERS + JOBS

ADDED_COLUMNS = (("nets", "archive", "TEXT"), ("jobs", "meta", "TEXT"), ("char_opps", "blocks", "INTEGER"), ("panel", "raw", "TEXT"))

# the tables that hold a stage's rows, by stage_id
STAGE_TABLES = ("iters", "stage_matchups", "stage_pairs", "league_play", "iter_league", "stage_curve", "iter_run", "iter_extra", "hub_calls", "league_opp",
                "stage_totals", "stage_tally")
