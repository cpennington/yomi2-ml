"""Resource-ledger rows from training games (2026-12-21, Cale: refine the ledger fit from the games training plays anyway).

After each iteration's update the trainer (full_stream.py) hands its rows here: per game and seat (row key, actor) a combat boundary is the
seat's first decision and every decision whose newest history slot differs from the one before (as combat_credit_analyse.segments). A
sample of the boundaries of decided games (YOMI_LEDGER_RATE, default 0.006; 0 turns it off) goes into yomi.db's ledger_rows table: the 24
ledger quantities (ledger_fit.quantities, float32 blob), both characters, late game (either player reshuffled or at 30 life or less), and whether
that seat won. Rows older than KEEP_DAYS are deleted. python/ledger_cond.py --db refits from the newest rows (the supervisor runs it after
each island round).
"""
import os
import random
import sqlite3
import time
import numpy as np

NR, OFF_ZONES, NC = 57, 76, 22
MY_HAND, OPP_REVEALED = OFF_ZONES, OFF_ZONES + 8 * NR
OFF_HIST, SLOT = 1527, 117
OFF_UNSEEN_PROPS = OFF_HIST + 6 * SLOT + 3 * 46 + 32   # card-property block of the opponent's unseen cards (hand, deck, face-down): dodge, low, high, full block counts (x0.25)
KEEP_DAYS = 1   # a day is ~7M rows, ~1 GB; the refit reads the newest 600k (about 2 hours)
RATE = float(os.environ.get("YOMI_LEDGER_RATE", "0.006"))   # (0.0015 until 2026-12-21's second change: ~74k rows an hour) ~300k rows an hour
SCHEMA = """CREATE TABLE IF NOT EXISTS ledger_rows(t REAL, stage TEXT, step INTEGER, mc INTEGER, oc INTEGER, late INTEGER, won INTEGER, q BLOB);
CREATE INDEX IF NOT EXISTS ledger_rows_t ON ledger_rows(t);"""
# columns read from each row: the two character one-hots and per-player counts, my hand, the opponent's revealed cards, the newest history slot
OFF_PROPS = OFF_HIST + 6 * SLOT   # card-property groups (46 columns each): my hand, my deck, their revealed cards, their unseen cards; attack speeds 0-15, then throw speeds
REVERSAL = [11, 12, 13, 14, 15, 16 + 11, 16 + 12, 16 + 13, 16 + 14, 16 + 15]   # attacks and throws above speed 10 (Cale, 2026-12-21: a reversal is anything over speed 10)
COLS = np.r_[0:OFF_ZONES, MY_HAND:MY_HAND + NR, OPP_REVEALED:OPP_REVEALED + NR, OFF_HIST:OFF_HIST + SLOT, OFF_UNSEEN_PROPS:OFF_UNSEEN_PROPS + 4,
             [OFF_PROPS + j for j in REVERSAL], [OFF_PROPS + 3 * 46 + j for j in REVERSAL], OFF_PROPS + 32:OFF_PROPS + 36,
             OFF_PROPS:OFF_PROPS + 11, OFF_PROPS + 16:OFF_PROPS + 27, OFF_PROPS + 138:OFF_PROPS + 149, OFF_PROPS + 154:OFF_PROPS + 165]   # the last 44: attacks and throws of speed 0 to 10 in my hand, and among their unseen cards
NQ = 40   # quantities per row (24, then 28 from 2026-12-21 14:50 UTC, 34 from 17:20 UTC, 40 from 2026-12-22; load() skips rows of another length)
_db, _calls, _thread = None, 0, None   # _thread: the writer of record(later=True)


def quantities(x):
    """x: rows of the COLS columns -> (n, 40) float32: ledger_fit.quantities's 24, then the opponent's unseen dodges, low, high and full blocks,
    their unseen reversals and my reversals in hand (attacks and throws above speed 10), my hand's dodges, low, high and full blocks by card type
    (Entangling Vines and the like count as full blocks there, which the rank counts miss)
    Last (2026-12-22, Cale: card types): attacks of speed 0 to 5, attacks of speed 6 to 10 and throws up to speed 10 (the reversals are the faster ones) in my hand, then the same among their unseen cards.
    (2026-12-21, Cale: a knockdown is worth more when the opponent is likely short of blocks and reversals)."""
    c = lambda i: x[:, i]
    hand = lambda rk: x[:, OFF_ZONES + rk] * 4
    rev = lambda rk: x[:, OFF_ZONES + NR + rk] * 4
    return np.stack([(c(56) - c(66)) * 100, c(56) * 100, c(62) * 10, c(72) * 10, c(57) * 10, c(67) * 10, c(58), c(68), c(59), c(69), c(60), c(70),
                     c(63) * 40, c(73) * 40, c(61) * 3, c(71) * 3, hand(9), hand(10), hand(11), hand(12), hand(8), hand(24),
                     rev(9) + rev(10) + rev(11), rev(12)] + [x[:, OFF_ZONES + 2 * NR + SLOT + j] * 4 for j in range(4)]
                    + [x[:, OFF_ZONES + 2 * NR + SLOT + 14:OFF_ZONES + 2 * NR + SLOT + 24].sum(1) * 4,   # their unseen reversals
                       x[:, OFF_ZONES + 2 * NR + SLOT + 4:OFF_ZONES + 2 * NR + SLOT + 14].sum(1) * 4]   # my reversals in hand
                    + [x[:, OFF_ZONES + 2 * NR + SLOT + 24 + j] * 4 for j in range(4)]
                    + [x[:, OFF_ZONES + 2 * NR + SLOT + 28 + a:OFF_ZONES + 2 * NR + SLOT + 28 + b].sum(1) * 4 for a, b in ((0, 6), (6, 11), (11, 22), (22, 28), (28, 33), (33, 44))], 1).astype(np.float32)   # my hand's dodges, low, high, full blocks by card type


def sampled(key, actor, winner, rate, rng):
    """(rows, the row before each of the same seat, or -1) of a sample, at `rate`, of all rows of decided games. A row that turns out to be no boundary is dropped later, so
    every boundary has the same chance as if all were looked for first; only these rows' inputs are needed (2026-12-30, speed: all rows' took some 0.2 s an iteration)."""
    key, actor = np.asarray(key).astype(np.int64), np.asarray(actor).astype(np.int64)
    seat = key * 4 + actor; order = np.argsort(seat, kind="stable")   # play order within each seat of each game
    at = np.flatnonzero(rng.random(len(order)) < rate); i = order[at]
    before = np.where((at > 0) & (seat[order[at - 1]] == seat[i]), order[at - 1], -1)
    keep = (winner[i] == 0) | (winner[i] == 1)
    return i[keep], before[keep]


def record(stage, step, key, actor, winner, fs, nf, densify, dev, rate=None, later=False):
    """Samples this iteration's boundaries into ledger_rows; returns how many were written. Never raises (a failure only skips the rows).
    later: the rows are worked out and written on a thread of their own, so that a trainer does not wait for the disk (2026-12-30, speed); returns None then. The process ends after the last write."""
    rate = RATE if rate is None else rate
    if rate <= 0 or len(key) == 0:
        return 0
    try:
        import torch
        idx, before = sampled(key, actor, winner, rate, np.random.default_rng(int(step) * 7919 + random.randrange(1 << 30)))
        if len(idx) == 0:
            return 0
        x = densify(fs, torch.as_tensor(np.concatenate([idx, np.maximum(before, 0)]), device=dev), nf)[:, torch.as_tensor(COLS, device=dev)].cpu().numpy()
        if later:
            _writer().submit(_write, x, idx, before, stage, step, actor, winner); return None
        return _write(x, idx, before, stage, step, actor, winner)
    except Exception as e:
        print(f"ledger_log: skipped ({e!r})", flush=True)
        return 0


def _writer():
    global _thread
    if _thread is None:
        from concurrent.futures import ThreadPoolExecutor
        _thread = ThreadPoolExecutor(1, "ledger")
    return _thread


def finish():
    """Waits until the rows given so far are stored."""
    global _thread
    if _thread is not None: _thread.shutdown(wait=True); _thread = None


def _write(x, idx, before, stage, step, actor, winner):
    global _calls
    try:
        xs, prev = x[:len(idx)], x[len(idx):]; hist = slice(OFF_ZONES + 2 * NR, OFF_ZONES + 2 * NR + SLOT)
        edge = (before < 0) | (np.abs(xs[:, hist] - prev[:, hist]).sum(1) > 0); idx, xs = idx[edge], xs[edge]
        if len(idx) == 0:
            return 0
        q = quantities(xs)
        mc = xs[:, :NC].argmax(1); oc = xs[:, NC:2 * NC].argmax(1)
        late = ((q[:, 14] + q[:, 15]) > 0) | (np.minimum(xs[:, 56], xs[:, 66]) * 100 <= 30)
        won = winner[idx] == np.asarray(actor)[idx]
        db = _connect(); t = time.time()
        db.executemany("INSERT INTO ledger_rows VALUES(?,?,?,?,?,?,?,?)",
                       [(t, stage, int(step), int(mc[i]), int(oc[i]), int(late[i]), int(won[i]), q[i].tobytes()) for i in range(len(idx))])
        _calls += 1
        if _calls % 200 == 1:
            db.execute("DELETE FROM ledger_rows WHERE t < ?", (t - KEEP_DAYS * 86400,))
        db.commit()
        return len(idx)
    except Exception as e:
        print(f"ledger_log: skipped ({e!r})", flush=True)
        return 0


def _connect():
    global _db
    if _db is None:
        from yomi.db import DB
        _db = sqlite3.connect(DB, timeout=30, check_same_thread=False)   # one thread at a time: a trainer always writes later, the others never
        _db.execute("PRAGMA journal_mode=WAL"); _db.execute("PRAGMA busy_timeout=30000")
        _db.executescript(SCHEMA)
    return _db


def load(limit=600_000, db_path=None):
    """The newest rows: (quantities (n, 24), my char, their char, late, won, stage+step game groups)."""
    from yomi.db import DB
    db = sqlite3.connect(f"file:{db_path or DB}?mode=ro", uri=True, timeout=30)
    try:
        rows = db.execute("SELECT stage, step, mc, oc, late, won, q FROM ledger_rows WHERE length(q)=? ORDER BY t DESC LIMIT ?", (4 * NQ, int(limit))).fetchall()
    except sqlite3.OperationalError:   # no rows logged yet (the table is made by the first record())
        rows = []
    db.close()
    if not rows:
        return None
    Q = np.frombuffer(b"".join(r[6] for r in rows), np.float32).reshape(len(rows), -1)
    return Q, np.array([r[2] for r in rows]), np.array([r[3] for r in rows]), np.array([r[4] for r in rows], np.float32), \
        np.array([r[5] for r in rows], np.float32), np.array([f"{r[0]}:{r[1]}" for r in rows])
