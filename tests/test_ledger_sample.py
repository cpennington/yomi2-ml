"""python/ledger_log.py looks at the sampled rows only, and still finds what looking at every row finds."""
import sqlite3

import numpy as np
import torch

import ledger_log as L
from hub import densify


def boundaries(key, actor, hist):
    """Every boundary, the long way: per (key, actor) its first row and each row whose history slot differs from that seat's previous row."""
    order = np.lexsort((np.arange(len(key)), actor, key)); k, a, h = key[order], actor[order], hist[order]
    first = np.ones(len(order), bool); first[1:] = (k[1:] != k[:-1]) | (a[1:] != a[:-1])
    changed = np.zeros(len(order), bool); changed[1:] = np.abs(h[1:] - h[:-1]).sum(1) > 0
    return order[first | changed]


def rows(n=3000, games=40, nf=2795):
    """Decisions of games mixed among each other, as the hub returns them; the newest history slot changes now and then."""
    r = np.random.default_rng(3); key = r.integers(0, games, n); actor = r.integers(0, 2, n); winner = r.integers(-1, 2, games)[key]
    x = np.where(r.random((n, nf)) < .05, r.integers(1, 9, (n, nf)) / 4, 0).astype(np.float32); hist = slice(L.OFF_HIST, L.OFF_HIST + L.SLOT)
    slots = np.where(r.random((n // 3, L.SLOT)) < .1, 1, 0); seen = {}
    for i, s in enumerate(zip(key, actor)):
        seen[s] = seen.get(s, r.integers(len(slots))) if r.random() < .7 else r.integers(len(slots)); x[i, hist] = slots[seen[s]]
    at = [np.flatnonzero(v) for v in x]; ptr = np.r_[0, np.cumsum([len(c) for c in at])]
    return key, actor, winner, x, (torch.as_tensor(ptr), torch.as_tensor(np.concatenate(at)).int(), torch.as_tensor(np.concatenate([v[c] for v, c in zip(x, at)])).half())


def test_the_sample_finds_the_same_boundaries():
    key, actor, winner, x, fs = rows(); old = L._db, L._calls; L._db = sqlite3.connect(":memory:"); L._db.executescript(L.SCHEMA); L._calls = 1
    try:
        want = boundaries(key, actor, x[:, L.OFF_HIST:L.OFF_HIST + L.SLOT]); want = want[winner[want] >= 0]; assert 500 < len(want) < 2500
        assert L.record("s", 7, key, actor, winner, fs, x.shape[1], densify, torch.device("cpu"), rate=1.0) == len(want)
        row = lambda i: (L.quantities(x[i:i + 1][:, L.COLS]).tobytes(), int(x[i, :L.NC].argmax()), int(x[i, L.NC:2 * L.NC].argmax()), int(winner[i] == actor[i]))
        got = L._db.execute("SELECT q, mc, oc, won FROM ledger_rows").fetchall(); assert sorted(got) == sorted(map(row, want))
        assert L.record("s", 7, key, actor, winner, fs, x.shape[1], densify, torch.device("cpu"), rate=0.0) == 0
        n = [L.record("s", k, key, actor, winner, fs, x.shape[1], densify, torch.device("cpu"), rate=0.05) for k in range(200)]
        assert abs(np.mean(n) / (0.05 * len(want)) - 1) < 0.1, "each boundary with the same chance"
    finally:
        L._db, L._calls = old


def test_written_later_the_rows_are_the_same():
    """record(later=True) hands the rows to a thread; once it is done they are the ones written at once, in order."""
    key, actor, winner, x, fs = rows(); old = L._db, L._calls, L._thread; kept = []
    try:
        for later in (False, True):
            L._db = sqlite3.connect(":memory:", check_same_thread=False); L._db.executescript(L.SCHEMA); L._calls, L._thread = 1, None
            for step in range(3):
                n = L.record("s", step, key, actor, winner, fs, x.shape[1], densify, torch.device("cpu"), rate=1.0, later=later); assert (n is None) == later
            if later:
                L._thread.shutdown(wait=True)
            kept.append([r[1:] for r in L._db.execute("SELECT * FROM ledger_rows ORDER BY rowid")])   # without the time
        assert len(kept[0]) > 1500 and kept[0] == kept[1]
    finally:
        L._db, L._calls, L._thread = old
