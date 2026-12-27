"""python/hub.py decode_rows: the sparse and the dense form agree with the bytes, the float16 values are NumPy's, and
nothing returned shares the buffer's memory (the hub writes over it on its next call)."""
import os, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
import numpy as np
import torch
import hub


def rows(n=300, nf=50, na=20):
    r = np.random.default_rng(3); nnz = r.integers(1, 12, n).astype("<i4"); tot = int(nnz.sum())
    col = np.concatenate([np.sort(r.choice(nf, k, replace=False)) for k in nnz]).astype("<u2")
    val = r.normal(size=tot).astype("<f4"); val[:6] = [1e9, -1e9, 65519.9, 1e-7, 6e-8, -0.0]   # past float16's range and below its normal numbers
    parts = [np.arange(n, dtype="<i8"), r.integers(0, 2, n).astype("<i4"), r.integers(0, na, n).astype("<i4"), r.normal(size=n).astype("<f4"),
             r.normal(size=n).astype("<f4"), nnz, col, val, r.integers(0, 256, (n, (na + 7) // 8)).astype("u1")]
    return n, nf, na, parts, struct.pack("<3i", n, nf, na) + b"".join(p.tobytes() for p in parts)


def test_every_array_is_the_buffers():
    n, nf, na, (key, actor, act, lp, v, nnz, col, val, mask), b = rows()
    with np.errstate(over="ignore"):
        half = val.astype(np.float16)
    out = hub.decode_rows(b, "cpu", False); ptr, c, x = out["fs"]
    assert np.array_equal(ptr.numpy(), np.concatenate([[0], np.cumsum(nnz)])) and c.dtype == torch.int32 and np.array_equal(c.numpy(), col)
    assert x.dtype == torch.float16 and np.array_equal(x.numpy().view("u2"), half.view("u2"))
    assert np.array_equal(out["m"].numpy(), np.unpackbits(mask, axis=1)[:, :na].astype(bool))
    for k, a in (("key", key), ("actor", actor), ("a", act), ("lp", lp), ("v", v)):
        assert np.array_equal(np.asarray(out[k]), a), k
    dense = np.zeros((n, nf), np.float16); dense[np.repeat(np.arange(n), nnz), col] = half
    assert np.array_equal(hub.decode_rows(b, "cpu")["f"].numpy(), dense)


def test_nothing_shares_the_buffer():
    *_, b = rows(); buf = bytearray(b)
    for dense in (False, True):
        buf[:] = b; out = hub.decode_rows(buf, "cpu", dense)
        flat = [t for v in out.values() for t in (v if isinstance(v, tuple) else (v,)) if hasattr(t, "shape")]
        before = [np.array(t) for t in flat]
        buf[12:] = bytes(len(buf) - 12)
        assert all(np.array_equal(x, np.array(t), equal_nan=True) for x, t in zip(before, flat))


def test_warnings_stay_shown_once():
    """Decoding leaves Python's list of shown warnings alone, and says nothing of the read-only buffer itself."""
    import warnings
    *_, b = rows()
    seen = []; show = warnings.showwarning; warnings.showwarning = lambda m, *a, **k: seen.append(str(m))
    try:
        for _ in range(3):
            hub.decode_rows(b, "cpu", False)
            warnings.warn("shown once")
    finally:
        warnings.showwarning = show
    assert seen == ["shown once"], seen


def test_rows_later():
    """A play call's rows, decoded later: the same dict, once, whatever the hub has written over its memory since; the buffer is used again."""
    *_, b = rows(); want = hub.decode_rows(b, "cpu", False)
    h = hub.Hub.__new__(hub.Hub); h.spare = []
    for _ in range(3):
        m = bytearray(b); later = hub.RowsLater(h._copy(m), "cpu", False, h.spare.append); m[:] = bytes(len(m))
        got = later()
        assert set(got) == set(want) and all(torch.equal(x, y) for x, y in zip(got["fs"], want["fs"]))
        assert all(np.array_equal(np.asarray(got[k]), np.asarray(want[k])) for k in want if k != "fs")
        assert len(h.spare) == 1
        try:
            later(); raise AssertionError("decoded twice")
        except RuntimeError:
            pass
    big = bytearray(b) * 4
    assert bytes(h._copy(big)[:len(big)]) == bytes(big)


def test_weights_ahead(tmp_path):
    """put_weights leaves the file of the call before alone, and gives every copy its own token (the hub loads a net again when it changes)."""
    h = hub.Hub.__new__(hub.Hub); h.version, h.dir = 0, str(tmp_path); net = torch.nn.Linear(3, 2)
    a = h.put_weights(net); first = open(a[0], "rb").read()
    with torch.no_grad():
        net.weight += 1
    b = h.put_weights(net); c = h.put_weights(net)
    assert a[0] != b[0] and c[0] == a[0] and len({a[1], b[1], c[1]}) == 3
    assert open(b[0], "rb").read() == open(c[0], "rb").read() != first


def test_rows_written_behind_the_reply(tmp_path):
    """hub.written: the reader waits for the flag after the rows, and a failed write is an error, not old rows."""
    import mmap, threading, time
    import hub
    f = open(tmp_path / "rows", "w+b"); f.write(b"\0" * 20); f.flush(); m = mmap.mmap(f.fileno(), 20)
    try:
        def later(): time.sleep(0.05); m[0:4] = b"rows"; m[16] = 1
        t = threading.Thread(target=later); t.start(); hub.written(m); t.join()
        assert m[0:4] == b"rows"
        m[16] = 2
        try: hub.written(m)
        except RuntimeError: pass
        else: raise AssertionError("a failed write must not pass")
        m[16] = 0
        try: hub.written(m, limit=0.02)
        except TimeoutError: pass
        else: raise AssertionError("rows that never come must not hang")
    finally:
        m.close(); f.close()
