"""full_stream.RowsAhead on a GPU (2026-12-30): rows decoded on a stream of their own are the ones decode_rows gives, also when their memory is used again while the default stream still reads them, and
they are ready while the default stream is busy. Prints both times and "SAME"; needs a GPU, takes a few seconds."""
import os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import struct
import numpy as np
import torch
import hub
from full_stream import RowsAhead


def rows(seed, n=60_000, nf=2795, na=200):
    r = np.random.default_rng(seed); nnz = r.integers(100, 220, n).astype("<i4"); tot = int(nnz.sum())
    parts = [np.arange(n, dtype="<i8"), r.integers(0, 2, n).astype("<i4"), r.integers(0, na, n).astype("<i4"), r.normal(size=n).astype("<f4"), r.normal(size=n).astype("<f4"), nnz,
             r.integers(0, nf, tot).astype("<u2"), r.normal(size=tot).astype("<f4"), r.integers(0, 256, (n, (na + 7) // 8)).astype("u1")]
    return struct.pack("<3i", n, nf, na) + b"".join(p.tobytes() for p in parts)


def sums(d):   # on the default stream, so after whatever is queued there
    return [x.double().sum() for x in (d["fs"][0], d["fs"][1], d["fs"][2].float(), d["m"], d["a"], d["lp"], d["v"])]


def main():
    dev = torch.device("cuda"); a = torch.randn(6000, 6000, device=dev); same = True; ahead = []; plain = []

    def busy(k=60):
        x = a
        for _ in range(k): x = (a @ x).clamp(-1, 1)
        return x
    data = [rows(s) for s in range(3)]; want = [[v.item() for v in sums(hub.decode_rows(b, dev, False))] for b in data]
    for k in range(9):
        b = data[k % 3]; busy(); t = time.perf_counter()
        r = RowsAhead(hub.RowsLater(b, dev, False)); th = threading.Thread(target=r.decode); th.start(); th.join(); ahead.append(time.perf_counter() - t)
        got = r(); busy(20); late = sums(got); got.clear(); del got   # freed while their sums are still queued: the next decode must not write over them yet
        r = RowsAhead(hub.RowsLater(data[(k + 1) % 3], dev, False)); th = threading.Thread(target=r.decode); th.start(); th.join(); r()
        same = same and all(x.item() == y for x, y in zip(late, want[k % 3]))
        torch.cuda.synchronize(); busy(); t = time.perf_counter(); hub.decode_rows(b, dev, False); plain.append(time.perf_counter() - t); torch.cuda.synchronize()
    print(f"beside a busy default stream: decoded ahead in {np.median(ahead):.3f} s, on the default stream in {np.median(plain):.3f} s")
    print("SAME" if same else "NOT THE SAME")


if __name__ == "__main__":
    main()
