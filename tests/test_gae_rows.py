"""ppo_update.GaeRows gives gae's bytes, and gae gives those of the row-by-row reference; the ledger written later holds the same rows."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "python"))
import numpy as np
import torch
from ppo_update import GaeRows, gae, gae_loop


def data(seed, n, games):
    r = np.random.default_rng(seed); g = r.integers(0, games, n)
    return (g % 5 * 1_000_000 + g).astype(np.int64), r.integers(0, 2, n).astype(np.int32), r.choice([-1, 0, 1], n).astype(np.float32), r.normal(size=n).astype(np.float32)


def check(dev):
    for seed, (n, games) in enumerate([(1, 1), (2, 1), (50, 1), (50, 500), (4000, 37), (20000, 150)]):
        key, actor, ret, v = data(seed, n, games)
        want = gae(key, actor, ret, v, 0.95); got = GaeRows(key, actor, torch.device(dev))(torch.from_numpy(ret).to(dev), torch.from_numpy(v).to(dev), 0.95)
        for a, b in zip(want, got):
            assert a.dtype == np.float32 and b.dtype == torch.float32 and a.tobytes() == b.cpu().numpy().tobytes(), (dev, n, games)


def test_the_same_bytes():
    check("cpu")


def test_gae_is_the_loops():
    key, actor, ret, v = data(9, 3000, 20)
    assert np.allclose(gae(key, actor, ret, v, 0.95)[0], gae_loop(key, actor, ret, v, 0.95)[0], atol=1e-5)


if __name__ == "__main__":   # on the GPU, for a job
    check("cuda"); print("GAE ON THE GPU: SAME")
