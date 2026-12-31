"""Python side of selfplay-hub (src/Yomi.Headless/SelfPlayHub.cs): the games' network calls run on the GPU inside
the C# process, and Python gets back the results and the learner's decisions for the update.

    hub = Hub()                                   # starts the process (and its game workers on first use)
    res, rows = hub.play(net, specs, lseat, opp, k=64, record=True)
"""
import json, os, struct, subprocess, sys, tempfile, threading, time, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine

RESULT_FIELDS = ["worker"] + engine.RESULT_FIELDS


import ddspan   # Datadog APM spans, off unless data/full/DDTRACE exists (python/ddspan.py)
from nets import save_weights   # the hub weights format lives in python/nets.py


def awake_seconds():
    """A clock that stops while the machine sleeps: on Windows QueryUnbiasedInterruptTime (time.monotonic counts sleep
    there); elsewhere time.monotonic, which already leaves sleep out on Linux and macOS."""
    if os.name == "nt":
        import ctypes
        t = ctypes.c_ulonglong()
        ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(t))
        return t.value / 1e7
    return time.monotonic()


class RowsLater:
    """A play call's recorded decisions, not decoded yet: calling it gives decode_rows' dict, once. It holds the bytes in a
    buffer of its own, so the hub can play on (its shared memory is written again by the next call) and the caller can
    start the next games before it decodes these (2026-12-27)."""

    def __init__(self, b, dev, dense, done=None, ready=None):
        self.b, self.dev, self.dense, self.done, self.ready = b, dev, dense, done, ready   # ready(b): waits until b holds the rows

    def __call__(self):
        b, self.b = self.b, None
        if b is None:
            raise RuntimeError("these rows were decoded before")
        try:
            if self.ready is not None:
                self.ready(b)
            return decode_rows(b, self.dev, self.dense)
        finally:
            if self.done is not None:
                self.done(b)


def written(m, limit=60):
    """Waits until the hub has written the rows behind its reply (the last 4 bytes of the shared memory: 0 not yet, 1 done, 2 failed)."""
    end = time.monotonic() + limit
    while not (flag := m[-4]):
        if time.monotonic() > end:
            raise TimeoutError(f"the hub did not write its rows in {limit} s")
        time.sleep(0.001)
    if flag != 1:
        raise RuntimeError("the hub could not write its rows (see its log)")


class Watchdog:
    """Ends the process with an error (exit code 70) when one hub call has run `limit` seconds of awake time with no
    reply, so the supervisor runs the stage again instead of waiting on a stuck hub forever (2026-12-27). full_stream
    asks for 600 s; other callers get none. YOMI_HUB_WATCHDOG (seconds, 0 off) overrides both. Works for the hub process
    and the hub in this process. While data/full/PAUSE exists the clock starts over, and time asleep does not count
    (awake_seconds). Each call has its own token, and start, stop and the pause reset change it under one lock, so a
    call that has ended can never be timed."""

    def __init__(self, limit=0, poll=15.0, on_fire=None):
        env = os.environ.get("YOMI_HUB_WATCHDOG")
        self.limit = float(env) if env else float(limit or 0)
        self.poll, self.on_fire, self.closed = poll, on_fire, False
        self.lock, self.call = threading.Lock(), None   # call: (what, since), a new tuple for each call and reset
        if self.limit > 0:
            threading.Thread(target=self._watch, daemon=True, name="hub-watchdog").start()

    def start(self, what):
        with self.lock:
            self.call = (what, awake_seconds())

    def stop(self):
        with self.lock:
            self.call = None

    def _watch(self):
        while not self.closed:
            time.sleep(min(self.poll, self.limit / 4))
            paused = os.path.exists(engine.PAUSE_FILE)
            with self.lock:
                c = self.call
                if c is None or self.closed:
                    continue
                if paused:
                    self.call = (c[0], awake_seconds())
                    continue
                if awake_seconds() - c[1] <= self.limit:
                    continue
            self._fire(c[0])

    def _fire(self, what):
        try:
            print(f"selfplay-hub: no reply to {what} in {self.limit:.0f} s (hub watchdog): ending this process", file=sys.stderr, flush=True)
        except Exception:
            pass
        if self.on_fire:   # a hub process (and so its workers) goes too, but the exit never waits more than 5 s for it
            t = threading.Thread(target=self.on_fire, daemon=True); t.start(); t.join(5)
        os._exit(70)


KEEP = None   # one_process.py: a dict, in which the hub inside this process stays for the next stage ("hub", "hello", "version")


def inproc_hub_started(p):
    return not isinstance(p, subprocess.Popen)


class Hub:
    def __init__(self, workdir=None, exe=None, inproc=False, watchdog=0):
        self.dir = workdir or tempfile.mkdtemp(prefix="yomi-hub-")
        os.makedirs(self.dir, exist_ok=True)
        # Off Windows there is no named shared memory for the rows: they come through stdout, not a file (YOMI_ROWS_PIPE=1 tests that on Windows)
        self.kept = None
        self.pipe = os.name != "nt" or os.environ.get("YOMI_ROWS_PIPE") == "1"; self.rows = None
        if inproc and os.environ.get("YOMI_HUB_INPROC") == "1" and not self.pipe:   # the hub in this process (python/inproc_hub.py): one per process, so only for callers that open a single one
            import inproc_hub
            self.kept = KEEP
            self.p = KEEP["hub"] if KEEP else inproc_hub.start(exe or engine.exe_path(), engine.ROOT)
        else:
            self.p = subprocess.Popen([exe or engine.exe_path(), "selfplay-hub"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      **({"bufsize": 1 << 20} if self.pipe else {"text": True, "bufsize": 1}))
        # watchdog: seconds a hub call may go without a reply before this process ends (Watchdog); the trainer's 600.
        # Ending the process is enough for the hub inside it; a hub process is killed too.
        self.watchdog = Watchdog(watchdog, on_fire=None if inproc_hub_started(self.p) else self.p.kill)
        self.watchdog.start("startup")
        hello = self.kept["hello"] if self.kept else json.loads(self.p.stdout.readline())
        self.watchdog.stop()
        self.F, self.A = hello["features"], hello["actions"]
        self.opp_files = {}
        self.spare = []   # buffers of decoded RowsLater, to use again (a new one of 150 MB costs its page faults each time)
        self.version = self.kept["version"] if self.kept else 0   # goes on: the hub knows a net's weights by it
        if self.kept is not None:
            self.kept.update(hub=self.p, hello=hello, version=self.version)
        self.prof = {}

    def _call(self, msg):
        if msg.get("cmd") == "quit":
            return self._reply(msg)
        self.watchdog.start(msg.get("cmd"))
        try:
            return self._reply(msg)
        finally:
            self.watchdog.stop()

    def _reply(self, msg):
        s = json.dumps(msg) + "\n"
        self.p.stdin.write(s.encode() if self.pipe else s); self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise EOFError("selfplay-hub exited")
        r = json.loads(line)
        if "rows_pipe" in r:   # the rows come first, then the reply
            self.rows = self.p.stdout.read(r["rows_pipe"])
            if len(self.rows) != r["rows_pipe"]:
                raise EOFError("selfplay-hub exited")
            r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError("selfplay-hub: " + r["error"])
        return r

    def _opp(self, path):
        """A checkpoint (.pt) in the hub's format, converted once (widened to the current encoder). "ens:a.pt|b.pt|c.pt" (2026-12-17): an ensemble of those checkpoints,
        the members' logits averaged at every decision (needs a hub built with it)."""
        if path.startswith("ens:"):
            return "ens:" + "|".join(self._opp(p) for p in path[4:].split("|"))
        if path not in self.opp_files:
            import torch
            from nets import load_sd
            out = os.path.join(self.dir, f"opp{len(self.opp_files)}.bin")
            save_weights(load_sd(path, self.F, "cpu"), out)
            self.opp_files[path] = out
        return self.opp_files[path]

    def forward(self, sd, csr_path, out_path):
        w = os.path.join(self.dir, "fwd.bin"); save_weights(sd, w)
        return self._call({"cmd": "forward", "weights": w, "input": csr_path, "out": out_path})

    def play(self, net, specs, lseat, opp, k=64, record=True, feature_limit=0, greedy=False, seed=1,
             gather=(float(os.environ.get("HUB_GATHER_FRAC", "0.5")), float(os.environ.get("HUB_GATHER_MS", "0.5"))), chunk=int(os.environ.get("HUB_CHUNK", "64")), dense=True, record_limit=None, learner_ens=None, weights=None, rows_later=False, rows_behind=False):
        """specs [(agent0, agent1, games, first seed)], with per spec the learner's seat (-1: every net seat) and the
        checkpoint playing the other net seat (or None). Returns (result rows, RESULT_FIELDS, worker = spec index;
        rows = dict like play_pool: GPU tensors f (fp16), m, a, lp, v and NumPy key, actor; None if not recorded).
        chunk: games per job, so a worker that is done takes more of the remaining games (0: one job per spec;
        hubs before chunking ignore it). The same games are played either way. dense=False: rows carry sparse
        features "fs" instead of "f" (see decode_rows). weights: what put_weights(net) returned, to have net's weights
        written before the call. rows_later: rows is a RowsLater, decoded when the caller calls it.
        rows_behind (with rows_later): the hub replies before it has written the rows, and they must be decoded before the next play call but one."""
        dev = next(net.parameters()).device
        lw, token = weights or self.put_weights(net)
        if learner_ens:   # the learner seat plays an ensemble of these checkpoints (net still names the device and, with record, is the one trained)
            lw = "ens:" + "|".join(self._opp(p) for p in learner_ens)
        nets = {"learner": [lw, token]}
        keys = []
        for o in opp:
            if o is None:
                keys.append(None); continue
            f = self._opp(o); nets[f] = [f, f]; keys.append(f)
        rows_path = os.path.join(self.dir, "rows.bin")
        with ddspan.span("selfplay.play", resource="record" if record else "play", specs=len(specs), games=sum(int(s[2]) for s in specs), k=k) as dds:
            r = self._play_call(dds, specs, lseat, keys, nets, k, record, feature_limit, greedy, seed, rows_path, gather, chunk, record_limit, rows_behind and rows_later and record)
            if dds is not None:
                ddspan.tags(dds, **{k_: v for k_, v in r["prof"].items() if isinstance(v, (int, float))})
        self.prof = r["prof"]; self.worker_profiles = r.get("worker_profiles", [])
        res = [dict(zip(RESULT_FIELDS, x)) for x in r["results"]]
        if not record or r["rows"] == 0:
            self.rows = None; return res, None
        if self.rows is not None:
            b, self.rows = self.rows, None; return res, (RowsLater(b, dev, dense) if rows_later else decode_rows(b, dev, dense))
        if r.get("rows_shm"):   # a hub that passes rows through shared memory (older ones write rows_path)
            import mmap
            if r.get("rows_behind"):
                m = mmap.mmap(-1, int(r["rows_bytes"]) + 4, tagname=r["rows_shm"], access=mmap.ACCESS_READ)
                return res, RowsLater(m, dev, dense, lambda m: m.close(), written)
            m = mmap.mmap(-1, int(r["rows_bytes"]), tagname=r["rows_shm"], access=mmap.ACCESS_READ)
            try:
                return res, (RowsLater(self._copy(m), dev, dense, self.spare.append) if rows_later else decode_rows(m, dev, dense))
            finally:
                m.close()
        if rows_later:
            with open(rows_path, "rb") as f:
                return res, RowsLater(f.read(), dev, dense)
        return res, read_rows(rows_path, dev, dense)

    def put_weights(self, net):
        """Writes net's weights for a play call to come (play's weights=), in a file the call before does not use."""
        self.version += 1
        path = os.path.join(self.dir, f"learner{self.version % 2 or ''}.bin"); save_weights(net.state_dict(), path)
        return path, str(self.version)

    def _copy(self, m):
        """The shared memory's bytes in a buffer of ours."""
        n = len(m); b = self.spare.pop() if self.spare else None
        if b is None or len(b) < n:
            b = np.empty(n * 5 // 4, np.uint8)
        src = np.frombuffer(m, np.uint8); np.copyto(b[:n], src); del src   # m can only be closed without a view of it
        return b

    def _play_call(self, dds, specs, lseat, keys, nets, k, record, feature_limit, greedy, seed, rows_path, gather, chunk, record_limit, rows_behind=False):
        dd = ddspan.context(dds)   # the engine's spans go under this call's (src/Yomi.Headless/DdTrace.cs)
        return self._call({"cmd": "play", "nets": nets, "k": k, "record": record, "feature_limit": feature_limit,
                        "greedy": greedy, "seed": int(seed), "rows": rows_path, "gather_frac": gather[0],
                        "gather_ms": gather[1], "profile": bool(os.environ.get("HUB_PROF")), "rows_shm": True, **({"rows_pipe": True} if self.pipe else {}), "chunk": int(chunk),
                        "specs": [[s[0], s[1], int(s[2]), int(s[3]), int(ls), kk] + ([float(s[4]), int(s[5])] if len(s) > 5 else [0.0, 0] if len(s) > 6 else [])   # optional: augmented-start fraction and turns
                                  + ([str(s[6])] if len(s) > 6 else [])   # and (2026-12-15) the engine options fixing a seat's character/gem for the job: "--c1 5 --g1 2"
                                  for s, ls, kk in zip(specs, lseat, keys)],
                        **({} if record_limit is None else {"record_feature_limit": int(record_limit)}),
                        **({"rows_behind": True} if rows_behind and not self.pipe else {}),
                        **({"dd": dd} if dd else {})})

    def close(self):
        self.watchdog.closed = True
        if self.kept is not None:   # it stays for the next stage
            self.kept["version"] = self.version; return
        try:
            self._call({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def read_rows(path, dev, dense=True):
    with open(path, "rb") as f:
        b = f.read()
    return decode_rows(b, dev, dense)


def densify(fs, i, nf):
    """Dense float32 features of rows i (a GPU index tensor) from sparse rows fs = (rowptr, col, val fp16): the same
    values as indexing the dense float16 matrix decode_rows builds and converting to float32."""
    import torch
    rowptr, col, val = fs
    start = rowptr[i]; cnt = rowptr[i + 1] - start
    tot = int(cnt.sum())
    x = torch.zeros(len(i), nf, dtype=torch.float32, device=val.device)
    if tot:
        r = torch.repeat_interleave(torch.arange(len(i), device=val.device), cnt, output_size=tot)
        first = torch.cumsum(cnt, 0) - cnt
        src = torch.arange(tot, device=val.device) - first[r] + start[r]
        x[r, col[src].long()] = val[src].float()
    return x


def live_columns(fs, nf, first, hide, used=None):
    """The columns below hide, and those from hide on, that are not zero in every row of the sparse rows fs; the first ones always count. Two sorted index tensors.
    used: one_pass.used_columns(fs, nf), if known."""
    import torch
    if used is None:
        used = torch.zeros(nf, dtype=torch.bool, device=fs[1].device)
        for c in fs[1].split(1 << 22):   # in parts: an index takes 8 bytes a value
            used[c.long()] = True
    used = used.clone(); used[:first] = True
    live = used.nonzero().squeeze(1)
    return live[live < hide], live[live >= hide]


def densify_into(fs, i, x, hide=0, place=None, tot=None):
    """densify(fs, i, x's width) into x, in x's precision; the columns from hide on stay zero (0: none). place: where each column goes in x instead of its own number. tot: how many values
    these rows have, if known (otherwise it is asked, which waits for the GPU)."""
    import torch
    rowptr, col, val = fs
    start = rowptr[i]; cnt = rowptr[i + 1] - start
    tot = int(cnt.sum()) if tot is None else tot
    x.zero_()
    if tot:
        r = torch.repeat_interleave(torch.arange(len(i), device=val.device), cnt, output_size=tot)
        first = torch.cumsum(cnt, 0) - cnt
        src = torch.arange(tot, device=val.device) - first[r] + start[r]
        c = col[src].long()
        x[r, c if place is None else place[c]] = val[src].to(x.dtype)
        if hide:
            x[:, hide:] = 0


# Rows are read from a read-only buffer, which torch warns of (host). One filter for good: warnings.catch_warnings makes Python forget
# which warnings it has shown, so one of NumPy's filled the log of every iteration (2026-12-27).
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def host(a):
    """A NumPy array as a CPU tensor on the same memory, to be read only."""
    import torch
    return torch.from_numpy(a)


def decode_rows(b, dev, dense=True):
    """The rows file's bytes (or a buffer with the same layout) -> GPU tensors; every array returned is a copy.
    dense=False: features stay sparse ("fs": rowptr, col, val as float16; densify() rebuilds any rows) instead of
    the dense float16 "f", which for a big iteration is gigabytes of GPU memory."""
    import torch
    n, nf, na = struct.unpack_from("<3i", b, 0); o = 12

    def take(dtype, cnt):
        nonlocal o
        a = np.frombuffer(b, dtype=dtype, count=cnt, offset=o); o += a.nbytes
        return a
    key = take("<i8", n); actor = take("<i4", n); act = take("<i4", n); lp = take("<f4", n); v = take("<f4", n)
    nnz = take("<i4", n); tot = int(nnz.sum())
    col = take("<u2", tot); val = take("<f4", tot)
    mask = take("u1", n * ((na + 7) // 8)).reshape(n, -1)
    near = torch.device(dev).type == "cpu"

    def t(a):   # to a GPU straight from the buffer; on the CPU .to() would share it, so a copy
        return torch.from_numpy(a.copy()) if near else host(a).to(dev)
    shifts = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    M = ((t(mask).unsqueeze(-1) >> shifts) & 1).view(n, -1)[:, :na].bool()
    rest = {"m": M, "a": t(act.astype(np.int64)), "lp": t(lp), "v": t(v), "key": key.copy(), "actor": actor.copy()}
    if not dense:
        # Values made float16 on the CPU (the same rounding as .half()) and columns int32 on the GPU, so no int64 or float32 copy of every nonzero lands there: about 10 bytes less per nonzero, held
        # through the whole update. The columns were widened on the CPU until 2026-12-30: 0.05 s of a main's update, half of it for memory touched the first time (job 1237a).
        rowptr = torch.zeros(n + 1, dtype=torch.int64, device=dev); rowptr[1:] = torch.cumsum(t(nnz).long(), 0)
        colt = torch.from_numpy(col.astype(np.int32)) if near else t(col.view(np.int16)).int().bitwise_and_(0xFFFF)   # torch has no uint16 to widen: as int16, then without the sign's bits
        return {"fs": (rowptr, colt, host(val).half().to(dev)), "nf": nf, **rest}   # torch's half: the same bits as NumPy's float16, 15 times as fast (2026-12-27)
    # Dense features and unpacked masks are built on the GPU (the same tensors as building the scatter index and
    # unpacking the bits with NumPy, which took most of this function's time).
    rowstart = torch.repeat_interleave(torch.arange(n, device=dev, dtype=torch.int64) * nf, t(nnz).long(), output_size=tot)
    idx = rowstart + t(col.view(np.int16)).long().bitwise_and_(0xFFFF)
    X = torch.zeros(n * nf, dtype=torch.float16, device=dev)
    X[idx] = t(val).half()
    return {"f": X.view(n, nf), **rest}
