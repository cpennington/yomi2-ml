"""Who gets the CPU while the update and the next games run side by side (2026-12-27, speed; Windows only, both parts off unless switched on).

The update launches about 28,000 small GPU operations from two threads (the trainer's, and the one PyTorch runs the backward pass on). Beside 23 busy game workers each
launch took twice as long as alone, with the GPU idle meanwhile. Two switches, each on its own:
  YOMI_UPDATE_PRIORITY=1|2   those two threads run above normal (1) or highest (2) in Windows; never realtime
  YOMI_WORKER_CORES=1        this trainer's game workers keep off the last quarter of the hardware threads (16: they use 0 to 11)
Neither changes a game or an update. A failure is printed and training goes on without that part."""
import ctypes, os

WINDOWS = os.name == "nt"
WORKER_EXE = "yomi.headless.exe"


def worker_mask(n):
    """The hardware threads game workers may use on a machine with n, as a bit mask; None: no limit (few threads, or more than one Windows processor group)."""
    if not n or n < 8 or n > 64:
        return None
    free = (n // 4 + 1) // 2 * 2   # whole cores where a core has two threads
    return (1 << (n - free)) - 1


def _k32():
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentThread.restype = w.HANDLE; k.SetThreadPriority.argtypes = [w.HANDLE, ctypes.c_int]; k.GetThreadPriority.argtypes = [w.HANDLE]
    k.CreateToolhelp32Snapshot.restype = w.HANDLE; k.CreateToolhelp32Snapshot.argtypes = [w.DWORD, w.DWORD]; k.CloseHandle.argtypes = [w.HANDLE]
    k.OpenProcess.restype = w.HANDLE; k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]; k.SetProcessAffinityMask.argtypes = [w.HANDLE, ctypes.c_size_t]
    return k


def children(k, parent, exe=WORKER_EXE):
    """The pids of parent's child processes with this exe name."""
    from ctypes import wintypes as w

    class Entry(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD), ("heap", ctypes.c_size_t), ("module", w.DWORD), ("threads", w.DWORD), ("parent", w.DWORD),
                    ("base", w.LONG), ("flags", w.DWORD), ("exe", w.WCHAR * 260)]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [w.HANDLE, ctypes.POINTER(Entry)]
    snap, e, out = k.CreateToolhelp32Snapshot(2, 0), Entry(size=ctypes.sizeof(Entry)), []
    if snap in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        more = k.Process32FirstW(snap, ctypes.byref(e))
        while more:
            if e.parent == parent and e.exe.lower() == exe:
                out.append(e.pid)
            more = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    return out


class CpuShare:
    """before_update(net) at the start of every update. hub_pid: the process whose children the game workers are (the trainer's own with the hub inside it)."""

    def __init__(self, hub_pid, env=os.environ, windows=WINDOWS, cpus=None):
        p = env.get("YOMI_UPDATE_PRIORITY", "0")
        if p not in ("0", "1", "2"):
            raise SystemExit("YOMI_UPDATE_PRIORITY: 0, 1 or 2")
        self.priority = int(p) if windows else 0
        self.mask = worker_mask(cpus or os.cpu_count()) if windows and env.get("YOMI_WORKER_CORES") == "1" else None
        self.hub_pid, self.confined, self.hook = hub_pid, set(), None
        self.level, self.updates = self.priority, 0
        self.k = _k32() if self.priority or self.mask else None

    def before_update(self, net):
        if self.priority:
            try:
                self._raise("trainer")
                self.hook = next(q for q in net.parameters() if q.requires_grad).register_hook(self._backward)
            except Exception as e:
                print(f"update priority: off ({e!r})", flush=True)
            self.priority = 0   # once: both threads live as long as the process
        self.updates += 1
        if self.mask and (self.updates <= 3 or self.updates % 50 == 0):   # listing the processes takes about 30 ms
            try:
                self._confine()
            except Exception as e:
                print(f"worker cores: off ({e!r})", flush=True); self.mask = None

    def _raise(self, who):
        h = self.k.GetCurrentThread()
        if not self.k.SetThreadPriority(h, self.level):
            raise ctypes.WinError(ctypes.get_last_error())
        print(f"update priority: {who} thread {self.k.GetThreadPriority(h)}", flush=True)

    def _backward(self, grad):
        """A gradient's hook: PyTorch calls it on the thread of the backward pass."""
        if self.hook is not None:
            self.hook.remove(); self.hook = None
            try:
                self._raise("backward")
            except Exception as e:
                print(f"update priority: backward thread as before ({e!r})", flush=True)

    def _confine(self):
        """Workers not seen before (the hub starts more for an evaluation, and a new one for one that died)."""
        new = 0
        for pid in children(self.k, self.hub_pid):
            if pid in self.confined:
                continue
            h = self.k.OpenProcess(0x0200 | 0x1000, False, pid)   # set information, query limited information
            if h:   # else it just ended
                if self.k.SetProcessAffinityMask(h, self.mask):
                    self.confined.add(pid); new += 1
                self.k.CloseHandle(h)
        if new:
            print(f"worker cores: {new} game workers on hardware threads {self.mask:#x}", flush=True)
