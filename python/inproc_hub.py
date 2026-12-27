"""selfplay-hub inside this process (YOMI_HUB_INPROC=1, Windows; 2026-12-27, speed): python/hub.py's Hub then loads
the engine's Yomi.Headless.dll through .NET's hostfxr and starts the hub on a thread of its own (src/Yomi.Headless/
InProc.cs), talking over two pipes with the same lines as on a hub process's stdin and stdout.

Why: as two processes, the trainer and the hub get the GPU in turns from Windows, and a hub batch beside the update
takes about twice as long as alone. In one process they share one CUDA context, and with YOMI_HUB_STREAM_PRIORITY=top
(set here unless given) the hub's kernels run ahead of the update's. The game workers stay processes of their own.

Start() returns an object with the parts of subprocess.Popen that Hub uses: stdin, stdout, wait(), kill().
"""
import ctypes, glob, msvcrt, os, subprocess, threading, _winapi

_fxr = None


def _hostfxr():
    global _fxr
    if _fxr is None:
        root = os.environ.get("DOTNET_ROOT") or os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "dotnet")
        dirs = sorted(glob.glob(os.path.join(root, "host", "fxr", "*")), key=lambda d: [int(x) if x.isdigit() else 0 for x in os.path.basename(d).replace("-", ".").split(".")])
        if not dirs:
            raise RuntimeError(f"no hostfxr under {root}")
        _fxr = ctypes.CDLL(os.path.join(dirs[-1], "hostfxr.dll"))
    return _fxr


class _Thread:
    """The in-process hub as Hub sees a subprocess."""

    def __init__(self, stdin, stdout):
        self.stdin, self.stdout = stdin, stdout
        self.pid = os.getpid()   # the hub's process is this one (updbench sets GPU priorities by pid)

    def wait(self, timeout=None):
        """Until the hub's thread has ended: after "quit" it closes its workers, then its end of the reply pipe."""
        t = threading.Thread(target=self._drain, daemon=True); t.start(); t.join(timeout)
        if t.is_alive():
            raise subprocess.TimeoutExpired("selfplay-hub (in process)", timeout)
        return 0

    def _drain(self):
        try:
            while self.stdout.read(1 << 16):
                pass
        except Exception:
            pass

    def kill(self):
        try:
            self.stdin.close()
        except Exception:
            pass

    def poll(self):
        return None


def start(exe, repo_root):
    """Loads exe's folder's Yomi.Headless.dll into this process and starts the hub; returns a _Thread."""
    os.environ.setdefault("YOMI_HUB_STREAM_PRIORITY", "top")
    d = os.path.dirname(os.path.abspath(exe))
    dll, config = os.path.join(d, "Yomi.Headless.dll"), os.path.join(d, "Yomi.Headless.runtimeconfig.json")
    fxr = _hostfxr()
    handle = ctypes.c_void_p()
    rc = fxr.hostfxr_initialize_for_runtime_config(ctypes.c_wchar_p(config), None, ctypes.byref(handle))
    if rc not in (0, 1, 2):   # Success, Success_HostAlreadyInitialized, Success_DifferentRuntimeProperties
        raise RuntimeError(f"hostfxr_initialize_for_runtime_config: {rc & 0xffffffff:#x}")
    load = ctypes.c_void_p()
    rc = fxr.hostfxr_get_runtime_delegate(handle, 5, ctypes.byref(load))   # hdt_load_assembly_and_get_function_pointer
    if rc != 0:
        raise RuntimeError(f"hostfxr_get_runtime_delegate: {rc & 0xffffffff:#x}")
    LOAD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
    fn = ctypes.c_void_p()
    rc = LOAD(load.value)(dll, "Yomi.Headless.InProc, Yomi.Headless", "Start", ctypes.c_void_p(-1), None, ctypes.byref(fn))   # -1: UNMANAGEDCALLERSONLY_METHOD
    if rc != 0:
        raise RuntimeError(f"load_assembly_and_get_function_pointer: {rc & 0xffffffff:#x}")
    to_hub_r, to_hub_w = _winapi.CreatePipe(None, 0)
    from_hub_r, from_hub_w = _winapi.CreatePipe(None, 0)
    START = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p)
    rc = START(fn.value)(to_hub_r, from_hub_w, repo_root)   # the hub owns its two ends from here
    if rc == 2:
        raise RuntimeError("an in-process hub was already started in this process (its state is static): one per process")
    if rc != 0:
        raise RuntimeError("InProc.Start failed (see stderr)")
    stdin = os.fdopen(msvcrt.open_osfhandle(to_hub_w, 0), "w", encoding="utf-8", newline="\n", buffering=1)
    stdout = os.fdopen(msvcrt.open_osfhandle(from_hub_r, os.O_RDONLY), "r", encoding="utf-8", newline="\n")
    return _Thread(stdin, stdout)
