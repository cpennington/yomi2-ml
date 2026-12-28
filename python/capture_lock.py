"""One recorder at a time on the GPU (2026-12-27): with the hub in this process (YOMI_HUB_INPROC=1) the trainer and the hub share one CUDA context. While one of them records a CUDA graph, a
context-wide call of the other fails with error 900, "operation not permitted when stream is capturing" (job 1229l: torch.cuda.graph synchronizes the context before it records, and the hub was
recording a graph of its own). So both take the same lock: around their recordings, and around calls that synchronize the context or allocate or free GPU memory.

The lock is a Windows semaphore named after the process, made by the hub's thread starter (src/Yomi.Headless/Gpu.cs, Cuda.ShareContext). Without an in-process hub there is none, and held() does
nothing. It can be taken again by the thread that has it. YOMI_CAPTURE_LOCK=0 turns it off, for the test that shows it is needed (python/capture_lock_check.py)."""
import contextlib, os, sys, threading

_mine, _handle = threading.local(), None


def _semaphore():
    """The hub's semaphore, or None (no hub in this process, or one from an engine older than the lock)."""
    global _handle
    if _handle is None and sys.platform == "win32" and os.environ.get("YOMI_CAPTURE_LOCK") != "0":
        import ctypes
        k = _kernel32()
        _handle = k.OpenSemaphoreW(0x100002, False, f"Local\\yomi-cuda-{os.getpid()}") or None   # SYNCHRONIZE | SEMAPHORE_MODIFY_STATE
    return _handle


def _kernel32():
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenSemaphoreW.restype = w.HANDLE; k.OpenSemaphoreW.argtypes = [w.DWORD, w.BOOL, w.LPCWSTR]
    k.WaitForSingleObject.restype = w.DWORD; k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
    k.ReleaseSemaphore.restype = w.BOOL; k.ReleaseSemaphore.argtypes = [w.HANDLE, w.LONG, ctypes.c_void_p]
    return k


def shared():
    """True if the hub in this process takes the lock too."""
    return _semaphore() is not None


@contextlib.contextmanager
def held(limit=120):
    s, depth = _semaphore(), getattr(_mine, "depth", 0)
    if s is None or depth:
        yield; return
    k = _kernel32()
    if k.WaitForSingleObject(s, int(limit * 1000)) != 0:
        raise TimeoutError(f"the hub kept the GPU's recording lock for {limit} s")
    _mine.depth = 1
    try:
        yield
    finally:
        _mine.depth = 0
        k.ReleaseSemaphore(s, 1, None)
