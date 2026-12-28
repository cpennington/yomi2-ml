"""python/capture_lock.py: one holder at a time, taken again by the same thread, let go after an error, and nothing at all without a hub in the process."""
import ctypes, os, sys, threading, time
import capture_lock as cl


def test_one_at_a_time():
    if sys.platform != "win32": return
    k = ctypes.WinDLL("kernel32"); k.CreateSemaphoreW.restype = ctypes.c_void_p; k.CloseHandle.argtypes = [ctypes.c_void_p]
    cl._handle = None
    assert not cl.shared()   # no hub: held() does nothing
    with cl.held(): pass
    h = k.CreateSemaphoreW(None, 1, 1, ctypes.c_wchar_p(f"Local\\yomi-cuda-{os.getpid()}"))   # as the hub makes it
    try:
        assert cl.shared()
        inside, most = [0], [0]
        def work():
            for _ in range(20):
                with cl.held():
                    with cl.held():   # again by the same thread
                        inside[0] += 1; most[0] = max(most[0], inside[0]); time.sleep(0.0005); inside[0] -= 1
        ts = [threading.Thread(target=work) for _ in range(4)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert most[0] == 1
        try:
            with cl.held(): raise ValueError
        except ValueError: pass
        with cl.held():   # free again after the error; another thread waits and gives up in time
            late = []
            def wait():
                try:
                    with cl.held(limit=0.05): late.append("in")
                except TimeoutError: late.append("timeout")
            t = threading.Thread(target=wait); t.start(); t.join()
            assert late == ["timeout"]
    finally:
        cl._handle = None; k.CloseHandle(h)
