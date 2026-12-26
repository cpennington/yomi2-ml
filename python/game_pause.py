"""Training waits while a game is played on this PC: Steam's running app, a process that looks like a game outside
Steam, or the pause file data/full/PAUSE (a hold by hand, e.g. a quiet machine for a benchmark).

    waited = wait_while_gaming()   # seconds spent waiting, 0.0 when nothing was running
"""
import os, subprocess, threading, time

from ppo_update import free_cache, pick_device

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAUSE_FILE = os.path.join(ROOT, "data", "full", "PAUSE")
GAME_NAMES = ["madden"]   # games outside Steam (EA app and others): any process whose name contains one of these


class ProcessList:
    """Windows' process list as lower-case text. tasklist takes most of a second, and the trainer looks between every
    two iterations (on the critical path: about 20% of a steady iteration). So only the first call waits for it; after
    that a background thread refreshes the text at most every `every` seconds, and callers get the last one."""

    def __init__(self, every=10.0):
        self.every = every
        self.text = None
        self.fetched_at = 0.0
        self.fetching = False

    def _fetch(self):
        try:
            self.text = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, creationflags=0x08000000, text=True).stdout.lower()
            self.fetched_at = time.time()
        finally:
            self.fetching = False

    def read(self):
        if os.name != "nt":   # a Mac that only trains: no tasklist, and no games to wait for (the pause file still works)
            return ""
        if self.text is None:
            self._fetch()
        elif time.time() - self.fetched_at > self.every and not self.fetching:
            self.fetching = True
            threading.Thread(target=self._fetch, daemon=True).start()
        return self.text


_processes = ProcessList()


def steam_game():
    """Name of the game Steam is running, or None."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            app = winreg.QueryValueEx(key, "RunningAppID")[0]
        if not app:
            return None
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Valve\Steam\Apps\{app}") as key:
                return winreg.QueryValueEx(key, "Name")[0]
        except OSError:
            return f"Steam app {app}"
    except (OSError, ImportError):   # no Steam, or not Windows
        return None


def game_running(procs=()):
    """What training should wait for, or None: the pause file, Steam's game, or a process named in procs (exe names) or GAME_NAMES."""
    if os.path.exists(PAUSE_FILE) and not os.environ.get("YOMI_IGNORE_PAUSE"):   # YOMI_IGNORE_PAUSE: the benchmark the pause is for
        return "the pause file data/full/PAUSE"
    if game := steam_game():
        return game
    running = _processes.read()
    return next((p for p in procs if f'"{p.lower()}"' in running), None) or next((name for name in GAME_NAMES if name in running), None)


def wait_while_gaming(procs=(), poll=30):
    """Block while a game is running (frees cached GPU memory first). Returns seconds waited."""
    name = game_running(procs)
    if not name:
        return 0.0
    start = time.time()
    print(f"paused: {name} is running", flush=True)
    free_cache(pick_device())
    while game_running(procs):
        time.sleep(poll)
    waited = time.time() - start
    print(f"resumed after {waited:.0f}s", flush=True)
    return waited
