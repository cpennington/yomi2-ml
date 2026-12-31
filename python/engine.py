"""The game engine executable and what the hub's Python side shares with it.

    exe_path()          which Yomi.Headless.exe to start (YOMI_EXE, else the published engine)
    RESULT_FIELDS       the columns of a game result row (python/hub.py adds the worker)
    hold_for_pause()    wait while data/full/PAUSE exists (a game is being played on this machine)

Games are played by the GPU hub (python/hub.py, selfplay-hub), whose game workers are selfplay-serve processes
(src/Yomi.Headless/SelfPlayServer.cs). The old Python pipe driver for those workers (full_bridge.py: Worker, run,
run_mixed) is gone; python/yomi2_env.py drives the simple JSON `serve` command, one game at a time.
"""
import glob, os, sys, time

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_FILE = os.path.join(ROOT, "data", "engine", "current.txt")   # written by python/publish_engine.py


def exe_path():
    """YOMI_EXE pins an executable. Unset or "auto": the published engine (data/engine/current.txt), read again
    at every call, so a new build is picked up by the next hub; else the Release build."""
    env = os.environ.get("YOMI_EXE", "auto")
    if env != "auto":
        return env
    if os.path.exists(ENGINE_FILE):
        p = open(ENGINE_FILE, encoding="utf-8").read().strip()
        if p and os.path.exists(p):
            return p
    c = glob.glob(os.path.join(ROOT, "src", "Yomi.Headless", "bin", "Release", "*", "Yomi.Headless.exe" if os.name == "nt" else "Yomi.Headless"))
    if not c:
        raise FileNotFoundError("build src/Yomi.Headless in Release first")
    return c[0]


def builds():
    """What a hub that starts now would run: (the hub's executable, the compact engine's DLL). For a hub that is kept (one_process.py): a new publication must reach it."""
    dll = os.environ.get("YOMI_ENGINE_DLL")
    if not dll:
        try:
            dll = open(os.path.join(ROOT, "data", "engine", "yomi2_engine.txt"), encoding="utf-8").read().strip()
        except OSError:
            dll = ""
    return exe_path(), dll


RESULT_FIELDS = ["game", "seed", "winner", "turns", "c0", "c1", "g0", "g1"]


PAUSE_FILE = os.path.join(ROOT, "data", "full", "PAUSE")


def hold_for_pause():
    """Evaluations wait between runs while data/full/PAUSE exists (a game is being played on this machine)."""
    if os.environ.get("YOMI_IGNORE_PAUSE") == "1":   # a light CPU-only job that may run during a game
        return
    if os.path.exists(PAUSE_FILE):
        print(f"paused: {PAUSE_FILE} exists", file=sys.stderr, flush=True)
        while os.path.exists(PAUSE_FILE):
            time.sleep(30)
