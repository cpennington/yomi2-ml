"""Who runs the hub inside its own process (python/hub.py, YOMI_HUB_INPROC=1): only a caller that asks for it, since a process can hold one such hub in its life."""
import os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


class Started(Exception):
    pass


def test_only_callers_that_ask_get_the_hub_in_their_process(tmp_path):
    import hub
    def raises(kind):
        def f(*a, **k): raise Started(kind)
        return f
    old = hub.subprocess, sys.modules.get("inproc_hub"), os.environ.get("YOMI_HUB_INPROC"), os.environ.get("YOMI_ROWS_PIPE")
    hub.subprocess = types.SimpleNamespace(Popen=raises("process"), PIPE=-1); sys.modules["inproc_hub"] = types.SimpleNamespace(start=raises("inside"))
    os.environ.pop("YOMI_ROWS_PIPE", None)
    def kind(env, **k):
        os.environ.pop("YOMI_HUB_INPROC", None)
        if env: os.environ["YOMI_HUB_INPROC"] = env
        try: hub.Hub(workdir=str(tmp_path), exe="x.exe", **k)
        except Started as e: return str(e)
    try:
        assert kind("1") == "process" and kind(None, inproc=True) == "process" and kind("0", inproc=True) == "process"
        assert kind("1", inproc=True) == ("inside" if os.name == "nt" else "process")
    finally:
        hub.subprocess = old[0]
        sys.modules.pop("inproc_hub", None)
        if old[1]: sys.modules["inproc_hub"] = old[1]
        for k, v in (("YOMI_HUB_INPROC", old[2]), ("YOMI_ROWS_PIPE", old[3])):
            os.environ.pop(k, None)
            if v is not None: os.environ[k] = v
