"""Runs tests/test_*.py without pytest (it is not installed): every test_ function, with the tmp_path and monkeypatch arguments pytest would give.
  python tests/run_all.py [file.py ...]      exit status 1 if any fails"""
import glob, importlib.util, inspect, os, shutil, sys, tempfile, pathlib, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python")); sys.path.insert(0, HERE)


class Patch:
    def __init__(self): self.undo = []
    def setattr(self, obj, name, value): self.undo.append((obj, name, getattr(obj, name))); setattr(obj, name, value)
    def setenv(self, k, v): self.undo.append((os.environ, k, os.environ.get(k))); os.environ[k] = v
    def restore(self):
        for o, n, v in reversed(self.undo):
            if o is os.environ:
                os.environ.pop(n, None) if v is None else os.environ.__setitem__(n, v)
            else:
                setattr(o, n, v)


def main(files):
    bad = 0
    for f in files or sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        spec = importlib.util.spec_from_file_location(os.path.basename(f)[:-3], f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        if not any(n.startswith("test_") and fn.__module__ == m.__name__ for n, fn in inspect.getmembers(m, inspect.isfunction)):
            bad += 1; print(f"FAIL  {os.path.basename(f)}: no test_ function, so nothing in it runs"); continue
        for name, fn in inspect.getmembers(m, inspect.isfunction):
            if not name.startswith("test_") or fn.__module__ != m.__name__:
                continue
            tmp = tempfile.mkdtemp(); mp = Patch()
            args = {"tmp_path": pathlib.Path(tmp), "monkeypatch": mp}
            try:
                fn(**{k: v for k, v in args.items() if k in inspect.signature(fn).parameters}); print(f"ok    {os.path.basename(f)}::{name}")
            except Exception:
                bad += 1; print(f"FAIL  {os.path.basename(f)}::{name}"); traceback.print_exc()
            finally:
                mp.restore(); shutil.rmtree(tmp, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
