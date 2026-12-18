"""Build the engine into a fresh folder and publish it to running training: data/engine/current.txt points at the
executable, and the bridge (YOMI_EXE unset or "auto") switches to it at the next run, i.e. the next iteration.

  python python/publish_engine.py            # build HEAD with the source rules engine, check, publish
  python python/publish_engine.py --no-check # skip the comparison with the current engine

Never rebuilds a folder in use: each build goes to data/engine/<commit>[-<time>]. Before publishing it plays a few
logged Hard vs Hard games (`logdump --summary`, which includes the encoder's game summary) with both the current
and the new executable and refuses if any line differs. A build whose feature layout differs is still refused by
the bridge at switch time, so runs keep the engine they started with.

After a publish, if data/laptop-worker/yomi-worker exists (remote game workers, docs/remote-workers.md), it is
rebuilt from the same source (self-contained, win-x64), checked to have the published engine's build id, and zipped
to data/laptop-worker/yomi-worker.zip and yomi-worker-<build id>.zip (the last 3 kept); its start-worker.cmd (hub
address, token) is kept, and buildid.txt (the build id) and launcher.ps1 (scripts/yomi-worker-launcher.ps1) are put
in. A hub that listens for remote workers serves the zip of its own build to the laptop's launcher. If that fails,
the publish stands and a "laptop worker:" line says why. --no-laptop skips it.

With it comes the engine check package data/laptop-worker/yomi-check-<build id>.zip (the last 3 kept): the same
source built against the game's own rules DLL (self-contained; YomiRulesAssembly and the other game DLLs from the
install), which a launcher in -Role check downloads (GET /check.zip) to compare the published build with the game
move by move on random seeds (scripts/yomi-worker-launcher.ps1). --no-check-package skips it.
"""
import argparse, glob, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_DIR = os.path.join(ROOT, "data", "engine")
CURRENT = os.path.join(ENGINE_DIR, "current.txt")
LAPTOP = os.path.join(ROOT, "data", "laptop-worker")


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", action="store_true", help="build against the game's DLL instead of the source engine")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[3, 11, 29, 47])
    ap.add_argument("--no-laptop", action="store_true", help="do not rebuild data/laptop-worker after publishing")
    ap.add_argument("--no-check-package", action="store_true", help="do not build the engine check package (yomi-check-<id>.zip)")
    a = ap.parse_args()
    sha = sh(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()
    dirty = sh(["git", "status", "--porcelain", "--", "src"]).stdout.strip()
    name = sha + ("-" + time.strftime("%Y%m%d-%H%M%S") if dirty else "") + ("-dll" if a.dll else "")
    out = os.path.join(ENGINE_DIR, name)
    exe = os.path.join(out, "Yomi.Headless.exe")
    if not os.path.exists(exe):
        cmd = ["dotnet", "build", "src/Yomi.Headless", "-c", "Release", "-o", out] + ([] if a.dll else ["-p:RulesSrc=true"])
        r = sh(cmd)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-2000:]); sys.exit("build failed")
    cur = open(CURRENT, encoding="utf-8").read().strip() if os.path.exists(CURRENT) else ""
    if cur == exe:
        print(f"already published: {exe}"); return
    if cur and not a.no_check:
        for s in a.seeds:
            x = sh([cur, "logdump", "--seed", str(s), "--summary"], timeout=600).stdout
            y = sh([exe, "logdump", "--seed", str(s), "--summary"], timeout=600).stdout
            if x != y or not y:
                sys.exit(f"seed {s}: the new build's game log or summary differs from {cur}; not published")
        print(f"same logs and summaries as the current engine on seeds {a.seeds}")
    os.makedirs(ENGINE_DIR, exist_ok=True)
    tmp = CURRENT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(exe + "\n")
    os.replace(tmp, CURRENT)
    print(f"published {exe} (was {cur or 'none'})")
    if not a.no_laptop and os.path.isdir(os.path.join(LAPTOP, "yomi-worker")):
        try:
            laptop_worker(exe, a.dll, check_pkg=not a.no_check_package)
        except Exception as e:
            print(f"laptop worker: NOT rebuilt ({type(e).__name__}: {e}); the hub will refuse the old one. Rebuild by hand "
                  f"(docs/remote-workers.md); the publish itself stands")


def build_id(exe):
    """The build id remote-workers logs at start (compared by the hub with its own)."""
    p = subprocess.Popen([exe, "remote-workers", "--hub", "127.0.0.1:1", "--n", "1"], cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True)
    try:
        for line in p.stderr:
            m = re.search(r"build ([0-9A-F]{16})", line)
            if m:
                return m.group(1)
        raise RuntimeError(f"{exe} printed no build id")
    finally:
        p.kill(); p.wait()


def laptop_worker(exe, dll, laptop=LAPTOP, check_pkg=True):
    """<laptop>/yomi-worker rebuilt from the source just published, then zipped. Returns the build id."""
    new = os.path.join(laptop, "yomi-worker.new")
    try:
        want = _laptop_worker(exe, dll, laptop)
    finally:
        shutil.rmtree(new, ignore_errors=True)
    if check_pkg:
        try:
            check_package(want, laptop)
        except Exception as e:
            print(f"laptop worker: no engine check package ({type(e).__name__}: {e}); the launcher's -Role check keeps "
                  f"checking the build it has")
    return want


def check_package(want, laptop=LAPTOP):
    """<laptop>/yomi-check-<want>.zip: HEAD's source built against the game's rules DLL (self-contained), the reference
    the launcher's -Role check compares build <want> with (enginebench digests, aicheck). Built from the same source as
    the laptop worker just made, so both run the same enginebench and aicheck code."""
    new = os.path.join(laptop, "yomi-check.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        d = os.path.join(new, "yomi-check")
        r = sh(["dotnet", "publish", "src/Yomi.Headless", "-c", "Release", "-r", "win-x64", "--self-contained", "-o", d])
        if r.returncode != 0:
            raise RuntimeError("dotnet publish (DLL build) failed: " + (r.stdout[-1500:] + r.stderr[-500:]).strip())
        if not os.path.exists(os.path.join(d, "YomiRulesAssembly.dll")):
            raise RuntimeError("the DLL build has no YomiRulesAssembly.dll")
        shutil.copytree(os.path.join(ROOT, "dumps"), os.path.join(d, "dumps"), dirs_exist_ok=True)
        os.makedirs(os.path.join(d, "data", "full"), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, "data", "full", "vocab.json"), os.path.join(d, "data", "full", "vocab.json"))
        open(os.path.join(d, "yomi2.sln"), "w").close()
        r = subprocess.run([os.path.join(d, "Yomi.Headless.exe"), "enginebench", "--games", "3", "--digest"], cwd=d,
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or "digest " not in r.stdout:
            raise RuntimeError("the DLL build does not run: " + (r.stdout[-500:] + r.stderr[-500:]).strip())
        with open(os.path.join(d, "buildid.txt"), "w", encoding="ascii") as f:   # the worker build it checks
            f.write(want + "\n")
        z = shutil.make_archive(os.path.join(laptop, f"yomi-check-{want}.tmp"), "zip", new, "yomi-check")
        try:
            os.replace(z, os.path.join(laptop, f"yomi-check-{want}.zip"))
        except PermissionError:   # being downloaded: it stays
            os.remove(z)
    finally:
        shutil.rmtree(new, ignore_errors=True)
    old = sorted(glob.glob(os.path.join(laptop, "yomi-check-*.zip")), key=os.path.getmtime, reverse=True)
    for f in old[3:]:
        try:
            os.remove(f)
        except OSError:
            pass
    print(f"laptop worker: engine check package yomi-check-{want}.zip "
          f"({os.path.getsize(os.path.join(laptop, f'yomi-check-{want}.zip')) / 1e6:.0f} MB)")
    return want


def _laptop_worker(exe, dll, laptop):
    old = os.path.join(laptop, "yomi-worker"); new = old + ".new"
    shutil.rmtree(new, ignore_errors=True)
    r = sh(["dotnet", "publish", "src/Yomi.Headless", "-c", "Release", "-r", "win-x64", "--self-contained", "-o", new]
           + ([] if dll else ["-p:RulesSrc=true"]))
    if r.returncode != 0:
        raise RuntimeError("dotnet publish failed: " + (r.stdout[-1500:] + r.stderr[-500:]).strip())
    shutil.copytree(os.path.join(ROOT, "dumps"), os.path.join(new, "dumps"), dirs_exist_ok=True)
    os.makedirs(os.path.join(new, "data", "full"), exist_ok=True)
    shutil.copy2(os.path.join(ROOT, "data", "full", "vocab.json"), os.path.join(new, "data", "full", "vocab.json"))
    open(os.path.join(new, "yomi2.sln"), "w").close()   # marks the folder as the repo root (FindRepoRoot)
    if os.path.exists(os.path.join(old, "start-worker.cmd")):
        shutil.copy2(os.path.join(old, "start-worker.cmd"), os.path.join(new, "start-worker.cmd"))
    want, got = build_id(exe), build_id(os.path.join(new, "Yomi.Headless.exe"))
    if want != got:
        raise RuntimeError(f"build id {got}, the published engine's is {want}")
    with open(os.path.join(new, "buildid.txt"), "w", encoding="ascii") as f:   # the hub serves only its own build's zip
        f.write(want + "\n")
    shutil.copy2(os.path.join(ROOT, "scripts", "yomi-worker-launcher.ps1"), os.path.join(new, "launcher.ps1"))
    gone = old + ".old"
    shutil.rmtree(gone, ignore_errors=True)
    os.replace(old, gone); os.replace(new, old); shutil.rmtree(gone, ignore_errors=True)
    z = shutil.make_archive(os.path.join(laptop, "yomi-worker.tmp"), "zip", laptop, "yomi-worker")
    # the hub serves yomi-worker-<id>.zip (a new name per build, so never a file being downloaded is replaced)
    shutil.copy2(z, os.path.join(laptop, f"yomi-worker-{want}.tmp"))
    try:
        os.replace(os.path.join(laptop, f"yomi-worker-{want}.tmp"), os.path.join(laptop, f"yomi-worker-{want}.zip"))
    except PermissionError:   # the same build's zip, being downloaded: it stays
        os.remove(os.path.join(laptop, f"yomi-worker-{want}.tmp"))
    for i in range(60):   # yomi-worker.zip, for copying by hand; a download of it (old hubs) may hold it a moment
        try:
            os.replace(z, os.path.join(laptop, "yomi-worker.zip")); break
        except PermissionError:
            time.sleep(2)
    else:
        os.remove(z)
    old_zips = sorted(glob.glob(os.path.join(laptop, "yomi-worker-*.zip")), key=os.path.getmtime, reverse=True)
    for f in old_zips[3:]:
        try:
            os.remove(f)
        except OSError:
            pass   # being downloaded: next time
    print(f"laptop worker: rebuilt {old} (build {want}), yomi-worker.zip and yomi-worker-{want}.zip: the hub serves it "
          f"to the laptop's launcher")
    cuda_package(laptop)
    return want


CUDA_DLLS = ("cudart64_", "cublas64_", "cublasLt64_", "nvrtc64_", "nvrtc-builtins64_")


def cuda_package(laptop=LAPTOP):
    """<laptop>/cuda-<id>.zip: the CUDA DLLs the hub uses (torch's in .venv), for PCs that play on their own GPU
    (GpuHost). Built once per set of DLLs (id: a hash of their names and sizes); the launcher downloads it once."""
    import hashlib, zipfile
    src = os.environ.get("YOMI_CUDA_DIR") or os.path.join(ROOT, ".venv", "Lib", "site-packages", "torch", "lib")
    files = sorted(f for f in os.listdir(src) if f.endswith(".dll") and f.startswith(CUDA_DLLS))
    if not any(f.startswith("cudart64_") for f in files):
        print(f"laptop worker: no CUDA DLLs in {src}, so no CUDA package")
        return None
    cid = hashlib.sha256("".join(f"{f}:{os.path.getsize(os.path.join(src, f))};" for f in files).encode()).hexdigest()[:12].upper()
    out = os.path.join(laptop, f"cuda-{cid}.zip")
    if not os.path.exists(out):
        with zipfile.ZipFile(out + ".tmp", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in files:
                z.write(os.path.join(src, f), f)
            z.writestr("cudaid.txt", cid + "\n")
        os.replace(out + ".tmp", out)
        print(f"laptop worker: CUDA package {out} ({os.path.getsize(out) / 1e6:.0f} MB)")
    for f in glob.glob(os.path.join(laptop, "cuda-*.zip")):
        if f != out:
            try:
                os.remove(f)
            except OSError:
                pass
    return cid


if __name__ == "__main__":
    main()
