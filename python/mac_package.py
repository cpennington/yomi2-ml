"""The folder that runs the speed test and exploiter jobs on a Mac (docs/mac.md): data/mac/yomi-mac/ and, with --zip, yomi-mac.zip.

  python python/mac_package.py [--net data/full/fresh/r39-reader-main/best.pt] [--zip] [--keep-engine] [--send D:/mac-results/update]

It holds the engine built for Apple chips (self-contained, no .NET needed there), dumps/, the vocabulary and card tables,
the Python files, the networks and this machine's reference game hashes.
Jobs and their nets are not in it: they come through the queue (python/mac_queue.py). It contains the game's own data and
DLLs, so it stays under data/ (git-ignored) and goes only to a Mac of someone who owns the game. 
--send: also puts it in a folder the Mac reads, where run.sh finds what changed (python/mac_update.py). --keep-engine: keep the last package's engine and
reference games, when only Python files changed.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("YOMI_ROOT") or CODE   # where data/ is
NETS = os.environ.get("YOMI_NETS") or ROOT   # where the nets are, if elsewhere (a copy of the repo without them)
PY = ["full_stream", "speedtest", "mac_run", "mac_update", "mac_tune", "same_spot", "mac_trial"]   # and what they import (pinned.closure)
SETS = {"rand": "--games 300", "ai": "--games 40 --ai --seed 5001", "fastai": "--games 60 --ai --fastai --seed 7001"}   # as in speedtest.engine_checks


def run(*cmd):
    r = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stdout[-2000:]}{r.stderr[-1000:]}")
    return r.stdout


def send(out, to):
    """The package's files and, last, files.json with their hashes: a Mac that looks meanwhile finds no update, not half of one."""
    import mac_update as U
    index = os.path.join(to, "files.json"); files = {}
    os.makedirs(to, exist_ok=True)
    if os.path.exists(index):
        os.remove(index)
    for d, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(d, f); rel = os.path.relpath(p, out).replace(os.sep, "/")
            if "__pycache__" in rel:
                continue
            if not U.allowed(rel):
                sys.exit(f"mac_update.py would refuse {rel}")
            files[rel] = U.sha(p); dest = os.path.join(to, *rel.split("/"))
            if not os.path.exists(dest) or U.sha(dest) != files[rel]:
                os.makedirs(os.path.dirname(dest), exist_ok=True); shutil.copyfile(p, dest)
    with open(index + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"files": files}, f, indent=1)
    os.replace(index + ".tmp", index); print(f"{to}: {len(files)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=os.path.join(NETS, "data", "full", "fresh", "r39-reader-main", "best.pt")); ap.add_argument("--zip", action="store_true"); ap.add_argument("--keep-engine", action="store_true"); ap.add_argument("--send", metavar="DIR")
    a = ap.parse_args()
    base = os.path.join(ROOT, "data", "mac"); out = os.path.join(base, "yomi-mac"); new = out + ".new"
    shutil.rmtree(new, ignore_errors=True); os.makedirs(new)
    publish = ["dotnet", "publish", "src/Yomi.Headless", "-c", "Release", "-p:RulesSrc=true"]
    if a.keep_engine:
        shutil.copytree(os.path.join(out, "bin"), os.path.join(new, "bin"))
    else:
        run(*publish, "-r", "osx-arm64", "--self-contained", "-o", os.path.join(new, "bin"))
    full = os.path.join(new, "data", "full"); os.makedirs(full)
    for f in ("vocab.json", "action_table.bin"):
        shutil.copy2(os.path.join(ROOT, "data", "full", f), full)
    shutil.copytree(os.path.join(CODE, "dumps"), os.path.join(new, "dumps"))
    open(os.path.join(new, "yomi2.sln"), "w").close()   # marks the folder as the repo root (Program.FindRepoRoot)
    for d in ("python", "nets") + (() if a.keep_engine else ("refs",)):
        os.makedirs(os.path.join(new, d))
    import pinned
    for f in pinned.closure(PY):
        os.makedirs(os.path.dirname(os.path.join(new, "python", f)), exist_ok=True); shutil.copy2(os.path.join(CODE, "python", f), os.path.join(new, "python", f))
    shutil.copy2(a.net, os.path.join(new, "nets", "net.pt"))
    # the references come from the same source built for this machine, played now
    if a.keep_engine:
        shutil.copytree(os.path.join(out, "refs"), os.path.join(new, "refs"))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        a.keep_engine or run("dotnet", "build", "src/Yomi.Headless", "-c", "Release", "-p:RulesSrc=true", "-o", t)
        exe = os.path.join(t, "Yomi.Headless" + (".exe" if os.name == "nt" else ""))
        for name, args in () if a.keep_engine else SETS.items():
            run(exe, "enginebench", *args.split(), "--digestout", os.path.join(new, "refs", name + ".txt"))
    with open(os.path.join(CODE, "scripts", "mac-run.sh"), encoding="utf-8") as f, open(os.path.join(new, "run.sh"), "w", encoding="utf-8", newline="\n") as g:
        g.write(f.read())   # LF line ends whatever the checkout has
    with open(os.path.join(new, "requirements.txt"), "w", newline="\n") as f:
        f.write("torch==2.15.0\nnumpy>=2,<3\n")
    shutil.rmtree(out, ignore_errors=True); os.replace(new, out)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"{out}: {size / 1e6:.0f} MB")
    if a.zip:
        print(shutil.make_archive(os.path.join(base, "yomi-mac"), "zip", base, "yomi-mac"))
    if a.send:
        send(out, a.send)


if __name__ == "__main__":
    main()
