"""The folder that runs the speed test on a Mac (docs/mac.md): data/mac/yomi-mac/ and, with --zip, yomi-mac.zip.

  python python/mac_package.py [--net data/full/fresh/r39-reader-main/best.pt] [--zip]

It holds the engine built for Apple chips (self-contained, no .NET needed there), dumps/, the vocabulary and card tables,
the Python files the test uses, one network and this machine's reference game hashes. It contains the game's own data and
DLLs, so it stays under data/ (git-ignored) and goes only to a Mac of someone who owns the game. Nothing is sent anywhere.
"""
import argparse, os, shutil, subprocess, sys, tempfile

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("YOMI_ROOT") or CODE   # where data/ is
PY = ["act_head", "belief", "char_adapter", "ddspan", "engine", "hub", "nets", "nets_check", "ppo_update", "speedtest"]
SETS = {"rand": "--games 300", "ai": "--games 40 --ai --seed 5001", "fastai": "--games 60 --ai --fastai --seed 7001"}   # as in speedtest.engine_checks


def run(*cmd):
    r = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{' '.join(cmd)} failed:\n{r.stdout[-2000:]}{r.stderr[-1000:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=os.path.join(ROOT, "data", "full", "fresh", "r39-reader-main", "best.pt")); ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    base = os.path.join(ROOT, "data", "mac"); out = os.path.join(base, "yomi-mac"); new = out + ".new"
    shutil.rmtree(new, ignore_errors=True); os.makedirs(new)
    publish = ["dotnet", "publish", "src/Yomi.Headless", "-c", "Release", "-p:RulesSrc=true"]
    run(*publish, "-r", "osx-arm64", "--self-contained", "-o", os.path.join(new, "bin"))
    full = os.path.join(new, "data", "full"); os.makedirs(full)
    for f in ("vocab.json", "action_table.bin"):
        shutil.copy2(os.path.join(ROOT, "data", "full", f), full)
    shutil.copytree(os.path.join(CODE, "dumps"), os.path.join(new, "dumps"))
    open(os.path.join(new, "yomi2.sln"), "w").close()   # marks the folder as the repo root (Program.FindRepoRoot)
    for d in ("python", "nets", "refs"):
        os.makedirs(os.path.join(new, d))
    for m in PY:
        shutil.copy2(os.path.join(CODE, "python", m + ".py"), os.path.join(new, "python"))
    shutil.copy2(a.net, os.path.join(new, "nets", "net.pt"))
    # the references come from the same source built for this machine, played now
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        run("dotnet", "build", "src/Yomi.Headless", "-c", "Release", "-p:RulesSrc=true", "-o", t)
        exe = os.path.join(t, "Yomi.Headless" + (".exe" if os.name == "nt" else ""))
        for name, args in SETS.items():
            run(exe, "enginebench", *args.split(), "--digestout", os.path.join(new, "refs", name + ".txt"))
    with open(os.path.join(CODE, "scripts", "mac-speedtest.sh"), encoding="utf-8") as f, open(os.path.join(new, "run.sh"), "w", encoding="utf-8", newline="\n") as g:
        g.write(f.read())   # LF line ends whatever the checkout has
    with open(os.path.join(new, "requirements.txt"), "w", newline="\n") as f:
        f.write("torch==2.15.0\nnumpy>=2,<3\n")
    shutil.rmtree(out, ignore_errors=True); os.replace(new, out)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"{out}: {size / 1e6:.0f} MB")
    if a.zip:
        print(shutil.make_archive(os.path.join(base, "yomi-mac"), "zip", base, "yomi-mac"))


if __name__ == "__main__":
    main()
