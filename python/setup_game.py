"""One-time setup from your own Yomi 2 install: everything the build needs from the game, made on this machine.

  python python/setup_game.py [--game "C:\\Program Files (x86)\\Steam\\steamapps\\common\\Yomi 2"]

1. Finds the game (--game, else game.local.props, else the usual Steam folders) and writes game.local.props, which
   points the build at the game's own DLLs in place (they are never copied into the repo).
2. Dumps the card data the engine needs (dumps/cards.csv, characterInfos.json, version.txt) with Yomi.AssetDump.
3. If YomiRulesAssembly.dll is a build the patches support (patches/supported.json): decompiles it with ilspycmd
   into decompiled/ and rebuilds the fast rules engine (src/YomiRules) and the Hard AI port
   (src/Yomi.Headless/FastAI) from it with python/ypatch.py. Otherwise it says so and the build uses the game's
   DLL and its own AI (the same games, about a quarter slower).

Needs the .NET 8 SDK, and ilspycmd for step 3:
  dotnet tool install -g ilspycmd --version 8.2.0.7535
dumps/, decompiled/, game.local.props and the rebuilt sources are all git-ignored: never commit or share them.
Setup also turns on the commit guard (scripts/hooks/pre-commit), which refuses those files, values from
scripts/local.env, and patches/ that no longer rebuild the sources on disk.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import ypatch  # noqa: E402

ILSPY_VERSION = "8.2.0.7535"
PROPS = os.path.join(ROOT, "game.local.props")
CANDIDATES = [
    r"C:\Program Files (x86)\Steam\steamapps\common\Yomi 2",
    r"C:\Program Files\Steam\steamapps\common\Yomi 2",
] + [rf"{d}:\SteamLibrary\steamapps\common\Yomi 2" for d in "CDEFGH"]


def managed(game):
    return os.path.join(game, "Yomi2_Data", "Managed")


def is_game(d):
    return d and os.path.isfile(os.path.join(managed(d), "YomiRulesAssembly.dll"))


def find_game(arg):
    if arg:
        if not is_game(arg):
            sys.exit(f"No Yomi 2 install at {arg} (expected Yomi2_Data\\Managed\\YomiRulesAssembly.dll in it).")
        return os.path.abspath(arg)
    if os.path.exists(PROPS):
        m = re.search(r"<YomiGameDir>(.*?)</YomiGameDir>", open(PROPS, encoding="utf-8").read())
        if m and is_game(m.group(1)):
            return m.group(1)
    for d in CANDIDATES:
        if is_game(d):
            return d
    sys.exit("Couldn't find Yomi 2. Pass --game with its folder (Steam: right-click Yomi 2 > Manage > Browse local files).")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(cmd, **kw):
    print("  > " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.run(cmd, cwd=ROOT, **kw)


def write_props(game):
    with open(PROPS, "w", encoding="utf-8", newline="\r\n") as w:
        w.write("<Project>\n  <!-- Written by python/setup_game.py; git-ignored. -->\n  <PropertyGroup>\n"
                f"    <YomiGameDir>{game}</YomiGameDir>\n  </PropertyGroup>\n</Project>\n")
    print(f"game: {game} (game.local.props)")


def dump_cards(game, version):
    dumps = os.path.join(ROOT, "dumps")
    os.makedirs(dumps, exist_ok=True)
    out = os.path.join(ROOT, "src", "Yomi.AssetDump", "bin", "setup")
    if run(["dotnet", "build", "src/Yomi.AssetDump", "-c", "Release", "-o", out, "-v", "q", "-nologo"]).returncode:
        sys.exit("Building Yomi.AssetDump failed (is the .NET 8 SDK installed?).")
    exe = os.path.join(out, "Yomi.AssetDump.exe")
    sa = os.path.join(game, "Yomi2_Data", "sharedassets1.assets")
    ok = run([exe, "textasset", sa, "Diamond Gem", os.path.join(dumps, "cards.csv")]).returncode == 0
    ok = run([exe, "charinfo", sa, os.path.join(dumps, "characterInfos.json")]).returncode == 0 and ok
    if not ok:
        sys.exit("Dumping the card data failed: this game version may store it differently.")
    vpath = os.path.join(dumps, "version.txt")
    if version:
        with open(vpath, "w", encoding="utf-8", newline="") as w:
            w.write(version + "\n")
    elif not os.path.exists(vpath):
        print("  ! unknown game build: write its version number (Options screen) to dumps/version.txt")
    print("cards: dumps/cards.csv, dumps/characterInfos.json, dumps/version.txt")


def ilspy_ok():
    env = dict(os.environ, DOTNET_ROLL_FORWARD="Major")
    try:
        r = subprocess.run(["ilspycmd", "--version"], capture_output=True, text=True, env=env)
    except FileNotFoundError:
        return None, env
    return (ILSPY_VERSION in r.stdout), env


def rebuild_sources(game):
    ok, env = ilspy_ok()
    if ok is None or not ok:
        print(f"  ! ilspycmd {ILSPY_VERSION} {'not found' if ok is None else 'is not the installed version'}: "
              f"dotnet tool install -g ilspycmd --version {ILSPY_VERSION}  (or tool update), then run setup again")
        return False
    out = os.path.join(ROOT, "decompiled", "YomiRulesAssembly")
    shutil.rmtree(out, ignore_errors=True)
    m = managed(game)
    r = run(["ilspycmd", "-p", "-o", out, os.path.join(m, "YomiRulesAssembly.dll"), "-r", m],
            env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        return False
    rc = ypatch.main_args(["apply", "--base", out, "--patches", os.path.join(ROOT, "patches"), "--root", ROOT])
    return rc == 0


def install_hook():
    """The commit guard (scripts/hooks/pre-commit): no game-derived or machine-local files or values, no stale patches."""
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        return
    cur = subprocess.run(["git", "config", "core.hooksPath"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if cur and cur != "scripts/hooks":
        print(f"  ! core.hooksPath is {cur}: not installing scripts/hooks/pre-commit (add it to your hooks by hand)")
        return
    subprocess.run(["git", "config", "core.hooksPath", "scripts/hooks"], cwd=ROOT)
    print("commit guard: scripts/hooks/pre-commit (git config core.hooksPath scripts/hooks)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", help="the Yomi 2 folder (the one with Yomi2.exe)")
    ap.add_argument("--no-dumps", action="store_true", help="skip the card data dump")
    ap.add_argument("--no-sources", action="store_true", help="skip rebuilding the fast engine and AI port")
    a = ap.parse_args()

    game = find_game(a.game)
    write_props(game)
    supported = json.load(open(os.path.join(ROOT, "patches", "supported.json"), encoding="utf-8"))
    h = sha256(os.path.join(managed(game), "YomiRulesAssembly.dll"))
    build = supported.get(h)
    print(f"rules DLL: {h[:16]}... " + (f"supported (game version {build['version']})" if build else "not a build the patches know"))

    if not a.no_dumps:
        dump_cards(game, build and build["version"])
    fast = False
    if build and not a.no_sources:
        fast = rebuild_sources(game)
    install_hook()
    print()
    if fast:
        print("Done. Build with the fast engine:   dotnet build src\\Yomi.Headless -c Release -p:RulesSrc=true")
    else:
        print("Done, without the fast engine and AI port. Build against the game's DLL:\n"
              "  dotnet build src\\Yomi.Headless -c Release\n"
              "(python/publish_engine.py --dll for training). Everything works; games are about a quarter slower.")


if __name__ == "__main__":
    main()
