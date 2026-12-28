"""Build the Mac version of the drop-in bot: YomiBot.dylib (native/dropin/mac/loader.c plus the same managed payload as
winhttp.dll), yomibot.sh and install.sh. Cross-compiles with Zig, so it runs on Windows too. See docs/netbot.md.

  .venv/Scripts/python.exe python/build_mac_bot.py --net data/netbot/U-r7 --name U-r7
"""
import argparse, os, shutil, subprocess, sys, zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dropin import gems_line

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAC = os.path.join(ROOT, "native", "dropin", "mac")

README = """Yomi 2 trained bot for Mac

Install
1. Unzip, then in Terminal: bash ~/Downloads/{folder}/install.sh
2. Paste the line it shows into Steam: right-click Yomi 2 > Properties > General > Launch Options.

Play: start Yomi 2 from Steam and play a single match vs CPU on Hard. The trained network plays instead of the
built-in AI. It never plays online, in Career or in the tutorial.

On Apple Silicon the game runs through Rosetta while the bot is on. The Steam overlay may not appear.
Log: YomiBot.log in the Yomi 2 folder.
Uninstall: clear the launch options, then delete YomiBot.dylib, yomibot.sh and YomiBot.log from the Yomi 2 folder.

Optional YomiBot.ini in the Yomi 2 folder, one setting per line:
  ReplaceLevel = Hard, Unfair   (levels it replaces; Any for all)
  UnfairLifeBonus = false       (no 20% extra life on Unfair)
  Temperature = 0.5             (1 = as trained; lower = more predictable)
  Enabled = false

Network: {name}. {gems}
"""


def build_dylib(payload, out):
    """The x86_64 dylib with the payload embedded."""
    build = os.path.join(ROOT, "native", "dropin", "build")
    os.makedirs(build, exist_ok=True)
    asm = os.path.join(build, "payload_mac.s")
    with open(asm, "w", newline="\n") as f:
        f.write('.section __DATA,__yomibot\n.balign 16\n.globl _yomi_payload\n_yomi_payload:\n'
                f'.incbin "{os.path.abspath(payload).replace(os.sep, "/")}"\n.globl _yomi_payload_end\n_yomi_payload_end:\n.byte 0\n')
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-macos.11.0", "-shared", "-O2", "-s",
                    "-Wl,-install_name,@rpath/YomiBot.dylib", "-o", out, os.path.join(MAC, "loader.c"), asm], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(ROOT, "data", "netbot", "U-r7"), help="folder from export_netbot.py")
    ap.add_argument("--name", default="U-r7", help="the net's name, for the file name and the README")
    ap.add_argument("--payload", help="embed this DLL instead of building src/Yomi.DropIn")
    ap.add_argument("--notices", help="THIRD-PARTY-NOTICES file to include")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "netbot", "mac"))
    a = ap.parse_args()
    folder = f"YomiBot-{a.name}-mac"
    dst = os.path.join(a.out, folder)
    os.makedirs(dst, exist_ok=True)
    payload = a.payload
    if not payload:
        subprocess.run(["dotnet", "build", os.path.join(ROOT, "src", "Yomi.DropIn"), "-c", "Release", f"-p:NetDir={os.path.abspath(a.net)}",
                        "-p:SelfTest=false", "-nologo", "-v:q"], check=True)
        payload = os.path.join(ROOT, "src", "Yomi.DropIn", "bin", "Release", "netstandard2.1", "YomiBot.dll")
    build_dylib(payload, os.path.join(dst, "YomiBot.dylib"))
    for f in ("yomibot.sh", "install.sh"):   # LF line ends whatever the checkout has
        text = open(os.path.join(MAC, f), encoding="utf-8").read()
        with open(os.path.join(dst, f), "w", encoding="utf-8", newline="\n") as o:
            o.write(text)
    with open(os.path.join(dst, "README.txt"), "w", newline="\n") as o:
        o.write(README.format(folder=folder, name=a.name, gems=gems_line(a.net)))
    if a.notices:
        shutil.copyfile(a.notices, os.path.join(dst, "THIRD-PARTY-NOTICES.txt"))
    path = os.path.join(a.out, folder + ".zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(dst)):
            z.write(os.path.join(dst, f), f"{folder}/{f}")
    print(path, f"{os.path.getsize(path):,} bytes")


if __name__ == "__main__":
    main()
