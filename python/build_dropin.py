"""Build the drop-in winhttp.dll: one file that, put next to Yomi2.exe, makes the trained network play the CPU seat.

Steps: build the managed payload (src/Yomi.DropIn, with the exported net from --net embedded), generate a stub for
every export of the system winhttp.dll (each jumps to the real one) plus the embedded payload, and compile them with
native/dropin/loader.c using Zig (pip install ziglang into the venv). Output: data/netbot/dist/winhttp.dll.

  .venv/Scripts/python.exe python/build_dropin.py --net data/netbot/E-r23
"""
import argparse, os, shutil, struct, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def game_dir():
    """The game folder python/setup_game.py found (game.local.props), else Steam's default."""
    import re
    try:
        m = re.search(r"<YomiGameDir>(.*?)</YomiGameDir>", open(os.path.join(ROOT, "game.local.props"), encoding="utf-8").read())
        if m:
            return m.group(1)
    except OSError:
        pass
    return r"C:\Program Files (x86)\Steam\steamapps\common\Yomi 2"


def gems_line(net):
    """What the README says about the gems an exported net was trained with (its folder)."""
    try:
        eight = b"E YOMI_GEM_INPUTS=1" in open(os.path.join(net, "vocab.txt"), "rb").read().splitlines()
    except OSError:
        return ""
    return "It was trained with all eight gems." if eight else "It was trained with the six base-game gems only."


def pe_exports(path):
    """Named exports of a PE file (plain parser)."""
    b = open(path, "rb").read()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec = struct.unpack_from("<H", b, pe + 6)[0]
    optsz = struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    dd = opt + (112 if struct.unpack_from("<H", b, opt)[0] == 0x20B else 96)
    secs = []
    for i in range(nsec):
        vsize, va, rsz, raw = struct.unpack_from("<IIII", b, opt + optsz + 40 * i + 8)
        secs.append((va, max(vsize, rsz), raw))

    def off(rva):
        for va, sz, raw in secs:
            if va <= rva < va + sz:
                return rva - va + raw
        raise ValueError(rva)

    rva, _ = struct.unpack_from("<II", b, dd)
    e = off(rva)
    n_names, names_rva = struct.unpack_from("<I", b, e + 24)[0], struct.unpack_from("<I", b, e + 32)[0]
    out = []
    for i in range(n_names):
        p = off(struct.unpack_from("<I", b, off(names_rva) + 4 * i)[0])
        out.append(b[p:b.index(b"\0", p)].decode())
    return out


def run_host(a, build, dll, name, env=None):
    """Runs the drop-in in native/dropin/testhost.c (the game's Mono and Managed folder, nothing written there); its exit code."""
    tdir = os.path.join(build, name)
    os.makedirs(tdir, exist_ok=True)
    shutil.copy2(dll, os.path.join(tdir, "winhttp.dll"))
    subprocess.run([sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-O1", "-o", os.path.join(tdir, "Yomi2.exe"),
                    os.path.join(ROOT, "native", "dropin", "testhost.c")], check=True)
    return subprocess.run([os.path.join(tdir, "Yomi2.exe"), a.game, "90"], cwd=tdir, env={**os.environ, **(env or {})}).returncode


def selftest(a, build, dll):
    import json
    data = os.path.join(build, "selftest-data"); os.makedirs(data, exist_ok=True)
    for f in ("cards.csv", "version.txt"):
        shutil.copy2(os.path.join(ROOT, "dumps", f), data)
    with open(os.path.join(data, "characters.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join("\n".join(f"{k}={v}" for k, v in c.items() if isinstance(v, (int, str))) for c in json.load(open(os.path.join(ROOT, "dumps", "characterInfos.json"), encoding="utf-8"))))
    print("self test exit code", run_host(a, build, dll, "selftest", {"YOMI_SELFTEST_DIR": data}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(ROOT, "data", "netbot", "E-r23"), help="folder from export_netbot.py")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "netbot", "dist"))
    ap.add_argument("--name", default="", help="the net's name for the README (default: its checkpoint)")
    ap.add_argument("--test", action="store_true", help="also run native/dropin/testhost.c on the game's Mono (no change to the game folder)")
    ap.add_argument("--selftest", action="store_true", help="a separate build that plays part of a game with the planner mode on in the game's Mono, and reports its speed; nothing goes to --out")
    ap.add_argument("--game", default=game_dir(), help="the Yomi 2 folder (default: game.local.props from setup_game.py)")
    ap.add_argument("--winhttp", default=os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "winhttp.dll"))
    a = ap.parse_args()
    build = os.path.join(ROOT, "native", "dropin", "build")
    os.makedirs(build, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    net = os.path.abspath(a.net)
    subprocess.run(["dotnet", "build", os.path.join(ROOT, "src", "Yomi.DropIn"), "-c", "Release", f"-p:NetDir={net}", f"-p:SelfTest={str(a.selftest).lower()}", "-nologo", "-v:q"], check=True)
    payload = os.path.join(ROOT, "src", "Yomi.DropIn", "bin", "Release", "netstandard2.1", "YomiBot.dll")

    names = pe_exports(a.winhttp)
    lines = ["/* Generated by python/build_dropin.py: winhttp export stubs and the embedded payload. */",
             "#include <windows.h>",
             f"FARPROC yomi_real[{len(names)}];",
             f"const int yomi_export_count = {len(names)};",
             "const char *const yomi_export_names[] = {" + ", ".join(f'"{n}"' for n in names) + "};"]
    for i, n in enumerate(names):
        lines.append(f'__declspec(dllexport) __attribute__((naked)) void yomi_stub_{i}(void) __asm__("{n}");')
        lines.append(f'void yomi_stub_{i}(void) {{ __asm__ volatile("jmp *yomi_real+{8 * i}(%rip)"); }}')
    pl = payload.replace("\\", "/")
    lines.append('__asm__(".section .rdata,\\"dr\\"\\n.balign 16\\n.globl yomi_payload\\nyomi_payload:\\n'
                 f'.incbin \\"{pl}\\"\\n.globl yomi_payload_end\\nyomi_payload_end:\\n.byte 0\\n.text\\n");')
    with open(os.path.join(build, "exports.c"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    dll = os.path.join(build, "winhttp.dll")
    cmd = [sys.executable, "-m", "ziglang", "cc", "-target", "x86_64-windows-gnu", "-shared", "-O2", "-s",
           "-o", dll, os.path.join(ROOT, "native", "dropin", "loader.c"), os.path.join(build, "exports.c")]
    subprocess.run(cmd, check=True)
    if a.selftest:
        return selftest(a, build, dll)
    shutil.copy2(dll, os.path.join(a.out, "winhttp.dll"))
    src = open(os.path.join(net, "source.txt")).read().split("\n")[0] if os.path.exists(os.path.join(net, "source.txt")) else net
    with open(os.path.join(a.out, "README.txt"), "w", newline="\r\n") as f:
        f.write("Yomi 2 trained bot (drop-in)\n\n"
                "Install: copy winhttp.dll into the Yomi 2 folder (next to Yomi2.exe).\n"
                "  Steam: right-click Yomi 2 > Manage > Browse local files.\n"
                "Play: single match vs CPU on Hard. The trained network plays instead of the built-in AI.\n"
                "It never plays online, in Career or in the tutorial.\n"
                "Log: YomiBot.log next to Yomi2.exe.\n"
                "Uninstall: delete winhttp.dll (and YomiBot.log).\n\n"
                "Optional YomiBot.ini next to Yomi2.exe, one setting per line:\n"
                "  ReplaceLevel = Hard, Unfair   (levels it replaces; Any for all)\n"
                "  UnfairLifeBonus = false       (no 20% extra life on Unfair)\n"
                "  Temperature = 0.5             (1 = as trained; lower = more predictable)\n"
                "  Enabled = false\n"
                "  Planner = true                (planner mode, experimental: looks two combats ahead, thinks up to PlannerSeconds)\n"
                "  PlannerSeconds = 4            (longest think per choice)\n"
                "  PlannerThreads = 0            (0 = half the processor's threads, at most 8)\n"
                f"\nNetwork: {a.name or os.path.basename(os.path.dirname(src)) + '/' + os.path.basename(src)}. {gems_line(net)}\n")
    if a.test:
        print("test host exit code", run_host(a, build, dll, "test"))
    print(f"{len(names)} winhttp exports, payload {os.path.getsize(payload):,} bytes -> {os.path.join(a.out, 'winhttp.dll')} "
          f"({os.path.getsize(dll):,} bytes)")


if __name__ == "__main__":
    main()
