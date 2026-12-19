"""Patches that rebuild our game-derived sources from the user's own decompile, without carrying any of the game's text.

Some of our sources start from the decompiled rules engine (src/YomiRules, the Hard AI ports in
src/Yomi.Headless/FastAI). A public copy of the repo can't hold them, so it holds one .ypatch file per source instead.
A .ypatch lists the target's lines in order as either
  = <base file> <line> <count>   copy <count> lines of the decompile, starting at <line> (1-based)
  ~ <base file> <line> <pieces>  a line we edited: a JSON list of [start, length] pieces of that decompiled line
                                 and strings of ours, in order
  + <text>                       a line of ours
and the sha256 of every decompiled file it copies from. Unlike a unified diff it has no context lines and no removed
lines, so the only text in it is ours: lines that also appear in the decompile are copied, and in a line we edited
only the characters we wrote are written out.

  python python/ypatch.py make  --base <decompile dir> --out patches  <target>...   (maintainer: write .ypatch files)
  python python/ypatch.py apply --base <decompile dir> --patches patches [--root .]  (setup: rebuild the targets)
  python python/ypatch.py stats --patches patches                                   (how many lines are ours)
  python python/ypatch.py refresh   (after editing a rebuilt source: rewrite patches/ for every target, from decompiled/)
  python python/ypatch.py check     (do patches/ rebuild exactly the sources on disk? exit 1 if not; scripts/check.sh)

Targets are repo-relative paths; the .ypatch for src/YomiRules/YPlayer.cs is patches/src/YomiRules/YPlayer.cs.ypatch.
Each target gets back its original BOM (or none) and line ends (CRLF or LF).
"""
import argparse, difflib, hashlib, json, os, sys

MAGIC = "# ypatch 1"
MIN_RUN = 1  # a single matching line is copied too: nothing of the game's is ever written out literally


def read_lines(path):
    with open(path, "rb") as f:
        b = f.read()
    bom = b.startswith(b"\xef\xbb\xbf")
    t = b.decode("utf-8-sig")
    final_nl = t.endswith("\n")
    lines = t.split("\n")
    if final_nl:
        lines.pop()
    # CRLF only if every line break is CRLF; otherwise a stray CR stays part of its line's text
    breaks = lines if final_nl else lines[:-1]
    read_lines.crlf = bool(breaks) and all(l.endswith("\r") for l in breaks)
    if read_lines.crlf:
        lines = [l[:-1] if i < len(breaks) else l for i, l in enumerate(lines)]
    return lines, final_nl, bom


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_base(base_dir):
    """Every .cs file of the decompile: {relative path: lines} plus an index line text -> [(file, index)]."""
    files, index = {}, {}
    for d, _, names in os.walk(base_dir):
        for n in sorted(names):
            if not n.endswith(".cs"):
                continue
            p = os.path.join(d, n)
            rel = os.path.relpath(p, base_dir).replace("\\", "/")
            lines = read_lines(p)[0]
            files[rel] = lines
            for i, line in enumerate(lines):
                index.setdefault(line, []).append((rel, i))
    return files, index


def encode(target_lines, files, index, max_cands=400):
    """Greedy: at each target line take the longest run of the decompile that matches from there (continuing the last
    run when it is as long), else write the line out. Lines that occur very often ({, }, blank) are matched only by
    continuing or extending a run found from a rarer line, or copied as a single line from their first occurrence."""
    ops, i, n = [], 0, len(target_lines)
    prev = None  # (file, next index) after the last copy
    while i < n:
        line = target_lines[i]
        cands = index.get(line)
        if not cands:
            ops.append(("+", line)); prev = None; i += 1
            continue
        best = None
        tried = cands if len(cands) <= max_cands else []
        if prev and prev[1] < len(files[prev[0]]) and files[prev[0]][prev[1]] == line:
            tried = [prev] + tried
        if not tried:
            tried = cands[:1]
        for f, j in tried:
            bl = files[f]
            k = 0
            while i + k < n and j + k < len(bl) and bl[j + k] == target_lines[i + k]:
                k += 1
            if best is None or k > best[2]:
                best = (f, j, k)
        f, j, k = best
        if ops and ops[-1][0] == "=" and ops[-1][1] == f and ops[-1][2] + ops[-1][3] == j:
            ops[-1] = ("=", f, ops[-1][2], ops[-1][3] + k)
        else:
            ops.append(("=", f, j, k))
        prev = (f, j + k); i += k
    return [edit_op(ops, t, files) if op[0] == "+" else op for t, op in enumerate(ops)]


def edit_op(ops, t, files, around=40, min_piece=4):
    """A line of ours next to copied lines is usually an edit of a nearby decompiled line: if one shares enough text,
    write it as pieces of that line plus our characters, so none of the game's text is written out."""
    line = ops[t][1]
    before = next((o for o in reversed(ops[:t]) if o[0] == "="), None)
    after = next((o for o in ops[t + 1:] if o[0] == "="), None)
    cands = []
    for o, lo, hi in ((before, lambda o: o[2] + o[3] - around, lambda o: o[2] + o[3] + around),
                      (after, lambda o: o[2] - around, lambda o: o[2] + around)):
        if o:
            bl = files[o[1]]
            cands += [(o[1], j) for j in range(max(0, lo(o)), min(len(bl), hi(o)))]
    best = None
    for f, j in dict.fromkeys(cands):
        sm = difflib.SequenceMatcher(None, files[f][j], line, autojunk=False)
        got = sum(b.size for b in sm.get_matching_blocks() if b.size >= min_piece)
        if got and (best is None or got > best[0]):
            best = (got, f, j, sm)
    if best is None or best[0] < 8:
        return ops[t]
    _, f, j, sm = best
    pieces, at = [], 0
    for b in sm.get_matching_blocks():
        if b.size < min_piece:
            continue
        if b.b > at:
            pieces.append(line[at:b.b])
        pieces.append([b.a, b.size])
        at = b.b + b.size
    if at < len(line):
        pieces.append(line[at:])
    return ("~", f, j, pieces)


def make(a):
    files, index = load_base(a.base)
    for target in a.targets:
        rel = target.replace("\\", "/")
        lines, final_nl, bom = read_lines(os.path.join(a.root, rel))
        ops = encode(lines, files, index)
        used = sorted({op[1] for op in ops if op[0] in "=~"})
        out = os.path.join(a.out, rel + ".ypatch")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as w:
            w.write(f"{MAGIC}\n")
            w.write(f"target {rel}\n")
            w.write(f"final-newline {int(final_nl)}\n")
            w.write(f"bom {int(bom)}\n")
            w.write(f"eol {'crlf' if read_lines.crlf else 'lf'}\n")
            for u in used:
                w.write(f"base {u} {sha(os.path.join(a.base, u))}\n")
            w.write("ops\n")
            for op in ops:
                if op[0] == "=":
                    w.write(f"= {op[1]} {op[2] + 1} {op[3]}\n")
                elif op[0] == "~":
                    w.write(f"~ {op[1]} {op[2] + 1} {json.dumps(op[3], ensure_ascii=False)}\n")
                else:
                    w.write(f"+ {op[1]}\n")
        ours = sum(1 for op in ops if op[0] == "+"); edited = sum(1 for op in ops if op[0] == "~")
        print(f"{rel}: {len(lines)} lines, {edited} edited, {ours} ours")


def parse(path):
    with open(path, encoding="utf-8", newline="") as f:  # newline="": a CR inside one of our lines stays text
        text = f.read().split("\n")
    if text[0] != MAGIC:
        raise ValueError(f"{path}: not a ypatch")
    p = {"bases": {}, "ops": []}
    k = 1
    while text[k] != "ops":
        key, _, rest = text[k].partition(" ")
        if key == "target":
            p["target"] = rest
        elif key == "final-newline":
            p["final_nl"] = rest == "1"
        elif key == "bom":
            p["bom"] = rest == "1"
        elif key == "eol":
            p["eol"] = "\n" if rest == "lf" else "\r\n"
        elif key == "base":
            name, h = rest.rsplit(" ", 1)
            p["bases"][name] = h
        k += 1
    for line in text[k + 1:]:
        if line.startswith("= "):
            name, start, count = line[2:].rsplit(" ", 2)
            p["ops"].append(("=", name, int(start) - 1, int(count)))
        elif line.startswith("~ "):
            name, start, pieces = line[2:].split(" ", 2)
            p["ops"].append(("~", name, int(start) - 1, json.loads(pieces)))
        elif line.startswith("+ ") or line == "+":
            p["ops"].append(("+", line[2:]))
    return p


def patch_files(patches_dir):
    for d, _, names in os.walk(patches_dir):
        for n in sorted(names):
            if n.endswith(".ypatch"):
                yield os.path.join(d, n)


def apply(a):
    """Rebuild every target. Checks every base file's hash first and writes nothing if any differs."""
    patches = [parse(p) for p in patch_files(a.patches)]
    need = {}
    for p in patches:
        need.update(p["bases"])
    bad = []
    for name, h in sorted(need.items()):
        path = os.path.join(a.base, name)
        if not os.path.exists(path):
            bad.append(f"missing {name}")
        elif sha(path) != h:
            bad.append(f"changed {name}")
    if bad:
        print("The decompile doesn't match the one these patches were made from (a different game version or "
              f"ilspycmd version): {len(bad)} files, e.g. " + "; ".join(bad[:5]), file=sys.stderr)
        return 2
    cache = {}
    for p in patches:
        out = []
        for op in p["ops"]:
            if op[0] == "=":
                if op[1] not in cache:
                    cache[op[1]] = read_lines(os.path.join(a.base, op[1]))[0]
                out.extend(cache[op[1]][op[2]:op[2] + op[3]])
            elif op[0] == "~":
                if op[1] not in cache:
                    cache[op[1]] = read_lines(os.path.join(a.base, op[1]))[0]
                src = cache[op[1]][op[2]]
                out.append("".join(src[x[0]:x[0] + x[1]] if isinstance(x, list) else x for x in op[3]))
            else:
                out.append(op[1])
        dest = os.path.join(a.root, p["target"])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        eol = p.get("eol", "\r\n")
        body = eol.join(out) + (eol if p["final_nl"] else "")
        with open(dest, "wb") as w:
            w.write((b"\xef\xbb\xbf" if p.get("bom") else b"") + body.encode("utf-8"))
    print(f"rebuilt {len(patches)} files from {len(need)} decompiled files")
    return 0


def stats(a):
    lines = new = edited = chars = 0
    for path in patch_files(a.patches):
        for op in parse(path)["ops"]:
            if op[0] == "=":
                lines += op[3]
            elif op[0] == "~":
                lines += 1; edited += 1; chars += sum(len(x) for x in op[3] if isinstance(x, str))
            else:
                lines += 1; new += 1; chars += len(op[1])
    print(f"{lines} lines: {lines - new - edited} copied, {edited} edited, {new} new; {chars} characters written out")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "decompiled", "YomiRulesAssembly")
PATCHES = os.path.join(ROOT, "patches")
FASTAI = ["src/Yomi.Headless/FastAI/ComboAI.cs", "src/Yomi.Headless/FastAI/ComboMoveAI.cs", "src/Yomi.Headless/FastAI/OpenerAI.cs"]


def targets():
    """Every source rebuilt from the decompile: src/YomiRules/*.cs and the Hard AI port. These are git-ignored."""
    d = os.path.join(ROOT, "src", "YomiRules")
    return sorted(f"src/YomiRules/{n}" for n in os.listdir(d) if n.endswith(".cs")) + \
        [t for t in FASTAI if os.path.exists(os.path.join(ROOT, t))]


def refresh(a):
    """Rewrite patches/ for the sources on disk (patches of deleted sources go too). Needs decompiled/ from setup."""
    if not os.path.isdir(BASE):
        print("No decompiled/YomiRulesAssembly: run python python/setup_game.py first.", file=sys.stderr)
        return 2
    have = set(targets())
    for path in list(patch_files(PATCHES)):
        if os.path.relpath(path, PATCHES).replace("\\", "/")[:-len(".ypatch")] not in have:
            os.remove(path); print(f"removed {path}")
    make(argparse.Namespace(base=BASE, out=PATCHES, root=ROOT, targets=sorted(have)))
    return 0


def check(a):
    """Rebuild every target into a temporary folder and compare with the sources on disk, byte for byte."""
    import tempfile, filecmp
    if not os.path.isdir(BASE):
        print("ypatch check: skipped (no decompiled/; run python/setup_game.py)")
        return 0
    have = set(targets())
    with tempfile.TemporaryDirectory() as tmp:
        if apply(argparse.Namespace(base=BASE, patches=PATCHES, root=tmp)):
            return 1
        made = {os.path.relpath(os.path.join(d, n), tmp).replace("\\", "/") for d, _, ns in os.walk(tmp) for n in ns}
        stale = sorted(t for t in have | made if t not in have or t not in made or
                       not filecmp.cmp(os.path.join(ROOT, t), os.path.join(tmp, t), shallow=False))
    if stale:
        print(f"patches/ is stale for {len(stale)} files (e.g. {', '.join(stale[:3])}): run python python/ypatch.py refresh "
              "and commit patches/", file=sys.stderr)
        return 1
    print(f"patches/ rebuilds all {len(have)} sources exactly")
    return 0


def main_args(argv):
    ap = argparse.ArgumentParser(prog="ypatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--base", required=True); m.add_argument("--out", default="patches")
    m.add_argument("--root", default="."); m.add_argument("targets", nargs="+")
    p = sub.add_parser("apply"); p.add_argument("--base", required=True); p.add_argument("--patches", default="patches")
    p.add_argument("--root", default=".")
    s = sub.add_parser("stats"); s.add_argument("--patches", default="patches")
    sub.add_parser("refresh"); sub.add_parser("check")
    a = ap.parse_args(argv)
    return {"make": make, "apply": apply, "stats": stats, "refresh": refresh, "check": check}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main_args(sys.argv[1:]))
