"""The league's pinned training code: the python/ modules that league stages run, i.e. the import closure of the
scripts that the supervisor (python/yomi/supervisor.py), arm.sh and the spec scripts start from the pinned copy (data/code/<hash>/python).

    python python/pinned.py          # prints the file names, one per line (the supervisor (python/yomi/supervisor.py) code_check copies these)

Only these files are hashed and smoke-tested, so editing the dashboard, a mini-game script or an analysis tool does
not start a smoke test. A module the stages load some other way than `import` must be listed in ROOTS.
"""
import ast, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = ["league_two_pop", "loop_league", "full_stream", "panel", "ladder", "char_breakdown", "early_check", "shared_exploiter", "one_process"]   # shared_exploiter: run by the supervisor between island rounds (2026-12-15)


def closure(roots=ROOTS, d=HERE):
    """File names (relative to python/) the roots need: the modules they import and, from the `yomi` package, only the modules they name."""
    mods = {f[:-3] for f in os.listdir(d) if f.endswith(".py")}
    seen, files, todo = set(), set(), list(roots)

    def add_pkg(mod):   # "yomi.db" or ("yomi", ["db"]): the package's __init__ and the named modules
        pkg = mod[0]
        if os.path.exists(os.path.join(d, pkg, "__init__.py")):
            files.add(f"{pkg}/__init__.py")
            for sub in mod[1]:
                if os.path.exists(os.path.join(d, pkg, sub + ".py")) and f"{pkg}/{sub}.py" not in files:
                    files.add(f"{pkg}/{sub}.py"); todo.append(f"{pkg}/{sub}")
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        path = os.path.join(d, m + ".py")
        if "/" not in m and m not in mods:
            continue
        for n in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            if isinstance(n, ast.Import):
                for a in n.names:
                    parts = a.name.split(".")
                    if len(parts) > 1:
                        add_pkg((parts[0], [parts[1]]))
                    else:
                        todo.append(parts[0])
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                parts = n.module.split(".")
                if len(parts) == 1 and os.path.isdir(os.path.join(d, parts[0])):
                    add_pkg((parts[0], [a.name for a in n.names]))
                elif len(parts) > 1:
                    add_pkg((parts[0], [parts[1]]))
                else:
                    todo.append(parts[0])
        if "/" not in m:
            files.add(m + ".py")
    return sorted(files)


if __name__ == "__main__":
    missing = [r for r in ROOTS if not os.path.exists(os.path.join(HERE, r + ".py"))]
    if missing:
        sys.exit(f"missing roots: {missing}")
    sys.stdout.buffer.write(("\n".join(closure()) + "\n").encode())   # LF only: bash word-splits it
