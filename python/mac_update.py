"""Updates the package on a Mac from the desktop's shared folder, when that is connected (docs/mac.md). run.sh calls it before everything else.

update/ in the shared folder holds the whole package and files.json, the hash of each file (python/mac_package.py --send writes it). Files that differ are
copied here, checked against their hash and only then put in place, all or none. Results, training state and the Python environment are not touched, and
nothing is deleted. It first connects the folder again if it was connected before (mac_share.connect). Exit code 10: something changed, so run.sh starts again.
"""
import hashlib, json, os, re, shutil, sys

import mac_share

PARTS = ("bin", "python", "dumps", "jobs", "nets", "refs", "data")   # what a package consists of, besides files at its top


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def allowed(rel):
    """Only a package's own files, inside the folder."""
    parts = rel.split("/")
    if "\\" in rel or ":" in rel or any(p in ("", ".", "..") for p in parts):
        return False
    return rel in ("run.sh", "requirements.txt", "yomi2.sln") if len(parts) == 1 else parts[0] in PARTS


def update(root, src):
    """The files changed. Raises OSError or ValueError, with nothing changed, if the update cannot be read whole."""
    with open(os.path.join(src, "files.json"), encoding="utf-8") as f:
        files = json.load(f)["files"]
    bad = [r for r in files if not allowed(r) or not re.fullmatch(r"[0-9a-f]{64}", files[r])]
    if bad:
        raise ValueError(f"unexpected file in the update: {bad[0]}")
    at = lambda r: os.path.join(root, *r.split("/"))
    todo = [r for r in files if not os.path.exists(at(r)) or (sha(at(r)) != files[r] and not (r == "bin/Yomi.Headless" and signed(root, files)))]
    new = []
    try:
        for r in todo:
            os.makedirs(os.path.dirname(at(r)), exist_ok=True); shutil.copyfile(os.path.join(src, *r.split("/")), at(r) + ".new"); new.append(r)
            if sha(at(r) + ".new") != files[r]:
                raise ValueError(f"{r} did not arrive whole")
        for r in new:
            os.replace(at(r) + ".new", at(r))
    finally:
        for r in new:
            if os.path.exists(at(r) + ".new"):
                os.remove(at(r) + ".new")
    if "bin/Yomi.Headless" in files:
        with open(os.path.join(root, ".engine"), "w") as f:
            f.write(files["bin/Yomi.Headless"])
    return new


def signed(root, files):
    """run.sh signs the engine here, which changes its hash: .engine remembers which one it was made from."""
    try:
        return open(os.path.join(root, ".engine")).read() == files.get("bin/Yomi.Headless")
    except OSError:
        return False


def main():
    share = mac_share.connect(by_hand=True); src = share and os.path.join(share, "update")
    if not src or not os.path.exists(os.path.join(src, "files.json")):
        if "--say" in sys.argv:
            print("no update found: is the shared folder connected in Finder (Cmd+K)?")
        return 0
    try:
        got = update(mac_share.ROOT, src)
    except (OSError, ValueError, KeyError) as e:
        print(f"no update: {e}; going on with the files here", flush=True); return 0
    if got:
        print(f"updated {len(got)} files from the shared folder: {', '.join(got[:6])}{' ...' if len(got) > 6 else ''}", flush=True); return 10
    if "--say" in sys.argv:
        print("already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
