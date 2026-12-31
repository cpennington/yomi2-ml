"""Builds the compact rules engine on the Mac when the desktop's shared folder holds another one than the Mac uses (docs/mac.md). mac_run.py calls it before each job.

The engine is not part of this repository or of the package. engine/ in the shared folder is its own delivery: rev (its version, written last), hub (the hash of the package's
bin/Yomi.Headless.dll it belongs to, optional: without that program installed here it waits, since the two must change together; bin/Yomi.Headless is only the launcher, the same in every version), the source, recorded games, and build-mac.sh, which builds it, replays the games, and puts it
in place only if every one is the same; its report goes back to the shared folder. Without that folder nothing happens. A build that failed is tried again at the next start."""
import os, re, subprocess, sys, time

from mac_update import sha

FAILED = set()   # versions not tried again until the next start


def read(*path):
    try:
        with open(os.path.join(*path), encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def installed(root):
    """The version of the engine in place, or ""."""
    at = read(root, "data", "engine", "yomi2_engine.txt"); m = re.search(r"yomi2_engine-([0-9a-f]+)\.\w+$", at)
    return m.group(1) if m and os.path.exists(at) else ""


def due(root, share):
    """(the version to build or None, why it waits or None)."""
    d = os.path.join(share, "engine") if share else ""; rev = read(d, "rev") if d else ""
    if not re.fullmatch(r"[0-9a-f]{7,40}", rev) or rev in FAILED or rev == installed(root) or not os.path.exists(os.path.join(d, "build-mac.sh")):
        return None, None
    hub, program = read(d, "hub"), os.path.join(root, "bin", "Yomi.Headless.dll")
    if hub and not (os.path.exists(program) and hub == sha(program)):
        return None, f"the new rules engine {rev} waits for the package it belongs to"
    return rev, None


def build(root, share, say=lambda text: None, run=subprocess.run, mac=sys.platform == "darwin"):
    """Builds what is due. True: a new engine is in place. Never raises: without it the games run on as before."""
    rev, why = due(root, share) if mac else (None, None)
    if why and why not in FAILED:
        FAILED.add(why); print(f"{time.strftime('%H:%M')} {why}", flush=True)
    if not rev:
        return False
    print(f"{time.strftime('%H:%M')} building the new rules engine {rev} (about two minutes)", flush=True); say("building the rules engine")
    try:
        code = run(["bash", os.path.join(share, "engine", "build-mac.sh")], cwd=root, timeout=1800, stdin=subprocess.DEVNULL).returncode
        ok, end = code == 0 and installed(root) == rev, f"exit code {code}"
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, end = False, type(e).__name__
    if not ok:
        FAILED.add(rev)
    print(f"{time.strftime('%H:%M')} " + ("the new rules engine is in place" if ok else f"the rules engine was not built ({end}); the jobs go on without it, and the next start tries again"), flush=True)
    return ok
