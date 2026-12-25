"""Copies the results of a Mac used by hand to the desktop's shared folder, when that folder is connected in Finder (docs/mac.md).

  bash run.sh send        what is not there yet; the speed test and the jobs do the same when they finish

It only looks for the folder macOS shows as /Volumes/mac-results (YOMI_SHARE names another); it connects to nothing and knows no address or
password. A result always stays in this folder too, so a missing or broken connection loses nothing.
"""
import glob, os, shutil, sys

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def share():
    """The connected folder, or None. macOS adds -1, -2 when an old connection still holds the name."""
    named = os.environ.get("YOMI_SHARE")
    found = [named] if named else sorted(glob.glob("/Volumes/mac-results*"))
    return next((d for d in found if os.path.isdir(d)), None)


def send(root=ROOT, to=None):
    """Copy every speed test, tuning, profile, error report and finished job the share lacks. Never raises: the result is safe here. Returns the names copied."""
    files = sorted(glob.glob(os.path.join(root, "speedtest-*.json")) + glob.glob(os.path.join(root, "profile-*.json")) + glob.glob(os.path.join(root, "error-*.txt")) + glob.glob(os.path.join(root, "tune-*.json")) + glob.glob(os.path.join(root, "results", "*.zip")))
    to = to or share(); sent = []
    if not to:
        if files and sys.platform == "darwin":
            print("the shared folder is not connected: connect to it in Finder (Cmd+K), then  bash run.sh send", flush=True)
        return sent
    for f in files:
        name = os.path.basename(f); dest = os.path.join(to, name)
        try:
            if os.path.exists(dest) and os.path.getsize(dest) == os.path.getsize(f):
                continue
            shutil.copyfile(f, dest + ".part"); os.replace(dest + ".part", dest)   # a half-copied file never has the real name
            sent.append(name); print(f"copied to the shared folder: {name}", flush=True)
        except OSError as e:
            print(f"could not copy {name} to {to} ({e}); it is still in {os.path.dirname(f)}. Try  bash run.sh send  later", flush=True)
    return sent


if __name__ == "__main__":
    if not send() and share():
        print("nothing new to copy")
