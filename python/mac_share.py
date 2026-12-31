"""Copies the results of a Mac used by hand to the desktop's shared folder, when that folder is connected in Finder (docs/mac.md).

  bash run.sh send        what is not there yet; the speed test and the jobs do the same when they finish

It looks for the folder macOS shows as /Volumes/mac-results (YOMI_SHARE names another). While that is connected, its address is noted in .share here,
which stays on this Mac; when it is not, connect() asks macOS to connect to it again. The password is macOS's business (the Keychain): nothing here
sees it. A result always stays in this folder too, so a missing or broken connection loses nothing.
"""
import glob, os, re, shutil, socket, subprocess, sys, threading, time, urllib.parse

ROOT = os.environ.get("YOMI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_look = {"t": None}


def stuck():
    """Is a look at the folder still waiting for an answer?"""
    return _look["t"] is not None and _look["t"].is_alive()


def share(wait=20):
    """The connected folder, or None. macOS adds -1, -2 when an old connection still holds the name.
    Looked at on a thread: when the desktop went away (it slept), a call on the folder can hang, and must not take a watch with it."""
    if stuck():
        return None
    got = []

    def look():
        named = os.environ.get("YOMI_SHARE")
        found = [named] if named else sorted(glob.glob("/Volumes/mac-results*"))
        got.append(next((d for d in found if os.path.isdir(d)), None))
    _look["t"] = threading.Thread(target=look, daemon=True); _look["t"].start(); _look["t"].join(wait)
    return got[0] if got else None


def address(mounts, folder):
    """smb://user@host/name of a connected folder, from what `mount` prints, or None. Never with a password. Pure."""
    m = re.search(r"^//(\S+) on " + re.escape(folder) + r" \(smbfs\b", mounts, re.M)
    return m and "smb://" + re.sub(r":[^@/]*@", "@", m.group(1))


def remember(root=ROOT):
    """Note where the connected folder is, for connect()."""
    d = share()
    if sys.platform != "darwin" or not d or os.environ.get("YOMI_SHARE"):
        return
    try:
        url = address(subprocess.run(["mount"], capture_output=True, text=True, timeout=20).stdout, d); f = os.path.join(root, ".share")
        if url and not (os.path.exists(f) and open(f, encoding="utf-8").read() == url):
            with open(f, "w", encoding="utf-8") as g:
                g.write(url)
    except (OSError, subprocess.TimeoutExpired):
        pass


def answers(url, timeout=3):
    """Does the desktop answer? Asked first, because macOS puts an error window on the screen for a server that does not. None: cannot tell (a Bonjour name)."""
    u = urllib.parse.urlsplit(url)
    if "._smb._tcp" in (u.hostname or ""):
        return None
    try:
        socket.create_connection((u.hostname, u.port or 445), timeout).close(); return True
    except (OSError, ValueError):
        return False


def mount(url):
    """As Finder's Cmd+K does. Without a saved password macOS shows its window and this waits for it. Returns why it failed, or None."""
    try:
        r = subprocess.run(["osascript", "-e", "on run argv", "-e", "mount volume (item 1 of argv)", "-e", "end run", url], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "no answer in two minutes"
    code = re.search(r"\((-?\d+)\)\s*$", r.stderr)   # only the number: the text may hold the address
    return None if r.returncode == 0 else f"macOS error {code.group(1) if code else r.returncode}"


_tries = {"failed": 0, "next": 0.0}
_connecting, _sending = threading.Lock(), threading.Lock()   # a watch does both from its loop and, during a run, from the thread of its status line


def connect(root=ROOT, by_hand=False):
    """As _connect; None at once while another thread is at it."""
    if not _connecting.acquire(blocking=False):
        return None
    try:
        return _connect(root, by_hand)
    finally:
        _connecting.release()


def _connect(root, by_hand):
    """The connected folder, connected again where needed, or None. by_hand: the user is there, so it says what it does and always tries.
    Otherwise (a watch) a failed try is followed by a longer and longer wait, and the third by none until the next start: each may leave a window on the screen."""
    d = share()
    if d:
        remember(root); _tries.update(failed=0, next=0.0); return d
    if sys.platform != "darwin" or os.environ.get("YOMI_SHARE"):
        return None
    if stuck():   # macOS still holds the old connection: it answers again or macOS drops it, and then this connects
        if by_hand:
            print("the shared folder does not answer: eject it in Finder, then try again", flush=True)
        return None
    try:
        url = open(os.path.join(root, ".share"), encoding="utf-8").read().strip()
    except OSError:
        return None   # never connected while this version ran
    if not by_hand and (_tries["failed"] >= 3 or time.time() < _tries["next"]):
        return None
    up = answers(url)
    if up is False or (up is None and not by_hand):
        if by_hand:
            print("the desktop does not answer, so the shared folder stays disconnected (is it on, and on the same network?)", flush=True)
        return None
    print(f"{time.strftime('%H:%M')} connecting to the shared folder", flush=True)
    why = mount(url); d = share()
    if d:
        _tries.update(failed=0, next=0.0); return d
    _tries["failed"] += 1; _tries["next"] = time.time() + 600 * 2 ** _tries["failed"]
    print(f"could not connect ({why or 'the folder did not appear'}): connect in Finder (Cmd+K), and let it save the password in the Keychain", flush=True)
    return None


def send(root=ROOT, to=None):
    """As _send, one at a time."""
    if not _sending.acquire(timeout=300):
        return []
    try:
        return _send(root, to)
    finally:
        _sending.release()


def _send(root, to):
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
    if not send(to=connect(by_hand=True)) and share():
        print("nothing new to copy")
