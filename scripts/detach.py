"""Start the dashboard so it outlives whatever started it (a terminal, a Claude session, a tool shell): detached, in its own process group, and outside the
caller's job object when the job allows breakaway (Windows kills a job's children when the job ends; that is how the dashboard died on 2026-12-16 09:26).
    python scripts/detach.py <pidfile> <out> <err> -- <command...>   prints the pid"""
import os, subprocess, sys

i = sys.argv.index("--")
pidfile, out, err, cmd = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[i + 1:]
flags = 0x00000008 | 0x00000200   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
for extra in (0x01000000, 0):     # CREATE_BREAKAWAY_FROM_JOB, if the job allows it
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=open(out, "ab"), stderr=open(err, "ab"), creationflags=flags | extra)
        break
    except OSError:
        p = None
if p is None:
    sys.exit("could not start " + " ".join(cmd))
open(pidfile, "w").write(str(p.pid))
print(p.pid)
