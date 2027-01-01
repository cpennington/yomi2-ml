"""The league supervisor (ported from the bash scripts/league.sh on 2026-12-13, which was retired on 2026-12-18; its header is in docs/supervisor-design.md):
island rounds one at a time, least settled island first, the test queue between passes, until data/full/STOP exists.

    python -m yomi supervise                 # the real thing (what python python/trainctl.py start will run once it is switched)
    python -m yomi supervise --dry-run       # one look at the current state: what it would run next and with which command; touches nothing
                                             #   (compares that command with the league_two_pop.py process that is running now)

Read docs/supervisor-design.md for the design (rounds, pools, pinned code, queue, hooks, disk guard). Differences: the round counter and the plan come
from the run database (yomi.db / yomi.planner) in-process, registry pools come from python/registry.py directly, and everything runs with the same
working directory, environment and relative paths the bash version used. Test-queue jobs are still shell scripts (run with bash) and so are the
three job_*.sh helpers; those port later.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
import registry                      # noqa: E402
import one_process                   # noqa: E402
import standby                       # noqa: E402
import ddspan                        # noqa: E402  Datadog APM spans, off unless data/full/DDTRACE exists
from yomi import db as yomidb        # noqa: E402
from yomi import planner             # noqa: E402

F = os.environ.get("YOMI_F", "data/full")   # the data folder (a test points it at a scratch folder)
CODE = "data/code"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")   # absolute: Windows resolves a relative program against the wrong folder when cwd is passed
SELF = os.path.abspath(__file__)
WATCH = [SELF, planner.__file__, os.path.join(os.path.dirname(SELF), "db.py"), registry.__file__, standby.__file__, one_process.__file__]   # 2026-12-21: what this process has loaded and plans with; a change to any restarts it


def _git_bash():
    """Git's bash, by absolute path. A bare "bash" resolves to C:\\Windows\\System32\\bash.exe (WSL) first, because Windows searches System32 before
    PATH: from 2026-12-13 to 2026-12-14 queue jobs, hooks and job_done.sh ran in WSL, where the cd to the repo fails (arms exited 1, no job results)."""
    for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"):
        if os.path.exists(p):
            return p
    return shutil.which("bash") or "bash"


BASH = _git_bash()


def gl(pattern):
    """glob with forward slashes (bash, which runs the queue jobs and hooks, drops backslashes)."""
    return sorted(x.replace("\\", "/") for x in glob.glob(pattern))


def lastpop(I):
    return "m3" if I == "L" else "reader"   # the last population trained in an island's round (L has m1 m2 m3)


class Supervisor:
    def __init__(self, dry=False):
        os.chdir(ROOT)
        self.dry = dry
        self.log_path = f"{F}/league-py-dry.log" if dry else f"{F}/league.log"
        self.self_mtime = max(os.path.getmtime(p) for p in WATCH)
        self.env = dict(os.environ, YOMI_HUB_TF32="1", YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_ROOT=ROOT.replace("\\", "/"))
        self.base = registry.BASE

    # ---- small helpers
    def say(self, msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def stop(self):
        return os.path.exists(f"{F}/STOP")

    def pyd(self):
        try:
            return open(f"{CODE}/current.txt").read().strip() or "python"
        except OSError:
            return "python"

    def free_gb(self):
        return shutil.disk_usage(ROOT).free // 2**30

    pool = None

    def warm(self):
        """Has a process with torch loaded waiting for the next program (python/standby.py, 2026-12-31), while data/full/STANDBY exists and training is not paused (its memory is for the game then); {YOMI_STANDBY: its folder}."""
        if self.dry:
            return {}
        try:
            if os.path.exists(f"{F}/PAUSE") or not os.path.exists(f"{F}/STANDBY") or os.path.exists(f"{F}/ONEPROCESS"):
                if self.pool: self.pool.empty()
                return {}
            self.pool = self.pool or standby.Pool(f"{F}/standby-pool", self.env); self.pool.fill()
            return {standby.KEY: os.path.abspath(self.pool.folder)}
        except Exception as e:
            self.say(f"standby: not started ({e!r})")
            return {}

    room = None

    def one(self):
        """The process that runs turns, panel and tournament (python/one_process.py, 2026-12-31), started if it is not there, while data/full/ONEPROCESS exists and training is not paused; else None."""
        if self.dry:
            return None
        try:
            if os.path.exists(f"{F}/PAUSE") or not os.path.exists(f"{F}/ONEPROCESS") or not os.path.exists(f"{self.pyd()}/one_process.py"):
                if self.room: self.room.empty()
                return None
            self.room = self.room or one_process.Room(f"{F}/one-process", self.env); self.room.fill(f"{self.pyd()}/one_process.py")
            return self.room
        except Exception as e:
            self.say(f"one process: not started ({e!r})")
            return None

    def run(self, cmd, log=None, env=None, check_stop=False, job=None, warm=False, room=False):
        """Run a command in the repo, output appended to `log`; returns the exit code. A dry run only says what it would do.
        warm: by the process that waits with torch loaded, if there is one; then the next one loads. room: by the one that stays, if there is one (one).
        job: a test-queue job id: its output is not written to a file but streamed into the database (table job_log, the last 200 lines)."""
        if self.dry:
            self.say("DRY RUN would run: " + " ".join(cmd) + (f" >> {log}" if log else ""))
            return 0
        proc = r.hand_over(cmd, env or self.env, log) if room and (r := self.one()) else None
        if proc is None and warm:
            proc = standby.hand_over(self.warm().get(standby.KEY), cmd, env or self.env, log, append=True)
            if proc is not None: self.warm()
        out = open(log, "a", encoding="utf-8") if log and not job and proc is None else None
        try:
            proc = proc or subprocess.Popen(cmd, cwd=ROOT, env=env or self.env, stdout=subprocess.PIPE if job else out,
                                    stderr=subprocess.STDOUT if (out or job) else None, text=bool(job), encoding="utf-8" if job else None, errors="replace" if job else None)
            pump = self.pump_job_log(proc, job) if job else None
            tick = 0
            while True:   # a round runs for hours: watch the disk meanwhile (2026-12-13: the guard only ran between rounds and D: filled up mid-round)
                try:
                    rc = proc.wait(timeout=10)
                    if pump:
                        pump.join(timeout=30); pump.flush()
                    return rc
                except subprocess.TimeoutExpired:
                    tick += 1
                    if not job:
                        self.warm()   # the stage has taken the one that waited
                    if tick % 6 == 0:
                        self.disk_watch()
        finally:
            if out:
                out.close()

    def pump_job_log(self, proc, job):
        """Read a queue job's output line by line into the database (job_log) while it runs, so the dashboard shows its tail."""
        import threading
        lines, last = [], [0.0]

        def flush():
            try:
                yomidb.set_job_log(job, lines)
            except Exception as e:
                print("job log not stored:", e, flush=True)

        def read():
            for line in proc.stdout:
                lines.append(line.rstrip("\r\n")[:400])
                if len(lines) > 400:
                    del lines[:200]
                if time.time() - last[0] > 3:
                    last[0] = time.time(); flush()
            flush()
        t = threading.Thread(target=read, daemon=True); t.start()
        t.flush = flush
        return t

    def prune_running(self):
        """A running stage's per-eval net copies (net-*.pt and net-*.belief.bin) except the newest five and any under five minutes old: they are scratch for the evaluation
        just made. ONLY exploiter stages (a fixed pool): a main's pool grows with its own net-*.pt files and plays them as "net vs past net" opponents (2026-12-18: the
        first version pruned every running stage and crashed island N's round 1 on a deleted net-00280.pt) (2026-12-18: they filled D: while only finished stages were cleaned). best, last and ema are kept."""
        now = time.time()
        for pat in ("league/r*-exploiter", "twopop2/r*-exploiter", "island?/r*-exploiter", "fresh/r*-exploiter", "zero/r*-exploiter", "seedE/r*-exploiter", "fork?/r*-exploiter", "adapt/r*-exploiter", "lm?/r*-exploiter", "gems8/r*-exploiter", "exab?/r*-exploiter"):
            for d in gl(f"{F}/{pat}"):
                if os.path.isfile(f"{d}/last.pt") or not os.path.isdir(d):
                    continue
                fs = sorted(gl(f"{d}/net-*.pt"), key=os.path.getmtime)
                for f in fs[:-5]:
                    try:
                        if now - os.path.getmtime(f) > 300:
                            os.remove(f)
                            b = f[:-3] + ".belief.bin"
                            if os.path.exists(b):
                                os.remove(b)
                    except OSError:
                        pass

    def disk_watch(self):
        """During a stage: below 20 GB free delete the per-eval copies (net-*, ema-0*) and hub caches of every stage, as the guard does between rounds;
        below 6 GB hold training (data/full/PAUSE) instead of letting writes fail."""
        try:
            g = self.free_gb()
            self.prune_running()   # always: a running stage writes a net copy every 10 iterations (about 33 MB each, 3 GB in 12 minutes on the fast stages)
            if g >= 20:
                return
            n = 0   # only folders of FINISHED stages (they hold last.pt): the running stage's hub folder and checkpoints are in use (2026-12-13: removing its _hub crashed a stage)
            for pat in ("league/r*", "twopop2/r*", "island?/r*", "fresh/r*", "zero/r*", "seedE/r*", "fork?/r*", "adapt/r*", "lm?/r*", "gems8/r*", "exab?/r*", "exp/*", "xexp/e*-g*-c*"):   # xexp: the shared exploiters' chunks (2026-12-17: their per-eval copies were never cleaned, 1 GB a chunk)
                for d in gl(f"{F}/{pat}"):
                    if not os.path.isfile(f"{d}/last.pt"):
                        continue
                    if "/xexp/" in d.replace("\\", "/") and any(time.time() - os.path.getmtime(x) < 1200 for x in gl(f"{d}/*")):
                        continue   # a chunk that is still being written (last.pt is saved during the run)
                    for f in gl(f"{d}/net-*") + gl(f"{d}/ema-0*"):
                        try:
                            os.remove(f); n += 1
                        except OSError:
                            pass
                    shutil.rmtree(f"{d}/_hub", ignore_errors=True)
            g2 = self.free_gb()
            self.say(f"disk watch: {g} GB free, removed {n} per-eval copies, now {g2} GB")
            if g2 < 6 and not os.path.exists(f"{F}/PAUSE"):
                open(f"{F}/PAUSE", "w").write("")
                self.say(f"disk watch: only {g2} GB free, training paused (free space on D:, then: python python/trainctl.py resume)")
        except Exception as e:   # never let the watcher kill the supervisor
            print("disk watch failed:", e, flush=True)

    def catalog(self):
        if self.dry:
            return
        try:
            yomidb.catalog()
        except Exception as e:
            self.say(f"database catalog failed: {e!r}")

    def island(self, I, key):
        return registry.ISLANDS[I].get(key)

    def next_round(self, I):
        d, first, pop = self.island(I, "dir"), self.island(I, "first"), lastpop(I)
        return yomidb.next_round(d, first, pop)   # from the database; a failure stops the pass (and is retried) rather than guessing from files

    def plan(self, cands):
        return planner.plan_order(cands, "db")

    # ---- disk guard and pinned code
    _tidy = None

    def disk_guard(self):
        if not self.dry and F == "data/full" and (self._tidy is None or self._tidy.poll() is not None):   # beside the next stage's start (2026-12-31, speed: 2.5 s before each); waited for only when space is short
            self._tidy = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts/tidy.ps1"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000)
        g = self.free_gb()
        if g < 20 and self._tidy is not None:
            self._tidy.wait(); g = self.free_gb()
        if g < 20:
            self.say(f"disk: {g} GB free, deleting per-eval checkpoints and hub caches")
            if not self.dry:
                for pat in ("league/r*/net-*", "twopop2/r*/net-*", "island?/r*/net-*", "fresh/r*/net-*", "zero/r*/net-*", "seedE/r*/net-*", "fork?/r*/net-*", "adapt/r*/net-*", "lm?/r*/net-*", "gems8/r*/net-*", "exab?/r*/net-*",
                            "exp/*/net-*.pt", "exp/*/ema-*.pt", "xexp/e*-g*-c*/net-*"):
                    for f in glob.glob(f"{F}/{pat}"):
                        os.remove(f)
                for pat in ("league", "twopop2", "island?", "fresh", "zero", "seedE", "fork?", "adapt", "lm?", "gems8", "exab?"):
                    for d in glob.glob(f"{F}/{pat}/r*/_hub") + glob.glob(f"{F}/exp/*/_hub"):
                        shutil.rmtree(d, ignore_errors=True)
            g = self.free_gb(); self.say(f"disk: {g} GB free after cleanup")
        if g < 10:
            self.say(f"disk: only {g} GB free, stopping (free space on D:, then: python python/trainctl.py start)")
            if not self.dry:
                open(f"{F}/STOP", "w").write(f"disk full: {g} GB free\n")
            raise SystemExit(1)

    def code_check(self):
        """Stages run from data/code/<hash>/python, a copy of the files pinned.py lists; a changed copy passes a smoke test first."""
        import pinned
        files = pinned.closure()
        h = hashlib.md5(b"".join(open(f"python/{f}", "rb").read() for f in sorted(files))).hexdigest()[:10]
        cur = self.pyd()
        if cur == f"{CODE}/{h}/python" or os.path.exists(f"{CODE}/{h}.bad"):
            return
        if self.dry:
            self.say(f"DRY RUN: the pinned code changed ({h}); a real run would copy it and run the smoke test")
            return
        shutil.rmtree(f"{CODE}/{h}", ignore_errors=True)
        os.makedirs(f"{CODE}/{h}/python")
        for f in files:
            os.makedirs(os.path.dirname(f"{CODE}/{h}/python/{f}"), exist_ok=True)   # yomi/db.py and friends sit in a subfolder
            shutil.copy(f"python/{f}", f"{CODE}/{h}/python/{f}")
        last = sorted(d for d in glob.glob(f"{F}/twopop2/r*-reader-main") if os.path.exists(f"{d}/last.pt"))[-1]
        S = f"{F}/smoke/{h}"; shutil.rmtree(S, ignore_errors=True); os.makedirs(f"{F}/smoke", exist_ok=True)
        if os.path.exists(f"{F}/twopop2.reader-args"):
            shutil.copy(f"{F}/twopop2.reader-args", S + ".reader-args")
        if self.room: self.room.empty(wait=30)   # the smoke test gets the GPU's memory; new code needs a new process anyway
        self.say(f"code: python/ changed ({h}), smoke test (log: data/code/{h}.smoke.log)")
        env = dict(self.env, LEAGUE_TRAINER="full_stream.py", YOMI_EXE="auto")
        rc = self.run([PY, f"{CODE}/{h}/python/league_two_pop.py", "--init", last.replace("reader", "steady") + "/best.pt", "--init-reader", last + "/best.pt",
                       "--anchor", "--hub", "--workers", "24", "--games", "128", "--first-round", "1", "--rounds", "1", "--exploit-iters", "2",
                       "--main-iters", "3", "--eval-every", "1", "--eval-games", "16", "--h2h-games", "16", "--hard-frac", "0.1", "--oracle-from", "2515",
                       "--belief-aux", "0.5", "--precision", "bf16", "--pool", *self.base, "--out", S], log=f"{CODE}/{h}.smoke.log", env=env)
        if self.stop():
            shutil.rmtree(f"{CODE}/{h}", ignore_errors=True); return   # cut off by a stop: test again at the next start
        if rc == 0 and os.path.exists(f"{S}/r01-reader-main/last.pt"):
            open(f"{CODE}/current.txt", "w").write(f"{CODE}/{h}/python\n")
            if os.path.exists(f"{F}/CODE-WARNING"):
                os.remove(f"{F}/CODE-WARNING")
            shutil.rmtree(S, ignore_errors=True); shutil.rmtree(S + ".reader-args", ignore_errors=True)
            self.say(f"code: {h} passed, stages now run it")

        else:
            open(f"{CODE}/{h}.bad", "w").close()
            open(f"{F}/CODE-WARNING", "w").write(f"training code {h} (python/ as of {time.strftime('%F %T')}) failed its smoke test, so the league still runs {self.pyd()}; "
                                                 f"see data/code/{h}.smoke.log and data/full/smoke/{h}/*/train.log\n")
            self.say(f"code: {h} FAILED its smoke test (exit {rc}); still running {self.pyd()}")

    # ---- one island round
    def round_cmd(self, I, n):
        """The league_two_pop.py command line of island I's round n (the words the bash supervisor built)."""
        T = self.island(I, "dir"); N, L = f"{n:02d}", f"{n - 1:02d}"
        strong = registry.ISLANDS[I].get("elite") or (I != "L" and not registry.ISLANDS[I].get("fast_exploit") and not registry.ISLANDS[I].get("random_exploit"))   # islands that need the list of strong nets: for the pool (R, S) or for the exploiter's starts (all but P and Q)
        ef = f"{F}/elite/{I}.json"
        if strong:   # 2026-12-19 (Cale): the league by groups with an elite set from every island (python/elite.py, refreshed before the pool is read); shares: data/full/GROUPMIX
            if not self.dry:
                apart = registry.ISLANDS[I].get("apart"); registry.refresh(); near = registry.peer_mains(I)
                if near:   # 2026-12-26 (Cale): loops that train with each other: the strong nets are the others' mains
                    os.makedirs(os.path.dirname(ef), exist_ok=True); json.dump({"members": [{"path": p} for p in near]}, open(ef, "w"), indent=1)
                else:
                    self.run([PY, "-u", "python/elite.py", "select", "--out", ef, *(["--skip", *(registry.ISLANDS[x]["dir"] for x in apart)] if apart else []),
                              *(["--per-island", str(registry.ISLANDS[I]["elite_per"])] if registry.ISLANDS[I].get("elite_per") else [])], log=f"{F}/elite.log", env=dict(self.env, YOMI_ORACLE=""))
                    registry.refresh()
            try:
                mix = open(f"{F}/GROUPMIX").read().split()[0]
            except (OSError, IndexError):
                mix = "hard=0.11,elite=0.44,snap=0.15,recent=0.15,self=0.15"   # Hard as one more elite: the same share as each of the 4 elite nets drawn per iteration
        if self.dry or not strong:
            registry.refresh()   # the catalog, then the pool from the database (the islands with strong nets have just done it)
        pool = registry.pool_for(I, n, record=not self.dry)
        if registry.ISLANDS[I].get("loop"):   # 2026-12-24 (Cale): the alternating loop; its stages end when they have trained enough
            par = registry.history_dirs(I)
            try:   # 2026-12-25: data/full/CHAREXP names the islands ("U", "UWX") and the characters its exploiters attack one at a time ("U all", or "U BalBasBeta Troq ..."); without the file they attack the whole main
                ce = open(f"{F}/CHAREXP").read().split()
            except OSError:
                ce = []
            ce = ce[1:] if ce and I in ce[0] else []
            try:   # 2026-12-28 (Cale): data/full/TOGETHER names the islands whose main trains against several single-character exploiters at once: "X 4 0.3" = four, with 0.3 of the games; "W 1 0.3" = one at a time, but with a fixed 0.3; "X all 0.3" = cycles over the whole cast (2027-01-01); a line each
                tg = next((x for x in map(str.split, open(f"{F}/TOGETHER").read().splitlines()) if len(x) == 3 and I in x[0]), [])
            except OSError:
                tg = []
            tg = ["--together", tg[1], "--focus-share", tg[2]] if tg and ce else []
            try:   # 2026-12-29 (Cale): data/full/PEERCHARS names the loops ("UWX") whose main plays the attacked character also against the other loops' single-character exploiters
                pc = ["--peer-chars"] if I in open(f"{F}/PEERCHARS").read() else []
            except OSError:
                pc = []
            try:   # 2026-12-30 (Cale): data/full/CHARTURN gives a loop's single-character exploiters turns of another length: "W 200" = 200 iterations instead of 500; a line each
                ct = next((x for x in map(str.split, open(f"{F}/CHARTURN").read().splitlines()) if len(x) == 2 and I in x[0]), [])
            except OSError:
                ct = []
            ct = ["--char-turn-iters", ct[1]] if ct and ce else []
            try:   # 2027-01-01: data/full/COVER names the loops ("UWX") whose next rows take the characters they never attacked first; without the file the weakest, as before
                cv = ["--cover"] if ce and I in open(f"{F}/COVER").read() else []
            except OSError:
                cv = []
            return [PY, f"{self.pyd()}/loop_league.py", "--init", str(self.island(I, "seed")) if n == 1 else f"{T}/r{L}-reader-main/best.pt", "--round", str(n), "--pool", *pool, "--elite-list", ef,
                    *(["--group-own", *par] if par else []), *(["--char-exploiters", *ce] if ce else []), *tg, *pc, *ct, *cv, "--out", T,
                    "--trainer", "--hub", "--workers", "16", "--precision", "bf16", "--cap-loss", "--oracle-from", str(registry.public_inputs(I, n)), "--belief-aux", "0.5"]
        if I == "L":   # three mains from three random starts, one league, plus league exploiters
            B = f"{F}/randln"
            if n == 1:
                init = ["--init", f"{B}/net.pt", "--mains", f"m1={B}/net.pt", f"m2={B}2/net.pt", f"m3={B}3/net.pt"]
            else:
                init = ["--init", f"{B}/net.pt", "--mains"] + [f"m{k}={T}/r{L}-m{k}-main/best.pt" for k in (1, 2, 3)]
            init += ["--league-exploiters", "2"]
        elif n == 1 or (self.island(I, "seed") and n == self.island(I, "first")):   # J, K, M start at round 24 from L's mains
            init = ["--init", str(self.island(I, "seed"))]
        else:
            init = ["--init", f"{T}/r{L}-steady-main/best.pt", "--init-reader", f"{T}/r{L}-reader-main/best.pt"]
        pat, exi, mai, lra = ["--patience", "20", "--min-iters", "300"], 500, 1000, []   # exi: an exploiter chunk (2026-12-15: 500, was 400)
        if I in "EFGHIJKMNPQRSTV":   # new starts: fixed stages like D, own LR schedule from 3e-4
            pat, mai, lra = [], 500, ["--lr-sched", "3e-4,3e-5,6000", "--lr-file", f"data/full/lr-schedule-{I.lower()}.json"]
        if I in "JKMNPQRSTV":    # (N, 2026-12-17: E r23 continued, at the floor) L's mains continued: the learning rate stays where L's schedule ended (its floor, 3e-5)
            lra = ["--lr-sched", "3e-5,3e-5,1000", "--lr-file", f"data/full/lr-schedule-{I.lower()}.json"]
        if I == "L":      # three mains a round: the schedule runs over three times the iterations
            pat, mai, lra = [], 500, ["--lr-sched", "3e-4,3e-5,18000", "--lr-file", "data/full/lr-schedule-l.json"]
        if I == "D":      # D from round 18: warm LR restart (Cale 2026-12-10); fixed lengths
            pat, mai, lra = [], 500, ["--lr-sched", "3e-5,3e-5,1000", "--lr-file", "data/full/lr-schedule-d3.json"]
        anchor = ["--anchor"] if self.island(I, "anchor") is True else []
        extra = ["--cap-loss"]   # 2026-12-13: a game that reaches the move cap is a loss for both seats, on every island
        # 2026-12-13 (Cale): AlphaStar-style main exploiters on F (test) and L; 2026-12-15 on every island: a fresh random net trains in chunks against the current main,
        # is snapshotted into the pool at 70% or when stable (kept if >= 0.4), then reset to a new random net
        if not registry.ISLANDS[I].get("fast_exploit"):   # 2026-12-19: Q is the exception, the old per-round exploiters started from the main they attack (A/B against P)
            extra += ["--main-exploit-start", f"{F}/imitln/net.pt", "--exploit-init", "random", "--me-floor", "0.4"]
        if not registry.ISLANDS[I].get("fast_exploit") and os.path.exists(f"{self.pyd()}/exploit_rule.py"):   # the pinned copy has the variable rule (2026-12-16)
            extra += ["--exploit-rule", "variable"]
        if registry.ISLANDS[I].get("elite"):
            own = registry.ISLANDS[I]   # mix, picks: this island's own shares (V, 2026-12-26)
            extra += ["--group-mix", own.get("mix", mix), "--elite-list", ef, *(["--group-picks", own["picks"]] if own.get("picks") else [])]
        elif strong and os.path.exists(ef) and "def stalled" in open(f"{self.pyd()}/exploit_rule.py", encoding="utf-8").read():
            # 2026-12-21 (Cale): no more random starts. An exploiter that stalls short of 70% restarts from a strong net before its next chunk, and every later reset (now certain when a run
            # ends, no 25% draw) starts from the next strong net. One that is still improving keeps its weights
            extra[extra.index("--main-exploit-start") + 1] = "elite"; extra[extra.index("--exploit-init") + 1] = "start"
            extra += ["--elite-list", ef, "--me-reset-p", "1"]
        if registry.ISLANDS[I].get("elite_exploit"):   # 2026-12-21 (Cale, island S): the exploiter keeps its weights across rounds and resets only when its run ends (a plateau, or 80%), to a strong net
            k = extra.index("--main-exploit-start"); extra[k + 1] = "elite"; extra[extra.index("--exploit-init") + 1] = "start"
            extra += ["--me-top", "0.8", "--me-reset-p", "1", "--group-exploiters"]
            if registry.ISLANDS[I].get("every_exploiter"):   # 2026-12-22 (Cale, island T): every round's exploiter joins the pool
                extra += ["--me-every"]
            if registry.ISLANDS[I].get("pool_of"):   # the parent's mains are this island's own history
                extra += ["--group-own", *registry.history_dirs(I)]
        elif registry.ISLANDS[I].get("elite") and not registry.ISLANDS[I].get("random_exploit") and "def stalled" in open(f"{self.pyd()}/exploit_rule.py", encoding="utf-8").read():
            extra[extra.index("--main-exploit-start") + 1] = "elite"; extra[extra.index("--exploit-init") + 1] = "start"; extra += ["--me-reset-p", "1"]
        try:   # 2026-12-15: opponents by skill with the dealt character and gem, per island (python -m yomi charopps on <island> [beta]; default off)
            import charskill
            co = charskill.beta(I)
        except Exception:
            co = 0.0
        if co > 0:
            extra += ["--char-opps", str(co)]
            try:   # 2026-12-16: characters drawn per iteration (python -m yomi charopps blocks <island> N), once the pinned copy knows the flag
                cb = charskill.blocks_n(I)
                if cb > 0 and "--char-blocks" in open(f"{self.pyd()}/league_two_pop.py", encoding="utf-8").read():
                    extra += ["--char-blocks", str(cb)]
            except Exception:
                pass
        return [PY, f"{self.pyd()}/league_two_pop.py", *init, *anchor, "--hub", "--workers", "16", "--games", "2048", "--first-round", str(n), "--rounds", "1",
                "--exploit-iters", str(exi), "--main-iters", str(mai), *pat, "--hard-frac", "0", "--league-frac", "0.65", "--league-uniform", "0", "--oracle-from", str(registry.public_inputs(I, n)), "--belief-aux", "0.5",
                "--precision", "bf16", "--pool", *pool, *lra, *extra, "--out", T]

    def panel_cmd(self, I, n):
        T = self.island(I, "dir"); N = f"{n:02d}"
        pn = [f"{I}-r{n}m{k}={T}/r{N}-m{k}-main/best.pt" for k in (1, 2, 3)] if I == "L" else [f"{I}-r{n}r={T}/r{N}-reader-main/best.pt"]
        if os.path.exists(f"{T}/r{N}-steady-main/best.pt"):
            pn = [f"{I}-r{n}s={T}/r{N}-steady-main/best.pt:1413"] + pn
        return [PY, "-u", f"{self.pyd()}/panel.py", "--tag", f"{I}-r{N}", *pn]

    @staticmethod
    def rules_env(I, panel=False, n=None):
        """2026-12-13 (Cale): on every island the AI cannot cancel, undo or re-choose (--no-backout), a turn is cut at 50 moves (the built-in AI finishes it),
        and a game that reaches the move cap is a loss for both (--cap-loss, in round_cmd). F's and L's nets had learned to toggle confirm/cancel until the
        cap; first F r12 and L r7, then (Cale, the same day) every island's next stage."""
        env = {"YOMI_NO_BACKOUT": "1", "YOMI_TURN_BUDGET": "50"}
        if registry.gems8(I, n):   # T and U from the round their registry entry names (2026-12-25). 2026-12-17 (Cale): the eight-gem island: the encoder has the Orange and Diamond inputs; its games draw all eight gems, but its panel plays the six base gems (comparable with the others)
            env["YOMI_GEM_INPUTS"] = "1"
            if not panel:
                env["YOMI_GEMS8"] = "1"
        if not panel and Supervisor.hub_inside(I, n):
            env["YOMI_HUB_INPROC"] = "1"
        if not panel:
            env.update(Supervisor.speed_parts(I, n))
        elif Supervisor.evals_engine():
            env["YOMI_EVAL_ENGINE"] = "1"
        return env

    @staticmethod
    def evals_engine():
        """A line "evals" in data/full/SPEED: the panel and the round robin play their games on the compact engine (hub_eval.compact_engine, 2026-12-30)."""
        try:
            return any(l.split() == ["evals"] for l in open(f"{F}/SPEED").read().splitlines())
        except OSError:
            return False

    @staticmethod
    def hub_inside(I, n):
        """data/full/INPROC names the islands whose trainer runs the game hub inside its own process ("U", "UWX"), with a second word only in that round ("U 36"); without the file none does."""
        try:
            w = open(f"{F}/INPROC").read().split()
        except OSError:
            return False
        return Supervisor.named(w, I, n)

    @staticmethod
    def named(w, I, n):
        """["UWX"]: these islands; ["U", "36"]: only in that round."""
        return bool(w) and I in w[0] and (len(w) < 2 or w[1] == str(n))

    SPEED = {"sooner": ("YOMI_START_SOONER", "1"), "once": ("YOMI_UPDATE_ONCE", "16384"), "priority": ("YOMI_UPDATE_PRIORITY", "2"), "cores": ("YOMI_WORKER_CORES", "1"), "engine": ("YOMI_ENGINE", "1"),
             "behind": ("YOMI_ROWS_BEHIND", "1"),   # job 1229f; works only with sooner
             "graph": ("YOMI_STEP_GRAPH", "1"),   # the update's step recorded and replayed (jobs 1229h to 1229l); works only with once
             "exgraph": ("YOMI_STEP_GRAPH", "critic"),   # the same for the exploiters only (2026-12-28); an island has a line for one of the two
             "live": ("YOMI_LIVE_COLUMNS", "1"),   # with graph or exgraph: the recorded step works on the used input columns only (2026-12-30)
             "ahead": ("YOMI_DECODE_AHEAD", "1"),   # rows of games that end before the update does are decoded beside it (2026-12-30)
             "onepass": ("YOMI_ONE_PASS", "1"),   # with once, graph and live: the critic's and the magnet's passes in one, on the used input columns (python/one_pass.py, 2026-12-31)
             "steps": ("YOMI_STEPS_AHEAD", "1"),   # with graph: an epoch's minibatch sizes are read back once, not in every step (2026-12-31)
             "direct": ("YOMI_HUB_DIRECT", "1"),   # the hub's batches go to the GPU and back by kernels, not by its copy engine (HubGpu.cs, 2026-12-31)
             "cap": ("YOMI_STEPS_CAP", "2"),   # with steps: at most two of the update's steps wait on the GPU, so that they hold up the hub's launches less (2026-12-31)
             "oneload": ("YOMI_HUB_RECYCLE", "0")}   # the hub loads the opponents' nets one after another, as before job 1229f: the faster way sometimes stands still for 3 to 12 s

    @staticmethod
    def speed_parts(I, n):
        """data/full/SPEED switches the trainer's speed parts (job 1229e2), one a line: the part, its islands and maybe one round ("once UWX", "cores U 40"). Without the file, or
        without a part's line, that part is off. The fifth part, one copy a batch, is in the engine: off = the engine published before it."""
        try:
            lines = [l.split() for l in open(f"{F}/SPEED").read().splitlines()]
        except OSError:
            return {}
        return dict(Supervisor.SPEED[w[0]] for w in lines if w and w[0] in Supervisor.SPEED and Supervisor.named(w[1:], I, n))

    def round(self, I):
        with ddspan.span("league.round", resource=f"island {I}", root=True, island=I, round=self.next_round(I)) as s:
            ok = self._round(I)
            ddspan.tags(s, ok=bool(ok))
            return ok

    def send_results(self, *args):
        """The results to Datadog (python/dd_logs.py), only while data/full/DDLOGS exists (2026-12-22, Cale: send after every round). In the background, its messages in data/full/dd_logs.log:
        the next round does not wait for it. Every send holds the whole state, so a failed one is made good by the next."""
        if self.dry or not os.path.exists(f"{F}/DDLOGS"):
            return
        try:
            with open(f"{F}/dd_logs.log", "ab") as out:
                subprocess.Popen([PY, "python/dd_logs.py", "--send", *args], cwd=ROOT, env=dict(self.env, YOMI_DDTRACE="0"), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 creationflags=0x08000000)
        except Exception as e:
            self.say(f"results to Datadog: not started, {type(e).__name__}")

    def notify(self, subject, body):
        """2026-12-21 (Cale): experiments report to the session that looks after them (scripts/notify_owner.sh; queue jobs do it through scripts/job_done.sh)."""
        if self.dry or F != "data/full":
            return
        try:
            subprocess.run([BASH, "scripts/notify_owner.sh", subject], input=body, text=True, cwd=ROOT, env=self.env, timeout=400, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000)
        except Exception as e:
            self.say(f"message not sent: {e!r}")

    def remind(self):
        """2026-12-22 (Cale): the investigations that are due go to the session that looks after the experiments, at most every 12 hours (yomi/investigations.py)."""
        if self.dry or F != "data/full":
            return
        try:
            from yomi import investigations
            c = investigations.connect(); body = investigations.digest(c); c.close()
            if body:
                self.notify("Investigations are due", body)
        except Exception as e:
            self.say(f"investigations: reminder failed ({e!r})")

    def _round(self, I):
        T = self.island(I, "dir"); n = self.next_round(I); N = f"{n:02d}"
        self.say(f"island {I} round {n} starting")
        env = dict(self.env, LEAGUE_TRAINER="full_stream.py", YOMI_EXE="auto", **self.rules_env(I, n=n), **self.warm())
        while (rc := self.run(self.round_cmd(I, n), log=f"{T}.log", env=env, room=True)) == one_process.HELD and not self.dry:
            self.say(f"island {I} round {n}: held by the pause")
            while os.path.exists(f"{F}/PAUSE") and not self.stop(): time.sleep(5)
            if self.stop(): return False
        if rc == 0 and not self.dry and registry.ISLANDS[I].get("loop") and not os.path.exists(f"{T}/r{N}-{lastpop(I)}-main/last.pt"):   # the loop's exploiter had the turn: no new main to score
            self.say(f"island {I} round {n}: a turn of the exploiter done"); self.warm()
            self.send_results("--jobs", "--island", I)
            return True
        if rc != 0 or (not self.dry and not os.path.exists(f"{T}/r{N}-{lastpop(I)}-main/last.pt")):
            if self.stop():
                return False
            self.say(f"island {I} round {n} failed (exit {rc}); see {T}.log. Retrying in 10 minutes.")
            self.notify(f"Island {I} round {n} failed (exit {rc}); retrying in 10 minutes", f"see {T}.log")
            if not self.dry:
                time.sleep(600)
            return False
        self.say(f"island {I} round {n} done")
        self.run(self.panel_cmd(I, n), log=f"{F}/panel.log", env=dict(self.env, YOMI_ORACLE="", **self.rules_env(I, panel=True, n=n)), warm=True, room=True)
        self.run([PY, "-u", (f"{self.pyd()}/" if self.one() else "python/") + "tournament.py", "update"], log=f"{F}/tournament.log", env=dict(self.env, YOMI_ORACLE="", **self.rules_env("D", panel=True)), warm=True, room=True)   # 2026-12-21 (Cale): the round robin between the islands' mains; only the new main's pairs are played
        b = registry.ISLANDS[I].get("budget")
        if n == registry.ISLANDS[I].get("maxround") or (b and not self.dry and registry.spent(I) >= b[1]):
            self.notify(f"Island {I} finished its last round ({n})", "Its panel row and tournament pairs are in the database; the results note is due.")
        try:   # 2026-12-16, rule of 2026-12-21 (Cale): a sealed panel member the three best islands beat 70% of the time is swapped for a strong net of the tournament, at most one per
            import panel_members   # 40 island rounds (python/panel_members.py); that starts a panel generation, a research-log entry and the job that brings the scored nets into it
            if not self.dry and panel_members.swap_due():
                self.run([PY, "-u", "python/panel_members.py", "refresh", "--auto"], log=f"{F}/panel.log", env=dict(self.env, YOMI_ORACLE="", **self.rules_env(I, panel=True)))
        except Exception as e:
            self.say(f"panel members check failed: {e!r}")
        self.send_results("--jobs", "--island", I)
        if not self.dry:   # 2026-12-15: mark near-duplicate mains (they leave the pool only where the island's switch is on), and every CONFIRM_EVERY rounds queue a cross-play check
            try:
                from yomi import thin
                self.say(f"thin: {thin.refresh()} nets marked as near-duplicates")
                if n % thin.CONFIRM_EVERY == 0 and thin.confirm_job(I):
                    self.say(f"thin: queued a cross-play check of island {I}'s marks")
            except Exception as e:
                self.say(f"thin: failed ({e!r})")
        if not self.dry:   # 2026-12-21 (Cale): refit the resource ledger from the boundaries training logged (python/ledger_log.py), in the background on the CPU
            try:
                if getattr(self, "_ledger", None) is None or self._ledger.poll() is not None:
                    self._ledger = subprocess.Popen([PY, "-u", "python/ledger_cond.py", "--db", "600000"], cwd=ROOT, env=dict(self.env, YOMI_DDTRACE="0"),
                                                    stdin=subprocess.DEVNULL, stdout=open(f"{F}/ledger.log", "ab"), stderr=subprocess.STDOUT, creationflags=0x08000000)
            except Exception as e:
                self.say(f"ledger refit: not started ({e!r})")
        if I == "A" and n >= 30 and (n - 30) % 4 == 0:
            self.ladder_A(n)
        if not self.dry:
            self.shared_exploit()
        self.remind()
        return True

    SHARED_EVERY = 4   # a shared-exploiter chunk after every 4th finished island round, the two exploiters in turn

    def shared_exploit(self):
        """2026-12-15 (Cale): the shared exploiters (python/shared_exploiter.py), each a chunk against a random subset of the islands, replace L's league
        exploiters. Exploiter 1 and 2 take turns after every SHARED_EVERY-th island round (500 iterations each, see the script)."""
        tf = f"{F}/xexp/turn"
        try:
            os.makedirs(f"{F}/xexp", exist_ok=True)
            t = (int(open(tf).read()) if os.path.exists(tf) else 0) + 1
            open(tf, "w").write(str(t))
            if t % self.SHARED_EVERY:
                return
            k = (t // self.SHARED_EVERY) % 2 + 1
            self.say(f"shared exploiter {k}: a chunk starting")
            rc = self.run([PY, "-u", f"{self.pyd()}/shared_exploiter.py", "--k", str(k)], log=f"{F}/xexp.log",
                          env=dict(self.env, LEAGUE_TRAINER="full_stream.py", YOMI_EXE="auto", **self.rules_env("F")))
            self.say(f"shared exploiter {k}: " + ("chunk done" if rc == 0 else f"failed (exit {rc}); see data/full/xexp.log"))
        except Exception as e:
            self.say(f"shared exploiter: failed ({e!r})")

    def ladder_A(self, n):   # legacy: island A's ladder after rounds 30, 34, ...
        T, P = f"{F}/twopop2", f"{F}/twopop"
        ladder = [f"sp6={F}/sp6/best.pt:1413", f"league2-r4={F}/league2/r04-main/best.pt:1413", f"polh-old={F}/polh-old/best.pt:1413",
                  f"twopop-r4s={P}/r04-steady-main/best.pt:1413"]
        for k in [1, 4, 8, 13, 17, 21, 25, 26] + list(range(30, n + 1, 4)):
            r = f"{k:02d}"
            if os.path.exists(f"{T}/r{r}-steady-main/best.pt"):
                ladder.append(f"tp2-r{k}s={T}/r{r}-steady-main/best.pt:1413")
            if k != 1 and os.path.exists(f"{T}/r{r}-reader-main/best.pt"):
                ladder.append(f"tp2-r{k}r={T}/r{r}-reader-main/best.pt")
        self.say(f"ladder after round {n}")
        self.run([PY, "-u", f"{self.pyd()}/ladder.py", "--hard-games", "2048", "--h2h-games", "512", *ladder], log=f"{F}/ladder-r{n:02d}.log", env=dict(self.env, YOMI_ORACLE=""))

    def run_hooks(self):   # pending hooks of A's finished rounds; False if stopped during one
        for H in gl(f"{F}/hooks/after-r*.sh"):
            k = os.path.basename(H)[:-3][len("after-r"):]
            if not os.path.exists(f"{F}/twopop2/r{k}-reader-main/last.pt"):
                continue
            self.say(f"running hook {H}"); rc = self.run([BASH, H], log=f"{F}/league.log"); self.say(f"hook exit {rc}")
            if self.stop():
                return False
            if not self.dry:
                os.replace(H, H + ".done")
        return True

    # ---- the test queue
    def run_queue(self):
        """The oldest queued job; False if stopped during it."""
        jobs = gl(f"{F}/queue/*.sh")
        if not jobs:
            return True
        os.makedirs(f"{F}/queue/done", exist_ok=True)
        J = jobs[0]; b = os.path.basename(J)[:-3]
        if self.room: self.room.empty(wait=30)   # the job gets the GPU's memory
        self.say(f"queue: running {b}")
        with ddspan.span("queue.job", resource=b, root=True, job=b) as s:
            rc = self.run([BASH, J], job=b); ddspan.tags(s, exit_code=rc)
            if s is not None and rc != 0:
                s.error = 1
        self.say(f"queue: {b} exit {rc}")
        if self.stop():
            return False
        if not self.dry:
            os.replace(J, f"{F}/queue/done/{b}.sh")   # over the file of an earlier run: shutil.move refused that, and the job ran again after every round (0412a, 2026-12-22)
            for helper in () if F != "data/full" else (["scripts/job_done.sh", b, str(rc)], ["scripts/job_islands.sh", b], ["scripts/job_hold.sh", b]):
                self.run([BASH, *helper])   # result file and owner callback; island switches; optional hold. None may block the queue
            self.send_results("--only-jobs")
        return True

    def drain_queue(self):
        if gl(f"{F}/queue/*.sh"):
            if self.stop():
                return False
            self.apply_staged()
            self.disk_guard(); self.code_check()
            return self.run_queue()
        return True

    def apply_staged(self):   # staged script updates (e.g. arm.sh.next), applied while no queue job runs them
        for f in gl("scripts/*.sh.next"):
            if not self.dry:
                os.replace(f, f[:-5])
            self.say(f"updated {f[:-5]}")

    # ---- single instance and restart
    @staticmethod
    def alive(pid):
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, creationflags=0x08000000, text=True).stdout
        return f" {pid} " in out

    def claim(self):
        pid_file = f"{F}/league.pid"
        for i in range(8):
            if os.environ.get("YOMI_RESTART"):
                break
            try:
                old = int(open(pid_file).read().strip())
            except (OSError, ValueError):
                old = None
            if old is None or old == os.getpid() or not self.alive(old):
                break
            time.sleep(2)
            if i == 7:
                self.say(f"league supervisor already running (pid {old}), not starting another")
                raise SystemExit(0)
        open(pid_file, "w").write(f"{os.getpid()}\n")
        if os.environ.pop("YOMI_RESTART", None) and os.name == "nt":   # a restart by older code opened a visible console: hide it
            import ctypes
            k = ctypes.windll.kernel32; k.GetConsoleWindow.restype = ctypes.c_void_p; h = k.GetConsoleWindow()
            if h:
                ctypes.windll.user32.ShowWindow(ctypes.c_void_p(h), 0)

    def restart_if_changed(self):
        if max(os.path.getmtime(p) for p in WATCH) != self.self_mtime:
            self.say("supervisor code changed, restarting it")
            env = dict(os.environ, YOMI_RESTART="1")
            subprocess.Popen([sys.executable, "-m", "yomi", "supervise"], cwd=ROOT, env=dict(env, PYTHONPATH=os.path.join(ROOT, "python")),
                             creationflags=0x08000000 | 0x00000200)   # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
            raise SystemExit(0)

    # ---- the loop
    def candidates(self, isl):
        out = []
        for I in isl:
            mr = self.island(I, "maxround")
            b = self.island(I, "budget")   # 2026-12-24: the loop and its comparison train the same number of iterations, not of rounds
            if not (mr and self.next_round(I) > mr) and not (b and registry.spent(I) >= b[1]):
                out.append(I)
        return out

    def islands(self):
        return registry.active_islands(default=["A"] if os.path.exists(f"{F}/hooks/after-r30.sh") else ["A", "B", "C"])   # the islands that train (empty: none, the queue still runs)

    def take_next(self, cand):
        """The island named on the first line of data/full/NEXT (words on one line are alternatives), if it can train now (it is in the candidates). One line is
        taken per pick and the rest stay, so a list of lines is a queue of rounds (2026-12-18: N, then D three times); the file goes when the last line is taken."""
        try:
            lines = [l for l in open(f"{F}/NEXT").read().splitlines() if l.split()]
            want = lines[0].split() if lines else []
            if lines[1:]:
                open(f"{F}/NEXT", "w").write("\n".join(lines[1:]) + "\n")
            else:
                os.remove(f"{F}/NEXT")
        except OSError:
            return None
        now = self.candidates(self.islands())   # the switches may have changed since this pass began (D switched on while another island's round ran)
        for I in want:
            if I in cand or I in now:
                return I
        self.say(f"data/full/NEXT named {' '.join(want)}, which cannot train now (not switched on, or finished): ignored")
        return None

    rounds_since_queue = 0

    def queue_every(self):
        """Island rounds between queue jobs (2026-12-17, Cale: one experiment after each island round to drain the queue): the number in data/full/QUEUE_EVERY, default 1;
        0 = no job between rounds, one after each pass as before. Read at every round, so a change applies to the next one."""
        try:
            return max(0, int(open(f"{F}/QUEUE_EVERY").read().split()[0]))
        except (OSError, ValueError, IndexError):
            return 1

    def one_pass(self):
        self.catalog()   # nets, jobs and finished stages (a last.pt appeared) into the database before the round counter is read
        if not self.dry:
            self.restart_if_changed()   # before the islands are read: one added to the registry since this process started is unknown to it (V, 2026-12-26: every pass failed)
        isl = self.islands()
        cand = self.candidates(isl)
        slots = list(isl)
        if cand and not os.path.exists(f"{F}/NOPLAN"):
            order = self.plan(cand)
            self.say(f"unsettled islands (least settled first): {' '.join(order) or 'none'}; each slot picks one at random in proportion to its score")
            slots = ["x"] * len(order)
        if not cand:
            slots = []
        if not self.dry:
            self.restart_if_changed()
        self.apply_staged()
        picked = []
        for slot in slots:
            if self.stop():
                break
            if not self.dry:
                self.restart_if_changed()   # before the pick: a restart after data/full/NEXT was read would lose the island it named (island N, 12-18, twice)
            forced = self.take_next(cand)
            if forced:   # 2026-12-16 (Cale): data/full/NEXT names an island to run next, by hand; read once and deleted
                I = forced; picked.append(I)
                self.say(f"island {I} picked by hand (data/full/NEXT)")
            elif not (now := self.candidates(self.islands())):   # switched off or used up since this pass began
                break
            elif I := registry.next_by_budget(now):   # 2026-12-24: only islands with a budget train: the one that has trained least
                self.say(f"island {I} picked; iterations so far " + " ".join(f"{k} {registry.spent(k)}" for k in now))
            elif not os.path.exists(f"{F}/NOPLAN") and cand:   # re-score and pick an unsettled island at random, in proportion to its score
                I, shares = planner.pick(cand, picked=picked)
                if I is None:
                    break
                picked.append(I)
                self.say("island " + I + " picked; shares " + " ".join(f"{k} {v:.0%}" for k, v in sorted(shares.items(), key=lambda kv: -kv[1])))
            else:
                I = slot
            if not self.dry:
                self.restart_if_changed()
            self.disk_guard(); self.code_check()
            if self.stop():
                break
            mr = self.island(I, "maxround")
            if mr and self.next_round(I) > mr:
                self.say(f"island {I} has finished its {mr} rounds, skipping"); continue
            if os.path.exists(f"{F}/ISLANDS") and I not in self.islands():
                self.say(f"island {I} switched off (data/full/ISLANDS), skipping its round"); continue
            if not self.run_hooks():
                break
            if not self.dry:   # per-eval checkpoints of finished stages
                for pat in ("league", "twopop2", "island?", "fresh", "zero", "seedE", "fork?", "adapt", "lm?", "gems8", "exab?"):
                    for f in glob.glob(f"{F}/{pat}/r*/net-*"):
                        os.remove(f)
            self.round(I)
            self.catalog()
            if self.dry:
                break   # a dry run looks at the first slot only
            self.rounds_since_queue += 1
            every = self.queue_every()
            if every and self.rounds_since_queue >= every and not self.stop():   # 2026-12-17 (Cale): the queue drains between island rounds
                self.rounds_since_queue = 0
                if not self.run_queue():
                    return False
        if not slots:
            if not self.stop():
                if not self.drain_queue():
                    return False
                if not self.dry:
                    time.sleep(60)
        elif not self.stop() and not self.dry and not self.queue_every():   # with a queue interval the jobs ran between the rounds
            if not self.run_queue():
                return False
        return True

    def main(self):
        if not self.dry:
            self.claim()
        self.say("league supervisor started" + (" (dry run, python port)" if self.dry else " (python port)"))
        if self.dry:
            self.one_pass()
            return
        while not self.stop():
            try:
                if not self.one_pass():
                    break
            except SystemExit:
                raise
            except Exception as e:   # a failure in one pass (a full disk, a database error) must not end the supervisor
                try:
                    self.say(f"supervisor pass failed: {e!r}; retrying in 5 minutes")
                except Exception:
                    pass
                time.sleep(300)
        self.say(f"league supervisor stopped ({open(f'{F}/STOP').read().strip() if self.stop() else 'STOP'})")
        try:
            os.remove(f"{F}/league.pid")
        except OSError:
            pass


def live_stage_commands():
    """Command lines of the league_two_pop.py processes running now."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'league_two_pop.py' } | ForEach-Object { $_.CommandLine }"],
                         capture_output=True, creationflags=0x08000000, text=True).stdout
    return [l.strip() for l in out.splitlines() if l.strip()]


def compare_with_live(sup):
    """Dry-run check: the command the port builds for the island round running now, against the real process's arguments."""
    live = live_stage_commands()
    if not live:
        print("no league_two_pop.py process is running to compare with")
        return
    toks = live[0].replace("\\", "/").split()
    m = re.search(r"--first-round (\d+)", live[0]); out = re.search(r"--out (\S+)", live[0])
    if not m or not out:
        print("could not read the running command"); return
    out_dir = out.group(1).replace("\\", "/"); n = int(m.group(1))
    I = next((k for k, v in registry.ISLANDS.items() if v["dir"] == out_dir), None)
    mine = sup.round_cmd(I, n)[2:]
    theirs = toks[toks.index(next(t for t in toks if t.endswith("league_two_pop.py"))) + 1:]
    mine = [x.replace("\\", "/") for x in mine]
    same = mine == theirs
    print(f"running now: island {I} round {n}; the port's command line is {'IDENTICAL' if same else 'DIFFERENT'} ({len(mine)} arguments)")
    if not same:
        for i, (a, b) in enumerate(zip(mine, theirs)):
            if a != b:
                print(f"  first difference at argument {i}: port {a!r} vs running {b!r}"); break
        if len(mine) != len(theirs):
            print(f"  lengths: port {len(mine)}, running {len(theirs)}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in argv
    sup = Supervisor(dry=dry)
    if dry:
        sup.main()
        compare_with_live(sup)
        return 0
    sup.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
