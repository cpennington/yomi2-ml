"""What slows training on a Mac (bash run.sh train --profile): for the first 15 minutes of a run, every 15 s, which programs use the CPU, how much is
written to disk and how hot macOS says it is, next to the time of each iteration. Writes profile-<time>.json; training goes on.

It records program names and their CPU time for the busiest programs, never their arguments, files or users. Nothing needs administrator rights.
"""
import json, os, re, subprocess, sys, threading, time


def out(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def seconds(t):
    """CPU time as ps prints it ([days-][hours:]minutes:seconds) in seconds."""
    days, _, rest = t.rpartition("-"); s = 0.0
    for part in rest.split(":"):
        s = s * 60 + float(part)
    return s + 86400 * int(days or 0)


def programs(text):
    """{pid: (name, CPU seconds so far)} from `ps -Aco pid=,time=,comm=`."""
    r = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+(\S+)\s+(.+?)\s*$", line)
        if m:
            try:
                r[int(m.group(1))] = (m.group(3), seconds(m.group(2)))
            except ValueError:
                pass
    return r


def busiest(old, new, dt, n=12):
    """[(name, cores used)] between two samples, the processes of one name added up."""
    use = {}
    for pid, (name, t) in new.items():
        was = old.get(pid); d = t - (was[1] if was and was[0] == name else 0.0)
        if was is None and d > dt * 64:
            continue
        use[name] = use.get(name, 0.0) + max(0.0, d)
    return [(k, round(v / dt, 2)) for k, v in sorted(use.items(), key=lambda x: -x[1])[:n] if v / dt >= 0.02]


def numbers(row):
    """A logged iteration without its long parts."""
    r = {k: v for k, v in row.items() if isinstance(v, (int, float))}
    if isinstance(row.get("hub_prof"), dict):
        r["hub_prof"] = {k: v for k, v in row["hub_prof"].items() if isinstance(v, (int, float))}
    return r


class Profile:
    def __init__(self, root, run_out, minutes=15, every=15, done=None):
        self.path = os.path.join(root, time.strftime("profile-%Y%m%d-%H%M%S.json")); self.log = os.path.join(run_out, "metrics.jsonl")
        self.minutes, self.every, self.done = minutes, every, done; self.stop_ = threading.Event(); self.first = len(self.rows())
        self.th = threading.Thread(target=self.run, daemon=True); self.th.start()

    def rows(self):
        try:
            with open(self.log, encoding="utf-8") as f:
                return [json.loads(x) for x in f if x.endswith("}\n")]
        except OSError:
            return []

    def run(self):
        try:
            t0 = last = time.time(); old = programs(out("ps", "-Aco", "pid=,time=,comm=")); samples = []
            while time.time() - t0 < self.minutes * 60 and not self.stop_.wait(self.every):
                new = programs(out("ps", "-Aco", "pid=,time=,comm=")); now = time.time()
                samples.append({"t": round(now - t0, 1), "cores": busiest(old, new, now - last), "iterations": len(self.rows()) - self.first,
                                # -I: totals since the start of the Mac, so differences count; 0 nominal .. 4 for the pressure level
                                "disk_total": out("iostat", "-Id").strip().splitlines()[-1:], "heat": out("notifyutil", "-g", "com.apple.system.thermalpressurelevel").strip(), "therm": out("pmset", "-g", "therm").strip()})
                old, last = new, now
            if not samples:
                print("no profile: the run ended before the first sample", flush=True); return
            rep = {"machine": {"system": sys.platform, "chip": out("sysctl", "-n", "machdep.cpu.brand_string").strip(), "energy": out("pmset", "-g", "custom").strip()},
                   "every": self.every, "samples": samples, "iterations": [numbers(r) for r in self.rows()[self.first:]]}
            with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
            os.replace(self.path + ".tmp", self.path)
            print(f"{time.strftime('%H:%M')} profile written: {os.path.basename(self.path)}", flush=True)
            if self.done:
                self.done()
        except Exception as e:   # a profile that fails must not stop the training
            print(f"no profile: {type(e).__name__}: {e}", flush=True)

    def close(self):
        self.stop_.set(); self.th.join(60)
