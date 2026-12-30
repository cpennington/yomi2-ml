"""A finished Mac job (results/<name>.zip of python/mac_run.py) into this machine's data/full/exp/<name> and the run database.

  python python/mac_import.py mac-d43-from-e.zip

An analysis (python/looks.py) goes to the run database only. Checks that the zip holds only what mac_run packs, that it was trained against the nets this machine has (their hashes are in the job), and that
the folder is new. A resumed run logged some iterations twice: the last row of each counts.
"""
import hashlib, json, math, os, re, shutil, sys, zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mac_run

ROOT = mac_run.ROOT


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rows_of(text):
    """The run's rows for the database: the config row, then one row per iteration in order. Pure."""
    conf, steps = None, {}
    for line in text.splitlines():
        o = json.loads(line)
        if "step" in o:
            steps[o["step"]] = o
        elif conf is None:
            conf = o
    if conf is None or not steps:
        raise ValueError("no config row or no iterations in metrics.jsonl")
    return [conf] + [steps[k] for k in sorted(steps)]


def checked(z):
    """The zip's job after the checks of its name and nets."""
    job = json.loads(z.read("job.json"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", job["name"]) or job["out"] != "data/full/exp/" + job["name"]:
        raise SystemExit(f"odd job name or folder: {job['name']!r}, {job['out']!r}")
    for p, h in job["nets"].items():
        f = os.path.join(ROOT, *p.split("/"))
        if not os.path.exists(f) or sha(f) != h:
            raise SystemExit(f"{p} here is not the net the Mac used")
    return job


def read(path):
    """(job, rows, zip) after the checks that need no database."""
    z = zipfile.ZipFile(path); names = set(z.namelist())
    extra = names - set(mac_run.KEEP) - {"job.json", "train.log", "speedtest.json"}
    if extra or not {"job.json", "metrics.jsonl", "last.pt", "best.pt"} <= names:
        raise SystemExit(f"not a finished Mac job: unexpected {sorted(extra)}, has {sorted(names)}")
    job = checked(z); rows = rows_of(z.read("metrics.jsonl").decode("utf-8"))
    if rows[-1]["step"] != job["iters"]:
        raise SystemExit(f"ends at iteration {rows[-1]['step']}, not {job['iters']}")
    if "speedtest.json" in names:
        m = json.loads(z.read("speedtest.json"))["machine"]; rows[0]["config"]["machine"] = m.get("chip") or m.get("gpu") or m["arch"]
    return job, rows, z


def bring(path):
    with zipfile.ZipFile(path) as z:
        if mac_run.LOOK in z.namelist():
            job, res, log = checked(z), json.loads(z.read(mac_run.LOOK)), z.read("train.log").decode("utf-8", "replace")
            if job.get("kind") == "trial":   # python/mac_trial.py
                from yomi import db
                db.put_blob(f"data/full/exp/{job['name']}.json", dict(res, log=log)); print("\n".join(log.splitlines()[-4:])); return
            import looks
            return looks.keep(job, res, log)
    job, rows, z = read(path); out = os.path.join(ROOT, *job["out"].split("/"))
    if os.path.exists(out):
        sys.exit(f"{out} exists already")
    from yomi.db import StageWriter
    os.makedirs(out)
    try:
        for n in z.namelist():
            if n != "metrics.jsonl":
                with z.open(n) as src, open(os.path.join(out, n), "wb") as f:
                    shutil.copyfileobj(src, f)
        w = StageWriter(out)
        if not w.on:
            raise SystemExit("the run database is not available here")
        for r in rows:
            w.append(r)
        if os.path.exists(os.path.join(out, "metrics.jsonl")):   # StageWriter keeps rows here when the database refused them
            raise SystemExit("the database refused some rows; try again when it is less busy")
        w.finish()
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)   # made above, by this call
        raise
    last = [r for r in rows if "vs_target" in r][-1]
    print(f"imported {job['out']}: {rows[-1]['step']} iterations, {last['vs_target']:.1%} against the target at iteration {last['step']}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bring(sys.argv[1])


if __name__ == "__main__":
    main()
