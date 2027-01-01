"""The Mac's job queue, on the desktop's side: exploiter runs dropped into the shared folder, which `bash run.sh watch` on the Mac picks up (docs/mac.md).

  python python/mac_queue.py add NAME TARGET START ITERS SEED [--first]    as scripts/exploit_headroom.sh runs it (START "-": a random LayerNorm start)
  python python/mac_queue.py trial NAME NET [--engine]                     a check and timing of shorter updates (python/mac_trial.py), or of the compact engine once it is built on the Mac; first in line
  python python/mac_queue.py trial NAME NET --on-engine THREADS            the shorter updates again, beside games on the compact engine with so many hub threads
  python python/mac_queue.py trial NAME NET --threads 4,6,8                 numbers of hub threads beside the shorter update, and what the games' networks would cost on the Mac's graphics cores
  python python/mac_queue.py list                                          the queue in order, and what the Mac last said
  python python/mac_queue.py remove NAME                                   takes a job out; one the Mac has begun still finishes there
  python python/mac_queue.py release                                       the Mac has a new build: takes data/full/MACHOLD away and sends the analyses kept back
  python python/mac_queue.py collect                                       finished jobs into data/full/exp/ and the run database (python/mac_import.py)

Nets are paths from the repo root (YOMI_ROOT). The shared folder is D:/mac-results unless YOMI_SHARE names another: queue/<name>.json, written last, and
queue/nets/<hash>.pt. Nothing is sent to the Mac; it looks here itself when it is awake.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("YOMI_ROOT") or CODE
SHARE = os.environ.get("YOMI_SHARE") or "D:/mac-results"
HOLD, HELD = os.path.join(ROOT, "data", "full", "MACHOLD"), os.path.join(ROOT, "data", "mac-held")   # while HOLD exists the Mac's build does not fit newly trained nets (2026-12-31, new input for River): analyses wait in HELD


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


ENV = {"YOMI_SPEED_INPUTS": "1", "YOMI_ORACLE": "1", "YOMI_NO_BACKOUT": "1", "YOMI_TURN_BUDGET": "50"}
ENGINE = {"YOMI_ENGINE": "1", "YOMI_GEM_INPUTS": "1"}   # 2026-12-30 (trial mac-engine-1): the games on the compact engine, which knows only the inputs with the two extra gems; where it is missing the workers play
UPDATE = {"YOMI_UPDATE_ONCE": "16384", "YOMI_STEP_GRAPH": "critic", "YOMI_LIVE_COLUMNS": "1"}   # 2026-12-30 (trials mac-update-2a, 2b): the update without the input columns that are zero in every row
THREADS = {"YOMI_HUB_CPU_THREADS": "4"}   # 2026-12-31: back from 6. Once the Mac is warm (after two to four minutes) 6 threads are no faster (eh-x46 3.18 s, eh-x31 with 4 3.12) and cost 27 % more processor time; the trial that chose 6 was too short to see it


def make(order, name, target, start, iters, seed, recipe, root):
    """The job file's contents; the nets keep their usual paths, so the logged configuration reads the same on both machines."""
    nets = [target] + ([start] if start != "-" else [])
    args = ["--hub", "--hidden", "1024", "--layers", "3", *(["--init", start] if start != "-" else ["--layernorm", "--init-seed", seed]), "--seed", seed,
            "--pool", target, *recipe, "--field", "target=" + target, "--iters", iters, "--games", "2048", "--eval-every", "10",
            "--eval-games", "256", "--field-games", "512", "--cap-loss", "--oracle-from", "2521", "--belief-aux", "0.5"]
    return {"name": name, "order": order, "out": "data/full/exp/" + name, "iters": int(iters), "args": args, "nets": {p: sha(os.path.join(root, p)) for p in nets},
            "env": {**ENV, **ENGINE, **UPDATE, **THREADS}}


def queued(share):
    jobs = [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(share, "queue", "*.json"))]
    return sorted(jobs, key=lambda j: (j["order"], j["name"]))


def add(name, target, start, iters, seed, first=False, root=ROOT, share=SHARE, recipe=None):
    q = os.path.join(share, "queue"); dest = os.path.join(q, name + ".json")
    if share == SHARE and os.path.exists(HOLD):
        raise SystemExit("the Mac takes no new nets for now: " + open(HOLD, encoding="utf-8").read().strip())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", name) or not (iters.isdigit() and seed.isdigit()):
        raise SystemExit("a name is letters, digits and '-'; iterations and seed are numbers")
    for p in [target] + ([start] if start != "-" else []):
        if not re.fullmatch(r"data/full/[\w./-]+\.pt", p) or ".." in p or not os.path.exists(os.path.join(root, p)):
            raise SystemExit(f"no such net: {p} (a path from the repo root, data/full/...)")
    if os.path.exists(dest) or os.path.exists(os.path.join(root, "data", "full", "exp", name)) or os.path.exists(os.path.join(share, name + ".zip")):
        raise SystemExit(f"{name} is queued or done already")
    if recipe is None:   # the flags the shell script gets
        recipe = subprocess.run([sys.executable, "python/registry.py", "recipe", "exploiter"], cwd=CODE, capture_output=True, text=True, check=True).stdout.split()
    orders = [j["order"] for j in queued(share)]
    put(make(min(orders, default=1) - 1 if first else max(orders, default=0) + 1, name, target, start, iters, seed, recipe, root), root, share)


def trial(name, net, engine=False, root=ROOT, share=SHARE, on=0, threads=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", name) or not re.fullmatch(r"data/full/[\w./-]+\.pt", net) or ".." in net or not os.path.exists(os.path.join(root, net)):
        raise SystemExit(f"odd name or no such net: {name}, {net}")
    if name in [j["name"] for j in queued(share)] or os.path.exists(os.path.join(share, name + ".zip")):
        raise SystemExit(f"{name} is queued or done already")
    put({"name": name, "kind": "trial", "order": min([j["order"] for j in queued(share)], default=1) - 1, "out": "data/full/exp/" + name, "iters": 0, "args": ["--net", net, *(["--engine"] if engine else ["--threads", threads, "--rounds", "10"] if threads else [])], "nets": {net: sha(os.path.join(root, net))},
         "env": {**ENV, **({"YOMI_GEM_INPUTS": "1"} if engine else {**ENGINE, "YOMI_HUB_CPU_THREADS": str(on)} if on else ENGINE if threads else {})}}, root, share)


def put(j, root, share):
    """The job's nets, then its file."""
    q = os.path.join(share, "queue"); dest = os.path.join(q, j["name"] + ".json"); os.makedirs(os.path.join(q, "nets"), exist_ok=True)
    for p, h in j["nets"].items():
        f = os.path.join(q, "nets", h + ".pt")
        if not os.path.exists(f):
            shutil.copyfile(os.path.join(root, p), f + ".part"); os.replace(f + ".part", f)
    with open(dest + ".part", "w", encoding="utf-8", newline="\n") as f:
        json.dump(j, f, indent=1)
    os.replace(dest + ".part", dest)


def release(held=HELD, share=SHARE, hold=HOLD):
    """The Mac has the new build: the analyses kept back go to it."""
    if os.path.exists(hold):
        os.remove(hold)
    q = os.path.join(held, "queue"); jobs = queued(held)
    for f in glob.glob(os.path.join(q, "nets", "*.pt")) + [os.path.join(q, j["name"] + ".json") for j in jobs]:   # nets first, as put() does
        d = os.path.join(share, "queue", os.path.relpath(f, q)); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(f, d + ".part"); os.replace(d + ".part", d); os.remove(f)
    print("sent to the Mac:", ", ".join(j["name"] for j in jobs) or "nothing was waiting")


def remove(name, share=SHARE):
    f = os.path.join(share, "queue", name + ".json")
    if not os.path.exists(f):
        raise SystemExit(f"{name} is not in the queue")
    os.remove(f); need = {h for j in queued(share) for h in j["nets"].values()}
    for n in glob.glob(os.path.join(share, "queue", "nets", "*.pt")):
        if os.path.basename(n)[:-3] not in need:
            os.remove(n)


def collect(share=SHARE):
    import mac_import
    n = 0
    for j in queued(share):
        z = os.path.join(share, j["name"] + ".zip")
        if os.path.exists(z):
            try:
                mac_import.bring(z); remove(j["name"], share); n += 1
            except (SystemExit, Exception) as e:
                print(f"{j['name']}: not imported, still queued: {e}")
    print(f"{n} jobs collected")


def show(share=SHARE):
    for j in queued(share):
        nets = list(j["nets"]); done = os.path.exists(os.path.join(share, j["name"] + ".zip"))
        if j.get("kind") in ("look", "trial"):
            print(f"{j['name']}: {'a trial (python/mac_trial.py)' if j['kind'] == 'trial' else 'an analysis (python/looks.py)'}{', done: collect it' if done else ''}"); continue
        print(f"{j['name']}: {j['iters']} iterations against {nets[0]} from {j['args'][j['args'].index('--init') + 1] if '--init' in j['args'] else 'a random start'}{', done: collect it' if done else ''}")
    s = os.path.join(share, "mac-status.json")
    if os.path.exists(s):
        print(f"the Mac, {(time.time() - os.path.getmtime(s)) / 60:.0f} minutes ago: {json.load(open(s, encoding='utf-8'))['text']}")
    else:
        print("the Mac has not reported yet")


def main(a):
    if not os.path.isdir(SHARE):
        raise SystemExit(f"no shared folder at {SHARE}")
    first = "--first" in a; a = [x for x in a if x != "--first"]
    if len(a) == 6 and a[0] == "add":
        add(*a[1:], first=first)
    elif a[:1] == ["trial"] and (len(a) == 3 or len(a) == 4 and a[3] == "--engine"):
        trial(a[1], a[2], len(a) == 4)
    elif a[:1] == ["trial"] and len(a) == 5 and a[3] == "--on-engine" and a[4].isdigit() and int(a[4]) > 0:
        trial(a[1], a[2], on=int(a[4]))
    elif a[:1] == ["trial"] and len(a) == 5 and a[3] == "--threads" and re.fullmatch(r"[1-9]\d?(,[1-9]\d?)+", a[4]):
        trial(a[1], a[2], threads=a[4])
    elif a == ["release"]:
        release()
    elif len(a) == 2 and a[0] == "remove":
        remove(a[1])
    elif a == ["collect"]:
        collect(); return
    elif a != ["list"]:
        raise SystemExit(__doc__)
    show()


if __name__ == "__main__":
    main(sys.argv[1:])
