"""Mini-game A/B sweep over several matchups: every arm x variant x seed is a mini_selfplay.py run; the summary gives
exact exploitability per matchup and the mean over matchups, per arm, with the change vs the first arm.

  python python/mini_sweep.py --out data/mini/sweep-X --variants robust --seeds 1,2,3 --parallel 3 \
      --arm "base:" --arm "ema999:--ema 0.999" [--common "--iters 700 --games 65536 ..."]
Variants: names under data/mini (v0, v1, v3, m-h4/Grave-Valerie, ...) or 'robust' (the fixed 4-matchup gate set,
ROBUST below), or 'robust-long' (the same matchups at hand 5, ROBUST_LONG). Each variant folder needs dataset/ and, for warm starts ({init} in the flags), net/net.pt.
A run whose curve (a database row named <run>/curve.json) exists is skipped, so the job can be resumed. Summary: <out>/summary.md (also printed).
Gate: an option counts as a yes when it lowers the matchup-mean exploitability 20%+ on every seed and no matchup
gets worse on average.
"""
import argparse, json, os, shlex, subprocess, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yomi.db import get_blob  # noqa: E402
LEGACY = {"v0": "--deck0 A,C,E,T,L,H,G --hand 3", "v1": "--deck0 A,C,E,T,L,H,G --hand 4",
          "v2": "--deck0 A,C,T,H,G --hand 3 --draw 1", "v3": "--c0 Grave --c1 Valerie --deck0 A,C,E,T,L,H,G --hand 4"}
# The fixed robustness set (hand 4): Grave mirror (value +0.03), the most lopsided pairing (Gwen vs Rook -0.28, Rook has
# a 6-card deck), Grave vs Valerie (-0.14) and Valerie vs Zane (+0.08); see docs/mini-game.md.
ROBUST = ["v1", "m-h4/Gwen-Rook", "v3", "m-h4/Valerie-Zane"]
# The same four matchups at hand 5 (4 decision turns instead of 3; 9-13x the info sets; features stored as float16):
# python/mini_variant.py make --hand 5 --export --net --fp16. Graded in Python (mini_selfplay --grade auto).
ROBUST_LONG = ["m-h5/Grave-Grave", "m-h5/Gwen-Rook", "m-h5/Grave-Valerie", "m-h5/Valerie-Zane"]
SETS = {"robust": ROBUST, "robust-long": ROBUST_LONG}
COMMON = "--iters 700 --games 65536 --alpha 0.1 --magnet-every 50 --avg-linear --eval-every 50 --walkers 16384 --init {init}"


def game_of(v):
    d = os.path.join(ROOT, "data", "mini", v)
    j = os.path.join(d, "variant.json")
    return json.load(open(j))["game"] if os.path.exists(j) else LEGACY[v]


MEASURES = ("exploitability", "avg_exploitability", "ema_exploitability")   # last, average, EMA


def skip_arm(out, arms, variants, seeds, name, seed):
    """True if the arm (not the first one) is 20%+ worse than the first arm on every measure on each of the first two
    seeds (matchup-mean exploitability), and this job is a later seed."""
    if name == arms[0][0] or len(seeds) < 3 or seed in seeds[:2]: return False
    def mean(arm, sd, k):
        vals = []
        for v in variants:
            c = get_blob(os.path.join(out, arm, v.replace("/", "_"), f"s{sd}", "curve.json"))
            if c is None: return None
            vals.append(c["curve"][-1].get(k))
        return None if any(x is None for x in vals) else float(np.mean(vals))
    for sd in seeds[:2]:
        for k in MEASURES:
            x, b = mean(name, sd, k), mean(arms[0][0], sd, k)
            if x is None or b is None or x < 1.2 * b: return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="robust", help="comma list, or 'robust' / 'robust-long'")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--arm", action="append", required=True, help="NAME:extra mini_selfplay flags ({init} = the variant's net)")
    ap.add_argument("--common", default=COMMON, help="flags every run gets ({init} = the variant's supervised net)")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--no-early-skip", dest="early_skip", action="store_false",
                    help="run every seed (default: after two seeds, skip an arm's remaining seeds if it is 20%%+ worse than the first arm on both seeds on every measure)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    variants = SETS[a.variants] if a.variants in SETS else a.variants.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = [x.partition(":")[::2] for x in a.arm]
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for name, flags in arms:
        for s in seeds:   # seed-major, so the first two seeds of an arm finish before its later ones (early skip)
            for v in variants:
                o = os.path.join(a.out, name, v.replace("/", "_"), f"s{s}")
                if get_blob(os.path.join(o, "curve.json")) is not None: continue
                d = os.path.join(ROOT, "data", "mini", v)
                fl = (a.common + " " + flags).replace("{init}", os.path.join(d, "net", "net.pt").replace("\\", "/"))   # shlex.split below eats backslashes
                cmd = [sys.executable, "-u", os.path.join(ROOT, "python", "mini_selfplay.py"), "--data", os.path.join(d, "dataset"),
                       "--game", game_of(v), "--seed", str(s), "--out", o] + shlex.split(fl)
                jobs.append((o, cmd, name, s))
    if not a.summary_only:
        running = []
        while jobs or running:
            while jobs and len(running) < a.parallel:
                o, cmd, name, s = jobs.pop(0)
                if a.early_skip and skip_arm(a.out, arms, variants, seeds, name, s):
                    print(f"skipped (clearly worse than {arms[0][0]} on the first two seeds): {o}", flush=True); continue
                os.makedirs(o, exist_ok=True)
                running.append((o, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)))   # the run curve goes to the database
            time.sleep(5)
            for o, p in list(running):
                if p.poll() is not None:
                    running.remove((o, p))
                    if p.returncode: print(f"failed: {o} (rerun it by hand to see the output)", flush=True)

    keys = [("exploitability", "last"), ("avg_exploitability", "average"), ("ema_exploitability", "EMA")]
    res = {}
    for name, _ in arms:
        for v in variants:
            for s in seeds:
                c = get_blob(os.path.join(a.out, name, v.replace("/", "_"), f"s{s}", "curve.json"))
                if c is not None:
                    res[(name, v, s)] = c["curve"][-1]
    decays = sorted({d for r in res.values() for d in r.get("emas", {})}, key=float)
    for d in decays:   # several EMA decays graded in one run (mini_selfplay --ema 0.99,0.995,...)
        k = f"ema_{d}"; keys.append((k, f"EMA {d}"))
        for r in res.values():
            if d in r.get("emas", {}): r[k] = r["emas"][d]
    lines = [f"Mini sweep {a.out}: exploitability at the end (mean over seeds {a.seeds}); common flags: {a.common}", ""]
    for k, label in keys:
        lines += [f"{label}:", "| Arm | " + " | ".join(variants) + " | mean | vs first arm |", "|---" * (len(variants) + 3) + "|"]
        base = None
        for name, _ in arms:
            per = [np.nanmean([res[(name, v, s)].get(k, np.nan) for s in seeds if (name, v, s) in res] or [np.nan]) for v in variants]
            mean = float(np.nanmean(per)); base = mean if base is None else base
            lines.append(f"| {name} | " + " | ".join(f"{x:.4f}" for x in per) + f" | {mean:.4f} | {mean / base - 1:+.0%} |")
        lines.append("")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
