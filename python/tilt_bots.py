"""Bots with chosen tendencies made from self-play nets, and the headroom check (stage 0 of docs/future-tests/tendency-bots.md, 2026-12-17, Cale).

A logit tilt multiplies a net's move odds by exp(w) for one move type: it is exactly a change of the policy head's bias (logits = pi(h) + b), so a tilted net is an ordinary
checkpoint and the hub needs no change. Move types (play verb, by rank): attack (A..J, X, Y, Z, Super1, Super2, GemSpecial), throw, block (high, low, full), dodge, ability (Ability,
GemAbility), burst (GemBurst).

  python python/tilt_bots.py make  --src E=data/full/seedE/r23-reader-main/best.pt ... --tilts 4 --out data/full/tilt
  python python/tilt_bots.py cost  --out data/full/tilt        # strength of each tilted net: against its source and against Hard AI, and how its move-type usage changed
  python python/tilt_bots.py headroom --out data/full/tilt --iters 100   # an exploiter (the source net, public inputs) trained against each tilted net, and against the untilted source as control

Headroom: win rate of the exploiter against the target at iteration 0 and its best over the run; gain = best - start. Compare the gain against a tilted net with the gain against the
untilted source (the same procedure): what is left over is the exploit that the tilt made available. Env as the panel's (YOMI_HUB_TF32=1 YOMI_SPEED_INPUTS=1 YOMI_ORACLE= YOMI_NO_BACKOUT=1 YOMI_TURN_BUDGET=50).
"""
import argparse, glob, json, os, subprocess, sys, tempfile, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NR = 57
GROUPS = {"attack": [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 20], "throw": [8], "block": [9, 10, 11], "dodge": [12], "ability": [18, 19], "burst": [24]}
PY = sys.executable


def tilt_sd(sd, w):
    """The state dict with the policy head's bias raised by w[group] (log-odds) on the 'play <rank>' moves of each group."""
    sd = {k: v.clone() for k, v in sd.items()}
    b = sd["pi.bias"]
    for g, x in w.items():
        for r in GROUPS[g]:
            b[r] += x
    sd["pi.bias"] = b
    return sd


def make(a):
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True); meta = {}
    for spec in a.src:
        name, path = spec.split("=", 1)
        sd = torch.load(path, map_location="cpu")
        torch.save(sd, os.path.join(a.out, f"{name}-base.pt")); meta[f"{name}-base"] = dict(src=path, tilt={})
        for i in range(a.tilts):
            gs = list(rng.choice(list(GROUPS), size=int(rng.integers(1, 3)), replace=False))
            w = {g: float(rng.choice([-3.0, -1.5, 1.5, 3.0])) for g in gs}
            key = f"{name}-t{i}"
            torch.save(tilt_sd(sd, w), os.path.join(a.out, key + ".pt")); meta[key] = dict(src=path, tilt=w)
            print(key, w, flush=True)
    json.dump(meta, open(os.path.join(a.out, "tilts.json"), "w"), indent=1)


def cost(a):
    from hub import Hub
    from hub_eval import plan
    from nets import load_net
    meta = json.load(open(os.path.join(a.out, "tilts.json")))
    hub = Hub(workdir=tempfile.mkdtemp(prefix="tilt-")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for key, m in meta.items():
        if key.endswith("-base"):
            continue
        base = os.path.join(a.out, key.split("-")[0] + "-base.pt"); tp = os.path.join(a.out, key + ".pt")
        net = load_net(tp, hub.F, hub.A, dev)
        def rate(o, seed0):
            matches = [(o, seat, a.games, seed0 + 10_000 * seat) for seat in (0, 1)]
            specs, lseat, opp, wjob = plan(matches, 16, 4.0, is_net=lambda x: x.endswith(".pt"))
            res, rows = hub.play(net, specs, lseat, opp, k=64, record=True, seed=seed0, dense=False)
            win = np.mean([r["winner"] == matches[wjob[r["worker"]]][1] for r in res])
            act = np.asarray(rows["a"].cpu()) if rows is not None else np.zeros(0, int)
            use = {g: float(np.isin(act, sum(([r] for r in rs), [])).mean()) for g, rs in GROUPS.items()}   # share of the net's decisions that are 'play <group>'
            return float(win), use
        w_base, u_t = rate(base, 31_000_000); w_hard, _ = rate("builtin", 32_000_000)
        base_net = load_net(base, hub.F, hub.A, dev)
        net_b = net; net = base_net; _, u_b = rate("builtin", 32_000_000); net = net_b   # the untilted net's usage on the same games vs Hard
        out[key] = dict(tilt=m["tilt"], vs_source=w_base, vs_hard=w_hard, usage_tilted=u_t, usage_base=u_b)
        print(f"{key:8s} {m['tilt']}  vs its source {w_base:.3f}  vs Hard {w_hard:.3f}", flush=True)
    hub.close(); json.dump(out, open(os.path.join(a.out, "cost.json"), "w"), indent=1)


def headroom(a):
    meta = json.load(open(os.path.join(a.out, "tilts.json"))); res = {}
    f = os.path.join(a.out, "headroom.json")
    if os.path.exists(f):
        res = json.load(open(f))
    for key in meta:
        src = key.split("-")[0]
        tgt = os.path.abspath(os.path.join(a.out, key + ".pt")); init = os.path.abspath(os.path.join(a.out, src + "-base.pt"))
        if key.endswith("-base"):
            tgt = init   # control: the exploiter against the untilted net itself
        if key in res:
            continue
        out = os.path.join(a.out, "runs", key)
        if not os.path.exists(os.path.join(out, "last.pt")):
            os.makedirs(out, exist_ok=True)
            from registry import recipe_argv
            from nets import shape_of, is_ln
            sd0 = torch.load(init, map_location="cpu"); hid, lay, _, _ = shape_of(sd0)
            size = ["--hidden", str(hid), "--layers", str(lay)] + (["--layernorm"] if is_ln(sd0) else [])
            args = [PY, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "full_stream.py"), "--hub", "--init", init, *size, "--pool", tgt, *recipe_argv("exploiter"),
                    "--field", f"target={tgt}", "--iters", str(a.iters), "--games", "2048", "--eval-every", "25", "--eval-games", "256", "--field-games", "512", "--cap-loss",
                    "--precision", "bf16", "--out", out]
            with open(os.path.join(out, "train.log"), "w") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
        from yomi.db import stage_points
        pts = [x for x in stage_points(out) if "vs_target" in x]
        if not pts:   # the database has no rows for this out yet (not imported): read the log
            import re
            pts = [{"vs_target": float(m.group(1))} for m in re.finditer(r"target[^\n]*?([01]\.\d+)", open(os.path.join(out, "train.log")).read())]
        v = [x["vs_target"] for x in pts]
        res[key] = dict(tilt=meta[key]["tilt"], start=v[0] if v else None, best=max(v) if v else None, gain=(max(v) - v[0]) if v else None, curve=v)
        print(f"{key:8s} {meta[key]['tilt']}  start {res[key]['start']}  best {res[key]['best']}  gain {res[key]['gain']}", flush=True)
        json.dump(res, open(f, "w"), indent=1)
    for src in sorted({k.split("-")[0] for k in res}):
        ctl = res.get(src + "-base", {}).get("gain")
        print(f"{src}: control gain {ctl}; tilted gains " + ", ".join(f"{k.split('-')[1]} {v['gain']:.3f}" for k, v in res.items() if k.startswith(src + "-") and not k.endswith("base") and v["gain"] is not None), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--src", nargs="+", required=True); m.add_argument("--tilts", type=int, default=4); m.add_argument("--seed", type=int, default=7); m.add_argument("--out", required=True)
    c = sub.add_parser("cost"); c.add_argument("--out", required=True); c.add_argument("--games", type=int, default=256)
    h = sub.add_parser("headroom"); h.add_argument("--out", required=True); h.add_argument("--iters", type=int, default=100)
    a = ap.parse_args()
    {"make": make, "cost": cost, "headroom": headroom}[a.cmd](a)


if __name__ == "__main__":
    main()
