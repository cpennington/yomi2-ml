"""Does the compact engine (SelfPlayHub.Engine.cs) shorten an exploiter's iteration on this Mac? A job of the Mac's queue: python/mac_trial.py --engine, about four minutes.

The engine is not part of this repository or of the package; it must have been built on the Mac before (data/engine/yomi2_engine.txt names it).
First 512 games of which the old engine plays every fourth again: any difference ends the trial. Then an iteration's games beside an iteration's update, as in training, in turns, with the old
engine and with the new one, also with more hub threads and fewer jobs, as the new one leaves the processor more room. The net's inputs are those with the two extra gems' columns, which the compact
engine needs; games are dealt with the six gems as always, so those columns stay zero and the net plays the same.
"""
import json, os, statistics as st, threading, time

ENGINE = os.path.join("data", "engine", "yomi2_engine.txt")


def settings(threads, workers, cores):
    """[(compact engine, hub threads, game workers)], today's setting first."""
    return list(dict.fromkeys([(0, threads, workers), (1, threads, workers), (1, max(threads, cores // 2), workers), (1, max(threads, cores // 2), max(4, workers // 2))]))


def verdict(seconds):
    """{setting: how much shorter its iteration is than today's, by medians, and whether it was in every round}; the first is today's. Pure."""
    first, *rest = seconds
    return {k: {"shorter": 1 - st.median(seconds[k]) / st.median(seconds[first]), "always": all(x < y for x, y in zip(seconds[k], seconds[first]))} for k in rest}


def installed(root="."):
    """The engine's path; stops with a reason where it is missing or was switched off by a difference."""
    f = os.path.join(root, ENGINE)
    dll = open(f, encoding="utf-8").read().strip() if os.path.exists(f) else ""
    if not dll or not os.path.exists(dll):
        raise SystemExit("the compact engine is not on this machine")
    if os.path.exists(dll + ".off"):
        raise SystemExit(f"the compact engine is off: {open(dll + '.off').read()}")
    return dll


def main(a):
    os.environ["YOMI_GEM_INPUTS"] = "1"
    import speedtest as S   # reads the setting
    import torch
    from ppo_update import pick_device, set_precision
    root = S.engine.ROOT; dll = installed(root); dev = pick_device(); set_precision(a.precision); cores = os.cpu_count() or 8
    todo = settings(int(os.environ.get("YOMI_HUB_CPU_THREADS") or max(1, min(4, cores // 4))), a.workers, cores); made = {}

    def bench(on, threads, check):
        os.environ.update(YOMI_ENGINE=str(on), YOMI_HUB_CPU_THREADS=str(threads), YOMI_ENGINE_CHECK=str(check))
        return S.Bench(a, dev)
    try:
        b = made["check"] = bench(1, todo[0][1], 4); b.play(a.workers, min(a.games, 512)); time.sleep(5)   # the old engine plays on for a moment
        b.play(a.workers, 64); b.hub.close(); del made["check"]; installed(root)
        for on, t, _ in todo:
            if (on, t) not in made: made[on, t] = bench(on, t, 200)
        for on, t, w in todo: made[on, t].play(w, 256)   # starts the workers
        r = made[todo[0][:2]].play(todo[0][2]); D = made[todo[0][:2]].data(r[1], r[2]); made[todo[0][:2]].update(D, a.precision)
        print(f"{D['n']} rows on {dev.type}, {a.precision}; {dll}", flush=True)
        secs, parts, alone = {k: [] for k in todo}, {k: [] for k in todo}, {k: [] for k in todo}
        for i in range(a.rounds):
            for k in todo if i % 2 == 0 else todo[::-1]:
                b = made[k[:2]]; box = {}; t0 = time.time()
                th = threading.Thread(target=lambda: box.update(p=b.play(k[2])[0])); th.start(); u = b.update(D, a.precision)[0]; th.join()
                if "p" not in box: raise SystemExit("the games beside the update failed")
                secs[k].append(time.time() - t0); p = b.hub.prof
                parts[k].append({"play": box["p"], "update": u, **{x: p[x] for x in ("gpu", "wait", "cpu_first", "cpu_linear", "cpu_rest", "worker_cpu", "hub_cpu", "batches", "decisions") if x in p}})
            print("round", i + 1, ", ".join(f"{'new' if on else 'old'} engine {t} threads {w} workers {v[-1]:.2f} s" for (on, t, w), v in secs.items()), flush=True)
        for k in todo:
            alone[k] = [made[k[:2]].play(k[2])[0] for _ in range(2)]
    finally:
        for b in made.values(): b.hub.close()
    installed(root)   # still on: no difference was found meanwhile
    v = verdict(secs)
    for (on, t, w), x in v.items():
        k = (on, t, w); print(f"new engine, {t} threads, {w} workers: iteration {100 * x['shorter']:.1f} % shorter{' in every round' if x['always'] else ''} ({st.median(secs[k]):.2f} s against {st.median(secs[todo[0]]):.2f}); "
                              f"games alone {min(alone[k]):.2f} s against {min(alone[todo[0]]):.2f}", flush=True)
    with open(a.json + ".tmp", "w", encoding="utf-8") as o:
        json.dump({"engine": os.path.basename(dll), "settings": [{"compact": k[0], "threads": k[1], "workers": k[2], "seconds": secs[k], "parts": parts[k], "alone": alone[k], **v.get(k, {})} for k in todo],
                   "machine": S.machine(dev), "precision": a.precision}, o, indent=1, default=str)
    os.replace(a.json + ".tmp", a.json)
