"""Which hub threads and game workers make an exploiter iteration fastest on this Mac (bash run.sh tune, about three minutes, nothing else running).

Each setting plays an iteration's games beside an iteration's update, as training does, in turns (three rounds, so heat hits all of them alike).
Writes tune-<time>.json; `bash run.sh train` uses the newest one. First the hub's networks are checked against PyTorch.
"""
import argparse, json, os, statistics as st, sys, threading, time

import speedtest as S   # first: it sets the environment the engine reads
import mac_share
from ppo_update import pick_device, set_precision


def settings(cores):
    """[(hub threads, workers)]: the default first."""
    q = max(1, min(4, cores // 4)); half = max(2, cores // 2)
    return list(dict.fromkeys([(q, cores), (half, cores), (half, max(2, cores * 3 // 4)), (max(2, cores * 3 // 4), max(2, cores * 3 // 4)), (half, half), (q * 3 // 2, cores)]))


def best(times):
    """The setting with the lowest median time; the default (the first) unless another is at least 2% faster."""
    med = {k: st.median(v) for k, v in times.items()}; first = next(iter(med)); b = min(med, key=med.get)
    return b if med[b] < 0.98 * med[first] else first


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default="nets/net.pt"); ap.add_argument("--games", type=int, default=2048); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--precision", default="bf16")
    a = ap.parse_args(); a.target = None
    dev = pick_device(); set_precision(a.precision); benches = {}
    todo = settings(os.cpu_count() or 8); times = {k: [] for k in todo}; parts = {}
    try:
        for t, _ in todo:
            if t not in benches:
                os.environ["YOMI_HUB_CPU_THREADS"] = str(t); benches[t] = S.Bench(a, dev)
        b0 = next(iter(benches.values()))
        S.network_check(b0.hub, b0.net)
        if not S.report["checks"]["network"]["ok"]:
            raise SystemExit("the hub's networks do not match PyTorch: no tuning")
        for t, b in benches.items():
            r = b.play(max(w for t_, w in todo if t_ == t), 256)   # starts the workers
        r = b0.play(todo[0][1]); D = b0.data(r[1], r[2]); b0.update(D, a.precision)
        for i in range(a.rounds):
            for k in todo if i % 2 == 0 else todo[::-1]:
                b = benches[k[0]]; box = {}; t0 = time.time()
                th = threading.Thread(target=lambda: box.update(p=b.play(k[1])[0])); th.start(); u = b0.update(D, a.precision)[0]; th.join()
                times[k].append(time.time() - t0); p = b.hub.prof
                parts.setdefault(k, []).append({"play": box["p"], "update": u, **{x: p[x] for x in ("gpu", "cpu", "wait", "cpu_first", "cpu_linear", "cpu_rest", "cpu_sample", "worker_cpu", "hub_cpu", "batches", "decisions") if x in p}})
            print("round", i + 1, ", ".join(f"{t} threads {w} workers {v[-1]:.2f} s" for (t, w), v in times.items()), flush=True)
    finally:
        for b in benches.values():
            b.hub.close()
    t, w = best(times)
    out = os.path.join(mac_share.ROOT, time.strftime("tune-%Y%m%d-%H%M%S.json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"best": {"threads": t, "workers": w}, "machine": S.machine(dev), "checks": S.report["checks"], "settings": [{"threads": k[0], "workers": k[1], "seconds": v, "parts": parts[k]} for k, v in times.items()]}, f, indent=1, default=str)
    print(f"best: {t} hub threads, {w} workers, {st.median(times[(t, w)]):.2f} s per iteration (now: {st.median(times[todo[0]]):.2f} s). Training uses it from the next start.", flush=True)
    mac_share.send(mac_share.ROOT)


if __name__ == "__main__":
    main()
