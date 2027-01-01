"""How many processor threads should the games' networks get on this Mac beside the shorter update, and what would they cost on its graphics cores? python/mac_trial.py --threads 4,6,8, a job of the
Mac's queue, about ten minutes: the first five only warm the Mac up. Cold it is a quarter faster for two to four minutes, and what is faster then need not be faster in a job of hours.
Taking turns shares one temperature: a form that heats the Mac more slows the others down too, so compare the winner's first long job with an earlier one.

1. An iteration's games beside an iteration's update (the form "live", as exploiter jobs run it), in turns with each number of threads. Everything else stays the same, the compact engine included.
2. As many network batches as an iteration's games ask for, of the same size, run by a second program on the graphics cores, alone and beside the update. No game is played in this part: it shows how much
   the update and such batches hold each other up, so whether networks on the graphics cores could shorten an iteration at all. The batches hold random inputs, and nothing waits for a game.
"""
import json, os, statistics as st, subprocess, sys, threading, time

WARM = 300   # seconds of iterations before the first one counts


def verdict(seconds):
    """{threads: how much shorter the iteration is than with the first number, by medians, and in how many rounds}. Pure."""
    first = next(iter(seconds))
    return {t: {"shorter": 1 - st.median(s) / st.median(seconds[first]), "rounds": sum(x < y for x, y in zip(s, seconds[first])), "of": len(s)} for t, s in seconds.items() if t != first}


def timed(f, *k):
    t = time.time(); f(*k); return time.time() - t


def beside(f, g):
    """(seconds until both are done, f's own, g's own), side by side; an error in g stops the trial."""
    box = {}; t = time.time(); th = threading.Thread(target=lambda: box.update(g=timed(g))); th.start(); u = timed(f); th.join()
    if "g" not in box: raise SystemExit("what ran beside the update failed")
    return time.time() - t, u, box["g"]


class Load:
    """The second program: run() has it send the batches through the net and returns when they are done."""

    def __init__(self, net, batches, rows):
        self.p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), net, str(batches), str(rows)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._answer()

    def _answer(self):
        if self.p.stdout.readline().strip() != "ok": raise SystemExit("the network batches on the graphics cores failed")

    def run(self):
        self.p.stdin.write("go\n"); self.p.stdin.flush(); self._answer()

    def close(self):
        self.p.stdin.close(); self.p.wait(20)


def load(path, batches, rows):
    """The second program's side: a pass per batch and the answers read back each time, as the games need them before they go on."""
    import torch
    import engine
    from hub import Hub
    from nets import load_net
    from ppo_update import autocast, pick_device
    h = Hub(); F, A = h.F, h.A; h.close(); dev = pick_device(); net = load_net(path, F, A, dev).eval(); ac = autocast(dev, "bf16")
    x = (torch.rand(rows, F) < 0.05).to(torch.uint8); m = torch.ones(rows, A, dtype=torch.bool)

    @torch.no_grad()
    def go(n):
        for _ in range(n):
            with ac(): lo, v = net(x.to(dev).float(), m.to(dev))
            torch.cat([lo.float().argmax(-1, keepdim=True).float(), v.float().reshape(-1, 1)], 1).cpu()
    go(20); print("ok", flush=True)
    for _ in sys.stdin: go(batches); print("ok", flush=True)


def main(a, S, b, play, update, dev, still_on):
    """still_on() stops the trial if the compact engine was switched off. b: speedtest's Bench with the first number of threads; play(games, hub) and update(form, seed): mac_trial's."""
    import torch
    threads = [int(t) for t in a.threads.split(",")]; hubs, more = {threads[0]: b.hub}, []; second = None
    try:
        for t in threads[1:]:
            os.environ["YOMI_HUB_CPU_THREADS"] = str(t); hubs[t] = S.Hub(); more.append(hubs[t])
        for h in hubs.values(): play(256, h)   # starts the workers
        for _ in range(2): update("live", 0)
        warm, k = time.time() + WARM, 0
        while time.time() < warm: beside(lambda: update("live", k), lambda: play(a.games, hubs[threads[k % len(threads)]])); k += 1
        print(f"warm after {k} iterations", flush=True)
        secs, parts = {t: [] for t in threads}, {t: [] for t in threads}
        for i in range(a.rounds):
            for t in threads if i % 2 == 0 else threads[::-1]:
                whole, u, p = beside(lambda: update("live", i), lambda: play(a.games, hubs[t])); prof = hubs[t].prof; secs[t].append(whole)
                parts[t].append({"play": p, "update": u, **{k: prof[k] for k in ("gpu", "wait", "cpu_first", "cpu_linear", "cpu_rest", "worker_cpu", "hub_cpu", "batches", "decisions") if k in prof}})
            print("round", i + 1, ", ".join(f"{t} threads {s[-1]:.2f} s (games {parts[t][-1]['play']:.2f}, update {parts[t][-1]['update']:.2f})" for t, s in secs.items()), flush=True)
        last = parts[threads[0]][-1]; batches = int(last["batches"]); rows = max(1, round(last["decisions"] / batches)); second = Load(a.net, batches, rows); second.run()
        gpu = {"batches": batches, "rows": rows, "update": [], "load": [], "update beside": [], "load beside": []}
        for i in range(max(3, a.rounds // 2)):
            gpu["update"].append(timed(update, "live", i)); gpu["load"].append(timed(second.run)); _, u, p = beside(lambda: update("live", i), second.run); gpu["update beside"].append(u); gpu["load beside"].append(p)
            print(f"graphics cores, round {i + 1}:", ", ".join(f"{k} {gpu[k][-1]:.2f} s" for k in ("update", "load", "update beside", "load beside")), flush=True)
    finally:
        for h in more: h.close()
        if second: second.close()
    still_on(); v = verdict(secs)
    for t, x in v.items():
        print(f"{t} threads: iteration {100 * x['shorter']:.1f} % shorter than with {threads[0]}, in {x['rounds']} of {x['of']} rounds ({st.median(secs[t]):.2f} s against {st.median(secs[threads[0]]):.2f})", flush=True)
    print(f"{batches} batches of {rows} rows on the graphics cores: {st.median(gpu['load']):.2f} s alone, {st.median(gpu['load beside']):.2f} beside the update; the update {st.median(gpu['update']):.2f} s alone, "
          f"{st.median(gpu['update beside']):.2f} beside them", flush=True)
    with open(a.json + ".tmp", "w", encoding="utf-8") as o:
        json.dump({"verdict": v, "seconds": secs, "parts": parts, "graphics": gpu, "machine": S.machine(dev), "precision": a.precision, "workers": a.workers}, o, indent=1, default=str)
    os.replace(a.json + ".tmp", a.json)


if __name__ == "__main__":
    load(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
