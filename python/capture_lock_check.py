"""Records on the GPU from both sides at once (python/capture_lock.py): the hub in this process records a graph for every batch it runs (YOMI_HUB_REGRAPH=1) while the trainer's side records its
training step again for every minibatch, clears its cache and synchronizes. With the lock nothing may fail and the games must stay the same; without it (YOMI_CAPTURE_LOCK=0) the same run should
fail, which shows that it does force the overlap. usage: capture_lock_check.py <net.pt> [seconds]; it runs itself twice, once each way. Exit 1 if the run with the lock fails."""
import os, subprocess, sys, time


def run(path, seconds):
    import copy, threading, torch
    import capture_lock
    import hub as gpu_hub
    from graph_step import GraphStep
    from nets import load_net
    from ppo_update import autocast, free_cache, ppo_update, set_precision, sync
    dev = torch.device("cuda"); set_precision("bf16"); ac = autocast(dev, "bf16")
    hub = gpu_hub.Hub(inproc=True); net = load_net(path, hub.F, hub.A, dev); play_net = copy.deepcopy(net)
    play = lambda games, **k: hub.play(play_net, [("net", "net", games, 700_000 + 1000 * i) for i in range(8)], [-1] * 8, [None] * 8, k=64, seed=11, **k)
    res, rows = play(40, record=True, dense=False); winners = lambda: {(r["worker"], r["game"]): r["winner"] for r in play(10, greedy=True)[0]}   # results come in the order the workers finish
    first, second = winners(), winners(); alone = sum(second[k] != w for k, w in first.items())
    print(f"control, the hub alone twice: {alone} of {len(first)} greedy games changed", flush=True)
    if len(first) != 80 or first.keys() != second.keys() or alone > 4: print("failed: the games are not the same with nothing beside them, so this check cannot tell"); os._exit(1)
    fs, legal, n, nf = rows["fs"], rows["m"], len(rows["a"]), hub.F; A, LP = rows["a"].long(), rows["lp"]
    G = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0); opt = torch.optim.Adam(net.parameters(), lr=1e-6, fused=True)
    step = GraphStep(net, opt, batch=1024, clip=0.2, alpha=0.1, value_coef=0.5, max_grad_norm=1.0, ac=ac, hide_from=2521, dev=dev)
    usual = step.run
    def again(i):   # recorded for every minibatch
        with capture_lock.held(): step.graph = None
        return usual(i)
    step.run = again
    calls, changed, failed, end = [0], [], [], time.time() + seconds
    def games():
        try:
            while time.time() < end and not failed:
                now = winners(); other = sum(now.get(k) != w for k, w in first.items()); changed.append(other)
                if other > 4: raise RuntimeError(f"{other} of {len(first)} games changed")   # batches of another make-up may round a rare game differently
                calls[0] += 1
        except BaseException as e: failed.append(f"hub: {type(e).__name__}: {e}")
    t = threading.Thread(target=games); t.start()
    try:
        while time.time() < end and not failed:
            step.rows(fs, legal, nf)
            ppo_update(net, opt, copy.deepcopy(net).eval(), n, lambda i: (gpu_hub.densify(fs, i, nf), legal[i]), A, LP, G, G * 0.5, clip=0.2, alpha=0.1, epochs=1, batch=1024, dev=dev, ac=ac, hide_from=2521, once=16384, graph=step)
            free_cache(dev); sync(dev)
    except BaseException as e: failed.append(f"trainer: {type(e).__name__}: {str(e)[:200]}")
    t.join(60)
    print(f"{step.recorded} recordings by the trainer beside {calls[0]} calls of the hub, at most {max(changed, default=0)} of {len(first)} greedy games changed;", "failed: " + " | ".join(failed) if failed else "nothing failed", flush=True)
    os._exit(1 if failed or not calls[0] or not step.recorded else 0)


if __name__ == "__main__":
    path, seconds = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 25
    if os.environ.get("YOMI_HUB_REGRAPH") == "1": run(path, seconds)
    env = dict(os.environ, YOMI_HUB_REGRAPH="1", YOMI_HUB_INPROC="1", YOMI_HUB_LISTEN="off"); code = {}
    for name, lock in (("with the lock", "1"), ("without it", "0")):
        print(name + ":", flush=True)
        code[name] = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), path, str(seconds)], env=dict(env, YOMI_CAPTURE_LOCK=lock), timeout=seconds + 120).returncode
    print("RESULT", "the lock FAILED" if code["with the lock"] else "the lock holds" + (", and is needed" if code["without it"] else "; but nothing failed without it either, so this run proves little"))
    sys.exit(1 if code["with the lock"] else 0)
