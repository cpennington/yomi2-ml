"""Does a shorter form of the update give the same step on this Mac, and does it make an iteration faster? A job of the Mac's queue (kind "trial"; docs/mac.md), about four minutes.

  python python/mac_trial.py --net NET --json OUT [--workers 16] [--rounds 5] [--seeds 6]        on the Mac, by python/mac_run.py
  python python/mac_queue.py trial NAME NET                                                      on the desktop: queues it, first in line

Three forms of one exploiter update (policy, separate critic, hand guesser), on real rows of the net against itself:
  now    as the Mac trains today: the magnet and the guesser's targets worked out again in every minibatch
  once   both worked out once before the first epoch (YOMI_UPDATE_ONCE)
  live   once, and the step on the input columns that are not zero in every row (YOMI_LIVE_COLUMNS, python/graph_step.py, without a recording: that needs an NVIDIA GPU)
Accuracy: every form takes the same update from the same start, for several orders of the rows; "order" is today's form with yet another order, which shows what no change at all looks like.
Speed: each form beside an iteration's games, as in training, in turns, so heat hits all of them alike; and once alone.
"""
import argparse, copy, itertools, json, os, statistics as st, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ONCE = 16384
FORMS = ("now", "once", "live")


def verdict(kl, apart, seconds):
    """What the numbers say. Pure.
    kl: {form: its KL from the start over today's, less 1, one per seed}; apart: {form: squared difference from today's weights, as a share of the change squared}, "order" too in both;
    seconds: {form: [iteration times]}. A form is the same step if its KL is within 1 % (or three standard errors, at most 2 %) and its weights are no further away than another order's."""
    out = {}
    for f in FORMS[1:]:
        m, se = st.mean(kl[f]), st.stdev(kl[f]) / len(kl[f]) ** 0.5
        out[f] = {"kl": m, "kl_se": se, "apart": apart[f], "same": abs(m) <= max(0.01, min(0.02, 3 * se)) and apart[f] <= apart["order"],
                  "shorter": 1 - st.median(seconds[f]) / st.median(seconds["now"]), "always_shorter": all(x < y for x, y in zip(seconds[f], seconds["now"]))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True); ap.add_argument("--json", required=True); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--precision", default="bf16")
    ap.add_argument("--engine", action="store_true", help="the compact engine against the old one instead (python/mac_engine_trial.py)")
    ap.add_argument("--threads", help="comma list: numbers of hub threads beside the shorter update instead, the first is today's (python/mac_threads_trial.py)")
    a = ap.parse_args(argv); a.target = None
    if a.engine:
        import mac_engine_trial
        return mac_engine_trial.main(a)
    import speedtest as S   # first: it sets the environment the engine reads
    import torch, torch.nn as nn, torch.nn.functional as F
    from aux_losses import BeliefAux
    from belief import NR, opener_cols
    from graph_step import GraphStep
    from hub import densify
    from ppo_update import autocast, pick_device, ppo_update, set_precision, sync
    if a.threads: os.environ["YOMI_HUB_CPU_THREADS"] = a.threads.split(",")[0]
    on = os.environ.get("YOMI_ENGINE") == "1"   # the job means the compact engine: without it the times would be the old one's (mac-threads-1, 2026-12-31)
    if on:
        from mac_engine_trial import installed
        installed(S.engine.ROOT)
    dev = pick_device(); set_precision(a.precision); ac = autocast(dev, a.precision); b = S.Bench(a, dev); hide = S.HIDE
    try:
        torch.manual_seed(6); magnet = copy.deepcopy(b.net).eval(); b.net.bel = nn.Linear(b.net.pi.in_features, NR).to(dev); b.net.last_h = magnet.last_h = None

        def play(games, hub=None):   # as speedtest.Bench.play, but the rows keep the hidden columns, as in training: the critic and the guesser need them
            b.seed += 1_000_000; specs, seat = S.specs_for(games, a.workers, b.seed)
            return (hub or b.hub).play(b.net, specs, seat, [b.target] * a.workers, k=64, record=True, seed=b.seed % 1000, feature_limit=hide, record_limit=0, dense=False)
        play(256); D = b.data(*play(a.games)); n = D["n"]; A = D["a"].long()
        print(f"{n} rows on {dev.type}, {a.precision}", flush=True)

        def update(form, seed):
            """(seconds, the policy after it, its statistics, steps by the short form)."""
            pol, crit = copy.deepcopy(b.net).train(), copy.deepcopy(b.net).train(); opt, opt_c = (torch.optim.Adam(z.parameters(), 3e-4, fused=dev.type == "cuda") for z in (pol, crit))
            step = GraphStep(pol, opt, batch=4096, clip=0.2, alpha=0.02, value_coef=0.5, max_grad_norm=1.0, ac=ac, hide_from=hide, dev=dev, critic=crit, opt_c=opt_c, live=True, capture=False) if form == "live" else None
            torch.manual_seed(100 + seed); sync(dev); t = time.time()
            if step: step.rows(D["fs"], D["m"], b.F)
            s = ppo_update(pol, opt, magnet, n, lambda i: (densify(D["fs"], i, b.F), D["m"][i]), A, D["lp"], D["g"], D["adv"], clip=0.2, alpha=0.02, epochs=2, batch=4096, dev=dev, ac=ac,
                           critic=crit, opt_c=opt_c, hide_from=hide, aux=BeliefAux(0.5, hide, opener_cols(), [0.0] * 3), once=0 if form == "now" else ONCE, graph=step)
            sync(dev); return time.time() - t, pol, s, step.steps if step else 0

        if a.threads:
            import mac_threads_trial
            return mac_threads_trial.main(a, S, b, play, update, dev, (lambda: installed(S.engine.ROOT)) if on else lambda: None)

        @torch.no_grad()
        def logits(m):
            out = []
            for k in range(0, n, ONCE):
                x = densify(D["fs"], torch.arange(k, min(k + ONCE, n), device=dev), b.F); x[:, hide:] = 0; out.append(F.log_softmax(m(x, D["m"][k:k + ONCE])[0].float(), -1))
            return out
        start = logits(magnet); w0 = b.net.state_dict()

        def far(m):
            return sum(float((p.exp() * (p - q) * D["m"][k * ONCE:k * ONCE + ONCE]).sum()) for k, (p, q) in enumerate(zip(logits(m), start))) / n

        def time_of(f, *k):
            t = time.time(); f(*k); return time.time() - t
        change = lambda m: torch.cat([(v.float() - w0[k].float()).flatten() for k, v in m.state_dict().items() if not k.startswith("bel.")]).cpu()
        R, alone = {}, {f: [] for f in FORMS}
        for s in range(a.seeds):
            for f in (*FORMS, "order"):
                t, m, stats, steps = update("now" if f == "order" else f, s + (50 if f == "order" else 0))
                if not all(v == v and abs(v) < 1e9 for v in stats.values()):
                    raise SystemExit(f"{f}: statistics not finite: {stats}")
                if f == "live" and not steps:
                    raise SystemExit("the short form took no step")
                R[f, s] = far(m), change(m)
                if f in alone and s: alone[f].append(t)   # the first ones warm up
            print("order", s, {f: round(R[f, s][0], 6) for f in (*FORMS, "order")}, flush=True)
        size = st.mean(float(R["now", s][1].square().sum()) for s in range(a.seeds)); kl, apart, common = {}, {}, {}
        for f in ("once", "live", "order"):
            d = [R[f, s][1] - R["now", s][1] for s in range(a.seeds)]; kl[f] = [R[f, s][0] / R["now", s][0] - 1 for s in range(a.seeds)]
            apart[f] = st.mean(float(x @ x) for x in d) / size; common[f] = st.mean(float(x @ y) for x, y in itertools.combinations(d, 2)) / size
        secs, parts = {f: [] for f in FORMS}, {f: [] for f in FORMS}
        for i in range(a.rounds):
            for f in FORMS if i % 2 == 0 else FORMS[::-1]:
                box = {}; t0 = time.time(); th = threading.Thread(target=lambda: box.update(p=time_of(play, a.games))); th.start(); u = update(f, i)[0]; th.join()
                if "p" not in box: raise SystemExit("the games beside the update failed")
                secs[f].append(time.time() - t0); parts[f].append({"play": box["p"], "update": u})
            print("round", i + 1, ", ".join(f"{f} {v[-1]:.2f} s" for f, v in secs.items()), flush=True)
    finally:
        b.hub.close()
    if on: installed(S.engine.ROOT)   # still on: no difference was found meanwhile
    v = verdict(kl, apart, secs)
    for f, x in v.items():
        print(f"{f}: {'the same step' if x['same'] else 'NOT THE SAME STEP'} (KL {100 * x['kl']:+.2f} %, se {100 * x['kl_se']:.2f}; weights apart {x['apart']:.4f}, another order {apart['order']:.4f}); "
              f"iteration {100 * x['shorter']:.1f} % shorter, update alone {st.median(alone[f]):.2f} s against {st.median(alone['now']):.2f}", flush=True)
    with open(a.json + ".tmp", "w", encoding="utf-8") as o:
        json.dump({"verdict": v, "kl": kl, "apart": apart, "common": common, "seconds": secs, "parts": parts, "alone": alone, "rows": n, "machine": S.machine(dev), "precision": a.precision, "workers": a.workers}, o, indent=1, default=str)
    os.replace(a.json + ".tmp", a.json)


if __name__ == "__main__":
    main()
