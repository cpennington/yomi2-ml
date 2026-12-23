"""A planner on top of the built-in AI, on the CPU: win rate over Hard's own in the same seats and deals.

  python python/planner_batch.py --exe data/engine-main/Yomi.Headless.exe --out NAME main:2,16,2 main:1,16,2 [--games 1600] [--procs 16]

Every agent (Yomi.Headless batch --agent0/--agent1) plays GAMES/2 games from each seat against Hard, seeds from 90000; the baseline is Hard against Hard on the same seeds.
Prints the paired gain and its standard error; stores the blob data/full/exp/NAME.json."""
import argparse, glob, gzip, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import engine


def gain(won, base):
    """Mean of won - base over paired games, and its standard error."""
    d = [int(a) - int(b) for a, b in zip(won, base)]
    m = sum(d) / len(d)
    return m, (sum((x - m) ** 2 for x in d) / len(d)) ** .5 / len(d) ** .5


def winners(folder):
    """{seed: (winner, error)} of a batch folder."""
    out = {}
    for f in glob.glob(os.path.join(folder, "*.gz")):
        for l in gzip.open(f, "rt", encoding="utf-8"):
            if l.strip():
                g = json.loads(l); out[g["seed"]] = (g["winner"], g.get("error"))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("agents", nargs="+"); ap.add_argument("--exe", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=1600); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--seed", type=int, default=90000); a = ap.parse_args()
    half, res = a.games // 2, {}
    with tempfile.TemporaryDirectory() as tmp:
        def play(a0, a1):
            engine.hold_for_pause()
            d = tempfile.mkdtemp(dir=tmp)
            subprocess.run([os.path.abspath(a.exe), "batch", "--games", str(half), "--seed", str(a.seed), "--procs", str(a.procs), "--out", d, "--agent0", a0, "--agent1", a1], check=True, stdout=subprocess.DEVNULL)
            return winners(d)
        base = play("builtin", "builtin")
        for ag in a.agents:
            t = time.time(); won, b, bad = [], [], 0
            for seat in (0, 1):
                for s, (w, err) in play(*((ag, "builtin") if seat == 0 else ("builtin", ag))).items():
                    if err or w < 0 or base[s][0] < 0:
                        bad += 1; continue
                    won.append(w == seat); b.append(base[s][0] == seat)
            g, se = gain(won, b)
            res[ag] = dict(games=len(won), win=sum(won) / len(won), gain=g, se=se, unfinished=bad, seconds=time.time() - t)
            print(f"{ag:16s} win {res[ag]['win']:.4f}  gain {g:+.4f} (se {se:.4f})  {len(won)} games, {bad} unfinished, {time.time() - t:.0f} s", flush=True)
    from yomi.db import put_blob
    put_blob(f"data/full/exp/{a.out}.json", dict(seed=a.seed, results=res))


if __name__ == "__main__":
    main()
