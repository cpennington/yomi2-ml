"""The analysis of one mismatch (which decisions, which characters, which habits) over many pairs, and what they share. (2026-12-23, Cale: "across all of our big mismatches in either exploiters or the strong nets")

  python python/mismatch_sweep.py --out NAME winner=path>loser=path ...     # runs swap_test.py (arms and --map) and card_habits.py for each pair, then the report
  python python/mismatch_sweep.py --out NAME --report                       # the report only, from the stored blobs
  python python/mismatch_sweep.py --out NAME --compare                      # do the winners find the same gaps? Every pair against every other (Cale, 2026-12-25: successive exploiters)

Report: per pair the loser's most and least exploited characters, the part of the gain that comes from combat cards, and the clearest changes of the winner's card mix; then the loser's
characters averaged over the pairs (is one weak everywhere?) and the habits found in most pairs. Env as python/swap_test.py. A pair that fails is named at the end and leaves the others alone."""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ARMS = "all,card,between,combo,other"


def shared(gains):
    """gains: {pair: {character: gain}} -> [(character, mean of its gain minus the pair's mean, in how many pairs it is among the top five)], most exploited first. Pure."""
    chars = sorted({c for v in gains.values() for c in v}); rel = {p: {c: v[c] - np.mean(list(v.values())) for c in v} for p, v in gains.items()}
    top = {p: set(sorted(v, key=v.get)[-5:]) for p, v in gains.items()}
    return sorted(((c, float(np.mean([v[c] for v in rel.values() if c in v])), sum(c in t for t in top.values())) for c in chars), key=lambda x: -x[1])


def habits(H, least=0.05):
    """H: {pair: (kinds, chars)} of card_habits blobs -> [(loser's character, kind, mean change, pairs with a change of at least `least` the same way)], widest first. Pure."""
    v = {}
    for kinds, chars in H.values():
        for c, x in chars.items():
            if c != "all":
                for k, d in zip(kinds, x["change"]):
                    v.setdefault((c, k), []).append(d)
    out = [(c, k, float(np.mean(d)), sum(abs(x) >= least and np.sign(x) == np.sign(np.mean(d)) for x in d)) for (c, k), d in v.items()]
    return sorted(out, key=lambda x: (-x[3], -abs(x[2])))


def agreement(V, E):
    """V: {pair: vector}, E: {pair: its standard errors} -> (pairs, correlation matrix, reliability of each pair). Reliability is the share of a vector's spread that is not sampling noise:
    two pairs with the same true profile correlate by about the root of the product of theirs. Pure."""
    P = list(V); r = [max(0.0, 1 - float(np.mean(np.square(E[p])) / np.var(V[p]))) for p in P]
    return P, np.corrcoef([V[p] for p in P]), r


def blobs(name):
    from yomi.db import get_blob
    def blob(kind, p):
        b = get_blob(f"data/full/exp/{name}-{kind}-{p}.json"); return json.loads(b) if isinstance(b, str) else b
    return blob


def compare(name, pairs):
    blob = blobs(name); G, GE, H, HE = {}, {}, {}, {}
    for p in pairs:
        m, h = blob("map", p), blob("habits", p)
        if not (m and h):
            print(f"{p}: incomplete"); continue
        v = m["map"]["against character"]; C = sorted(v); a = np.array([v[c][2] for c in C]); G[p] = a - a.mean(); GE[p] = np.array([v[c][3] for c in C])
        H[p] = np.concatenate([h["chars"][c]["change"] for c in C]); HE[p] = np.concatenate([h["chars"][c]["change_se"] for c in C])
    for title, V, E in (("where they gain (the loser's character, above the pair's average)", G, GE), ("what they play instead (change of the card mix, by the loser's character)", H, HE)):
        P, K, r = agreement(V, E); print(f"{title}: correlation of every two pairs; last column: reliability")
        for i, p in enumerate(P):
            print(f"  {i:2} {p:15}" + "".join(f"{x:6.2f}" for x in K[i]) + f"  | {r[i]:.2f}")


def report(name, pairs):
    blob = blobs(name)
    G, H = {}, {}
    print("pair             gain   card  between combo  other | loser's most exploited characters                          | least")
    for p in pairs:
        a, m, h = blob("arms", p), blob("map", p), blob("habits", p)
        if not (a and m and h):
            print(f"{p}: incomplete"); continue
        g = {r["arm"]: r["gain"] for r in a["rows"]}; v = {c: x[2] for c, x in m["map"]["against character"].items()}; o = sorted(v, key=v.get, reverse=True); G[p] = v; H[p] = (h["kinds"], h["chars"])
        print(f"{p:15} {g['all']:+.3f} {g['card']:+.3f} {g['between']:+.3f} {g['combo']:+.3f} {g['other']:+.3f} | " + ", ".join(f"{c} {v[c]:+.2f}" for c in o[:4]) + " | " + ", ".join(f"{c} {v[c]:+.2f}" for c in o[-2:]))
        for c in o[:2]:
            x = h["chars"][c]; t = np.argsort(-np.abs(x["change"]))[:3]; s = np.argsort(-np.array(x["mix"]))[:3]
            print(f"      {c}: plays " + ", ".join(f"{h['kinds'][i]} {x['mix'][i]:.2f}" for i in s) + "; answered with " + ", ".join(f"{h['kinds'][i]} {x['change'][i]:+.2f}" for i in t))
    if len(G) > 1:
        P = list(G); C = sorted(set.intersection(*(set(v) for v in G.values()))); K = np.corrcoef([[G[p][c] for c in C] for p in P]); n = len(P)
        print(f"agreement on the weak characters: mean correlation between pairs {(K.sum() - n) / (n * n - n):.2f}")
        print("character: gain above its pair's average, times in the top five of", n)
        print("  " + "\n  ".join(f"{c:12} {d:+.3f}  {t}" for c, d, t in shared(G)))
        print("changes of the winner's cards found in most pairs (at least 0.05)")
        print("  " + "\n  ".join(f"against {c:12} {k:20} {d:+.2f}  in {t} of {n}" for c, k, d, t in habits(H)[:25]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pairs", nargs="*"); ap.add_argument("--out", required=True); ap.add_argument("--report", action="store_true"); ap.add_argument("--compare", action="store_true"); a = ap.parse_args()
    from yomi.db import get_blob, put_blob
    LIST = f"data/full/exp/{a.out}-pairs.json"
    if a.report or a.compare:
        return (compare if a.compare else report)(a.out, get_blob(LIST))
    names, bad = [], []
    for x in a.pairs:
        w, l = x.split(">"); names.append(f"{w.split('=')[0]}-{l.split('=')[0]}")
    put_blob(LIST, names)
    for x, p in zip(a.pairs, names):
        w, l = x.split(">"); env = dict(os.environ)
        if "gems8" in x:
            env["YOMI_GEM_INPUTS"] = "1"   # island N's nets have six inputs more; the others are widened with zeros
        for kind, cmd in (("arms", ["swap_test.py", "--games", "2048", "--arms", ARMS]), ("map", ["swap_test.py", "--map", "--games", "16384"]), ("habits", ["card_habits.py", "--games", "1024"])):
            r = subprocess.run([sys.executable, os.path.join(HERE, cmd[0]), *cmd[1:], "--out", f"{a.out}-{kind}-{p}", w, l], env=env, capture_output=True, text=True)
            if r.returncode:
                bad.append(f"{p} {kind}"); print(f"{p} {kind} failed:\n" + (r.stdout + r.stderr)[-800:], flush=True)
        print(f"{p} done", flush=True)
    report(a.out, names); len(names) > 1 and compare(a.out, names)   # one pair has nothing to compare with
    if bad:
        raise SystemExit("failed: " + ", ".join(bad))


if __name__ == "__main__":
    main()
