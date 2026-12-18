"""Make mini-game matchup variants in one command, and list them.

  python python/mini_variant.py make --c0 Grave --c1 Valerie [--hand 4] [--deck0 auto] [--deck1 auto] [--export] [--net]
  python python/mini_variant.py batch --chars Grave,Valerie,... [--hand 4] [--ordered] [--export] [--net]
  python python/mini_variant.py list [--root data/mini/m-h4]

make: solves the matchup with CFR+ (Yomi.Mini solve) into data/mini/m-h<hand>/<c0>-<c1>/ (policy.tsv, summary.json,
variant.json with the game options), and optionally exports the dataset (--export, ~400 MB at hand 4, ~15 MB at hand 3)
and trains the supervised warm-start net (--net, needs --export). An existing step is skipped. --fp16 stores the exported
features as float16 (half the disk and GPU memory; the values are k/n fractions, error under 2e-4), for hand-5 variants
(~2 GB each instead of ~4.5). --extra adds game options (e.g. "--life 8").
Decks: 'auto' = three normals (A; C, else B, else D; E) + throw + low block + high block + dodge where the character has
them, so every character loads (Rook has no dodge; Argagarg, Geiger, Troq, ... have no C).
batch: every pairing of the given characters, including mirrors (unordered with --ordered off: c0 <= c1 in list order;
--ordered: both seat orders). list: a table of all variants under --root.
"""
import argparse, csv, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINI = os.path.join(ROOT, "src", "Yomi.Mini", "bin", "Release", "net8.0", "Yomi.Mini.exe")
PY = sys.executable
IDS = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "Throw": "T", "Low Block": "L", "High Block": "H", "Dodge": "G"}
DISTINCT = ["Grave", "Valerie", "Setsuki", "Gwen", "Midori", "Vendetta", "Zane", "Geiger", "Rook", "Troq"]


def cards_of(char):
    rows = list(csv.reader(open(os.path.join(ROOT, "dumps", "cards.csv"), encoding="utf-8-sig")))
    h = rows[0]; ty, amt = h.index("Type"), h.index("Amount in deck")
    cur, have = None, []
    for r in rows[1:]:
        if len(r) <= ty: continue
        if r[0] and not r[ty] and not r[amt]: cur = r[0]; continue
        if cur == char and r[0] in IDS and r[ty] in ("Attack", "Throw", "Low Block", "High Block", "Full Block", "Dodge"):
            have.append(IDS[r[0]])
    if not have:
        sys.exit(f"no cards for {char}")
    return have


def auto_deck(char):
    have = cards_of(char)
    mid = next(c for c in ("C", "B", "D") if c in have)
    return ",".join(["A", mid, "E"] + [c for c in ("T", "L", "H", "G") if c in have])


def game_args(v):
    return (["--c0", v["c0"], "--c1", v["c1"], "--deck0", v["deck0"], "--deck1", v["deck1"], "--hand", str(v["hand"])]
            + v.get("extra", "").split())


def make(c0, c1, hand=4, deck0="auto", deck1="auto", export=False, net=False, target=0.0005, iters=3000, root=None,
         fp16=False, extra=""):
    v = {"c0": c0, "c1": c1, "hand": hand,
         "deck0": auto_deck(c0) if deck0 == "auto" else deck0, "deck1": auto_deck(c1) if deck1 == "auto" else deck1}
    if extra:
        v["extra"] = extra
    v["game"] = " ".join(game_args(v))
    d = os.path.join(root or os.path.join(ROOT, "data", "mini", f"m-h{hand}"), f"{c0}-{c1}")
    os.makedirs(d, exist_ok=True)
    json.dump(v, open(os.path.join(d, "variant.json"), "w"), indent=1)
    if not os.path.exists(os.path.join(d, "summary.json")):
        t = time.time()
        subprocess.run([MINI, "solve", *game_args(v), "--iters", str(iters), "--target", str(target), "--out", d],
                       check=True, capture_output=True, text=True)
        print(f"{c0}-{c1}: solved in {time.time() - t:.0f}s", flush=True)
    if export and not os.path.exists(os.path.join(d, "dataset", "features.npy")):
        t = time.time()
        subprocess.run([MINI, "export", *game_args(v), "--policy", os.path.join(d, "policy.tsv"), "--out", os.path.join(d, "dataset")]
                       + (["--fp16"] if fp16 else []), check=True, capture_output=True, text=True)
        print(f"{c0}-{c1}: exported in {time.time() - t:.0f}s", flush=True)
    if net and not os.path.exists(os.path.join(d, "net", "net.pt")):
        t = time.time()
        r = subprocess.run([PY, os.path.join(ROOT, "python", "mini_supervised.py"), "--data", os.path.join(d, "dataset"), "--game", v["game"],
                            "--epochs", "60", "--hidden", "512", "--reach-weight", "0.5", "--holdout", "0.1"],
                           check=True, capture_output=True, text=True)
        open(os.path.join(d, "net.log"), "w").write(r.stdout)
        print(f"{c0}-{c1}: net trained in {time.time() - t:.0f}s: {r.stdout.strip().splitlines()[-1]}", flush=True)
    return d


def table(root):
    rows = []
    for name in sorted(os.listdir(root)):
        s = os.path.join(root, name, "summary.json")
        if not os.path.exists(s): continue
        j = json.load(open(s)); v = json.load(open(os.path.join(root, name, "variant.json")))
        net = os.path.join(root, name, "net", "policy.tsv")
        rows.append((name, v["deck0"], v["deck1"], j["nodes"], j["infosets"], j["seconds"], j["value_p0"], j["exploitability"],
                     j.get("uniform_exploitability", float("nan"))))
    lines = ["| Matchup (P0-P1) | Decks | Nodes | Info sets | Solve s | Value to P0 | Exploitability | Uniform |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} / {r[2]} | {r[3]:,} | {r[4]:,} | {r[5]:.0f} | {r[6]:+.3f} | {r[7]:.5f} | {r[8]:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "batch", "list"])
    ap.add_argument("--c0"); ap.add_argument("--c1")
    ap.add_argument("--chars", default=",".join(DISTINCT[:8]))
    ap.add_argument("--hand", type=int, default=4)
    ap.add_argument("--deck0", default="auto"); ap.add_argument("--deck1", default="auto")
    ap.add_argument("--ordered", action="store_true")
    ap.add_argument("--export", action="store_true"); ap.add_argument("--net", action="store_true")
    ap.add_argument("--target", type=float, default=0.0005); ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--root", default=None)
    ap.add_argument("--fp16", action="store_true", help="store exported features as float16")
    ap.add_argument("--extra", default="", help="extra game options, e.g. \"--life 8\"")
    a = ap.parse_args()
    root = a.root or os.path.join(ROOT, "data", "mini", f"m-h{a.hand}")
    if a.cmd == "make":
        print(make(a.c0, a.c1 or a.c0, a.hand, a.deck0, a.deck1, a.export, a.net, a.target, a.iters, root, a.fp16, a.extra))
    elif a.cmd == "batch":
        ch = a.chars.split(",")
        pairs = [(x, y) for i, x in enumerate(ch) for j, y in enumerate(ch) if a.ordered or j >= i]
        for x, y in pairs:
            make(x, y, a.hand, "auto", "auto", a.export, a.net, a.target, a.iters, root, a.fp16, a.extra)
        txt = table(root); open(os.path.join(root, "matchups.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
    else:
        print(table(root))


if __name__ == "__main__":
    main()
