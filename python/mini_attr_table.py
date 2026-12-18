"""Table of the target-side attribution by turn (mini_diag.py section 4) over several nets and variants.

  python python/mini_attr_table.py [--root data/mini]
Reads every <variant>/**/attr-<tag>.json under the short and long robustness sets and prints, per matchup, length and
net: exploitability, then per turn the performance-difference share vs the exploiter (raw and per decision), the
Shapley share over turns and the old exploiter-side share.
"""
import argparse, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = [("Grave mirror", "v1", "m-h5/Grave-Grave"), ("Gwen vs Rook", "m-h4/Gwen-Rook", "m-h5/Gwen-Rook"),
        ("Grave vs Valerie", "v3", "m-h5/Grave-Valerie"), ("Valerie vs Zane", "m-h4/Valerie-Zane", "m-h5/Valerie-Zane")]


def old_by_turn(j):
    """Exploiter-side shares regrouped by turn (combo choices left out, as in the old labels)."""
    out = {}
    e = j["exploitability"]
    for lab, r in j["by_type"].items():
        if lab.startswith("turn "):
            t = lab.split()[1].rstrip("+")
            out[t] = out.get(t, 0) + r["gain"] / e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "mini"))
    a = ap.parse_args()
    lines = ["| Matchup | Length | Net | Exploitability | Perf-diff share by turn (per decision) | Shapley share by turn (per decision) "
             "| Old exploiter-side share |", "|---|---|---|---|---|---|---|"]
    for name, short, long_ in SETS:
        for length, v in (("hand 4 (3 decision turns)", short), ("hand 5 (4 decision turns)", long_)):
            for f in sorted(glob.glob(os.path.join(a.root, v, "**", "attr-*.json"), recursive=True)):
                j = json.load(open(f)); ts = j["target_side"]["turns"]
                tag = os.path.basename(f)[5:-5]
                pd = " / ".join(f"{r['pdl_br_share']:.0%} ({r['pdl_br_per_dec']:.2f})" for r in ts.values())
                sv = " / ".join(f"{r['shapley_share']:.0%} ({r['shapley_per_dec']:.2f})" for r in ts.values() if "shapley_share" in r)
                old = " / ".join(f"{t} {x:.0%}" for t, x in old_by_turn(j).items())
                lines.append(f"| {name} | {length} | {'supervised' if tag == 'sup' else 'self-play 700 (last)' if tag == 'sp' else tag} "
                             f"| {j['exploitability']:.4f} | {pd} | {sv} | {old} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
