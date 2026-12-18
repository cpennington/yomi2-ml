"""Combine mini-game matchup variants into one game: a chance node at the root deals a matchup (uniformly), then the
matchup's own tree. One net plays every matchup and both seats; the features gain one-hots of my character and the
opponent's character at the FRONT (2 * nc columns, the layout python/char_adapter.py masks on), then the variant's own
602 features. Info sets never span matchups (keys are prefixed with the matchup), so exact exploitability of the
combined game is the mean over matchups, and mini_selfplay grades it per matchup with python/mini_exact.py.

  python python/mini_combine.py --root data/mini/m-h3 --chars Grave,Valerie,... [--ordered] --out data/mini/multi-h3
Writes <out>/dataset in the export layout plus variants.json (name, game, node offset, info-set range per matchup).
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder of variants from mini_variant.py (exported datasets)")
    ap.add_argument("--chars", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    chars = a.chars.split(","); nc = len(chars)
    names = [f"{x}-{y}" for x in chars for y in chars]
    T = {k: [] for k in ("type", "player", "infoset", "edge_start", "edge_count", "value", "child", "prob")}
    F, Mk, P, V, R, A, PL, keys, vinfo = [], [], [], [], [], [], [], [], []
    K = len(names)
    # root chance node
    T["type"].append(np.array([1], np.int8)); T["player"].append(np.array([-1], np.int8)); T["infoset"].append(np.array([-1], np.int32))
    T["edge_start"].append(np.array([0], np.int32)); T["edge_count"].append(np.array([K], np.int32)); T["value"].append(np.array([0], np.float32))
    no, eo, io = 1, K, 0
    root_child = []
    meta0 = None
    for k, name in enumerate(names):
        d = os.path.join(a.root, name, "dataset")
        g = lambda n: np.load(os.path.join(d, n))
        t = {n: np.load(os.path.join(d, f"tree_{n}.npy")) for n in T}
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8")); meta0 = meta0 or meta
        assert meta["actions"] == meta0["actions"] and meta["features"] == meta0["features"]
        nN, nE, nI = len(t["type"]), len(t["child"]), len(g("mask.npy"))
        for n in ("type", "player", "edge_count", "value", "prob"):
            T[n].append(t[n])
        T["infoset"].append(np.where(t["infoset"] >= 0, t["infoset"] + io, t["infoset"]).astype(t["infoset"].dtype))
        T["edge_start"].append((t["edge_start"] + eo).astype(np.int64))
        T["child"].append((t["child"] + no).astype(np.int64))
        root_child.append(no)
        x0, x1 = name.split("-")
        pl = g("player.npy")
        oh = np.zeros((nI, 2 * nc), np.float32)
        me = np.where(pl == 0, chars.index(x0), chars.index(x1)); op = np.where(pl == 0, chars.index(x1), chars.index(x0))
        oh[np.arange(nI), me] = 1; oh[np.arange(nI), nc + op] = 1
        F.append(np.concatenate([oh, g("features.npy").astype(np.float32)], 1))
        Mk.append(g("mask.npy")); P.append(g("policy.npy")); V.append(g("value.npy")); R.append(g("reach.npy") / K)
        A.append(g("actmap.npy")); PL.append(pl)
        keys += [f"{name}|{s}" for s in open(os.path.join(d, "keys.txt"), encoding="utf-8").read().splitlines()]
        v = json.load(open(os.path.join(a.root, name, "variant.json")))
        s = json.load(open(os.path.join(a.root, name, "summary.json")))
        vinfo.append({"name": name, "game": v["game"], "node": no, "infosets": [io, io + nI], "value_p0": s["value_p0"],
                      "cfr_exploitability": s["exploitability"]})
        no += nN; eo += nE; io += nI
    T["child"].insert(0, np.array(root_child, np.int64)); T["prob"].insert(0, np.full(K, 1.0 / K, T["prob"][0].dtype))
    out = os.path.join(a.out, "dataset"); os.makedirs(out, exist_ok=True)
    for n, parts in T.items():
        arr = np.concatenate(parts)
        if n in ("edge_start", "child"): arr = arr.astype(np.int64)
        np.save(os.path.join(out, f"tree_{n}.npy"), arr)
    np.save(os.path.join(out, "features.npy"), np.concatenate(F)); np.save(os.path.join(out, "mask.npy"), np.concatenate(Mk))
    np.save(os.path.join(out, "policy.npy"), np.concatenate(P)); np.save(os.path.join(out, "value.npy"), np.concatenate(V))
    np.save(os.path.join(out, "reach.npy"), np.concatenate(R)); np.save(os.path.join(out, "actmap.npy"), np.concatenate(A))
    np.save(os.path.join(out, "player.npy"), np.concatenate(PL))
    open(os.path.join(out, "keys.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(keys) + "\n")
    meta = dict(meta0); meta["features"] = [f"me_{c}" for c in chars] + [f"op_{c}" for c in chars] + meta0["features"]
    meta["game"] = f"combined: {K} matchups of {a.chars}"; meta["combined"] = {"chars": chars, "variants": vinfo}
    meta["infosets"] = io
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), indent=1)
    json.dump(vinfo, open(os.path.join(a.out, "variants.json"), "w"), indent=1)
    print(f"{K} matchups, {no:,} nodes, {eo:,} edges, {io:,} info sets -> {out}")


if __name__ == "__main__":
    main()
