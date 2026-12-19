"""How well does the hand guesser read *kinds* of cards (the way human players do)? On held-out games: cross-entropy of
each hidden card's card type, and how well "holds at least one X" is predicted (AUC), guesser vs uniform redraw.

  python python/belief_classes.py --val data/full/belief/val.npz --net data/full/belief/net-0.bin
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # attic: the live modules are one level up
from belief import load_rows, BeliefNet, NR, NC, NG, OFF_ZONES
from act_head import read_table

TYPES = ["attack", "throw", "dodge", "low block", "high block", "full block", "ability"]


def load(path):
    import struct
    sd = {}
    with open(path, "rb") as f:
        n = struct.unpack("<i", f.read(4))[0]
        for _ in range(n):
            name = f.read(struct.unpack("<i", f.read(4))[0]).decode()
            nd = struct.unpack("<i", f.read(4))[0]
            shape = struct.unpack(f"<{nd}i", f.read(4 * nd))
            sd[name] = torch.from_numpy(np.frombuffer(f.read(4 * int(np.prod(shape))), "<f4").reshape(shape).copy())
    for old, new in (("l0", "body.0"), ("l1", "body.2")):   # files from before BeliefNet's body
        for k in ("weight", "bias"):
            if f"{old}.{k}" in sd:
                sd[f"{new}.{k}"] = sd.pop(f"{old}.{k}")
    widths = [sd[f"body.{2 * i}.weight"].shape[0] for i in range(sum(1 for k in sd if k.startswith("body.") and k.endswith(".weight")))]
    net = BeliefNet(nf=sd["body.0.weight"].shape[1], widths=widths)
    net.load_state_dict(sd)
    return net.eval()


def auc(score, label):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(len(score))
    pos = label.astype(bool); n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 - 1) / 2) / max(n1 * n0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--val", required=True); ap.add_argument("--net", required=True)
    a = ap.parse_args()
    X, H, U = load_rows([a.val])
    net = load(a.net)
    T = read_table()                                            # [nc, ng, nr, k]: k index 1..7 is the type one-hot
    typ = T[..., 1:8].argmax(-1) * (T[..., 0] > 0) + (T[..., 0] <= 0) * -1     # [nc, ng, nr]
    c1 = X[:, NC:2 * NC].argmax(1); g1 = X[:, 2 * NC + NG:2 * NC + 2 * NG].argmax(1)
    rt = typ[c1, g1]                                            # [B, nr] type of each rank for the opponent
    onehot = torch.stack([(rt == t).float() for t in range(len(TYPES))], -1)   # [B, nr, 7]
    with torch.no_grad():
        z = torch.cat([net(X[b:b + 8192]) for b in range(0, len(X), 8192)])
    def per_card(zz):
        p = torch.softmax(zz + torch.log(U.clamp_min(1e-9)) + (U <= 0) * -1e9, -1)       # per hidden card
        return p
    pu, pg = per_card(torch.zeros_like(z)), per_card(z)
    for name, p in (("uniform", pu), ("guesser", pg)):
        print(f"  {name:8s} exact-card cross-entropy per hidden card {-(H * p.clamp_min(1e-12).log()).sum() / H.sum():.4f}")
    hid_t = torch.einsum("br,brt->bt", H, onehot)                # hidden cards per type
    n_hidden = H.sum(1, keepdim=True)
    print(f"{len(X)} held-out openers, {H.sum(1).mean():.2f} hidden cards each")
    for name, p in (("uniform", pu), ("guesser", pg)):
        pt = torch.einsum("br,brt->bt", p, onehot).clamp_min(1e-9)
        ce = -(hid_t * pt.log()).sum() / hid_t.sum()
        print(f"  {name:8s} type cross-entropy per hidden card {ce:.4f}")
    print("holds at least one, AUC (0.5 = no idea), uniform -> guesser; share of openers where true:")
    for t, nm in enumerate(TYPES):
        lab = (hid_t[:, t] > 0).numpy()
        if lab.mean() in (0, 1):
            continue
        # chance of at least one, approximating draws as independent
        su = 1 - (1 - torch.einsum("br,br->b", pu, onehot[..., t])) ** n_hidden[:, 0]
        sg = 1 - (1 - torch.einsum("br,br->b", pg, onehot[..., t])) ** n_hidden[:, 0]
        print(f"  {nm:11s} {auc(su.numpy(), lab):.3f} -> {auc(sg.numpy(), lab):.3f}   ({lab.mean():.0%})")

    # Speed relative to my own hand: does the opponent hold an attack (throw) faster than my fastest one?
    sp = torch.full(T.shape[:3] + (2,), 99.0)                   # [nc, ng, nr, attack/throw] speed, 99 = not that kind
    for j, lo in enumerate((8, 24)):
        has = T[..., lo:lo + 16].sum(-1) > 0
        sp[..., j] = torch.where(has, T[..., lo:lo + 16].argmax(-1).float(), torch.tensor(99.0))
    c0 = X[:, :NC].argmax(1); g0 = X[:, 2 * NC:2 * NC + NG].argmax(1)
    mine = (X[:, OFF_ZONES:OFF_ZONES + NR] * 4).round() > 0     # ranks in my hand
    my_sp = torch.where(mine[..., None], sp[c0, g0], torch.tensor(99.0)).amin(1)       # [B, 2] my fastest
    opp_sp = sp[c1, g1]                                         # [B, nr, 2]
    print("holds one faster than my fastest (AUC, uniform -> guesser; share where true; rows where I hold that kind):")
    for j, nm in enumerate(("attack", "throw")):
        for strict, tag in ((True, "faster"), (False, "as fast or faster")):
            beats = (opp_sp[..., j] < my_sp[:, j:j + 1]) if strict else (opp_sp[..., j] <= my_sp[:, j:j + 1])
            beats = beats.float()
            ok = (my_sp[:, j] < 99).numpy()
            lab = ((H * beats).sum(1) > 0).numpy()[ok]
            if lab.mean() in (0, 1):
                continue
            su = (1 - (1 - (pu * beats).sum(1)) ** n_hidden[:, 0]).numpy()[ok]
            sg = (1 - (1 - (pg * beats).sum(1)) ** n_hidden[:, 0]).numpy()[ok]
            print(f"  {nm} {tag:17s} {auc(su, lab):.3f} -> {auc(sg, lab):.3f}   ({lab.mean():.0%}; {ok.mean():.0%} of rows)")


if __name__ == "__main__":
    main()
