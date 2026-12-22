"""Character technique audit (rules-review idea 4, 2026-12-22): how often does Setsuki's draw-4 trigger fire, and how often is it nearly missed?

  python python/technique_audit.py data/full/exp/ledger/E-hard-50*.pt        (CPU; rows recorded by combat_credit.py collect)

Speed of the Fox: at the start of EITHER player's turn Setsuki draws 4 if she holds 4 or fewer cards (YPhase_TurnStart.cs). Rows are the learner's decisions only, so a turn start is read
from the learner's first row of a new turn against its last row of the turn before: the deck loses 4 (trigger), plus 2 on her own turn (the normal draw). The hand at the turn start is then
the new hand minus those draws; a start counts as clean only if that hand agrees with the trigger (4 or fewer if and only if she drew). The opponent's Setsuki is read the same way from the
public hand and deck counts, only at the starts of the learner's own turns (on the opponent's turns the learner's first row comes after their main phase).
Combo stops: decisions in the combo phase (31) where she ended the combo although a card could be played, by cards in hand at that moment.
"""
import collections
import sys
import numpy as np
import torch

SETSUKI, NC, NR = 3, 22, 57
LIFE, HAND, DECK, SHUF = 56, 62, 63, 61          # my columns; the opponent's are 10 further
PH, COMBO = 931, 10                              # phase one-hot; index of phase "31" in the sorted vocabulary
TURN, ACTIVE = 1011, 1012


def load(path):
    D = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    X = D["X"]
    who = X[:, :2 * NC].float()
    keep = ((who[:, SETSUKI] > 0) | (who[:, NC + SETSUKI] > 0)).nonzero()[:, 0]
    cols = [SETSUKI, NC + SETSUKI] + list(range(LIFE, LIFE + 20)) + [TURN, ACTIVE, PH + COMBO]
    x = torch.stack([X[:, c][keep] for c in cols], 1).float().numpy()
    names = action_names()
    return x, D["key"][keep].numpy(), D["actor"][keep].numpy(), D["a"][keep].numpy(), D["m"][keep].numpy() > 0, D["result"], names


def action_names():
    import json, pathlib
    v = json.loads((pathlib.Path(__file__).parent.parent / "data/full/vocab.json").read_text())
    assert sorted(v["phases"])[COMBO] == "31"
    return [f"{a} {k}" for a in ("play", "click", "opp_play", "opp_click") for k in range(NR)] + sorted(m for m in v["move_templates"] if " " not in m) + ["other"]


def starts(x, key, actor, opp):
    """Turn starts of Setsuki (opp: the opponent's): list of (game, own turn, hand at the start, drew 4, clean, row before, row after)."""
    o = 10 if opp else 0
    c = lambda col: x[:, 2 + col - LIFE + o]
    hand, deck, shuf = np.rint(c(HAND) * 10), np.rint(c(DECK) * 40), c(SHUF)
    turn, act = np.rint(x[:, 22] * 30), x[:, 23] > 0.5
    out = []
    for g in np.unique(key):
        idx = np.nonzero(key == g)[0]
        if x[idx[0], 1 if opp else 0] <= 0:
            continue
        for i, j in zip(idx[:-1], idx[1:]):
            if turn[j] != turn[i] + 1 or shuf[j] != shuf[i] or (opp and not act[j]):   # skip turns without a decision and reshuffles
                continue
            own = bool(act[j]) != opp
            drop = deck[i] - deck[j] - (2 if own else 0)
            trig = drop >= 4
            h = hand[j] - (2 if own else 0) - (4 if trig else 0)
            out.append((int(g), own, int(h), trig, (h <= 4) == trig, i, j))
    return out


def report(name, st):
    n = len(st); clean = [s for s in st if s[4]]
    print(f"  {name}: {n} turn starts in {len({s[0] for s in st})} games, {len(clean) / max(n, 1):.1%} read cleanly")
    for own in (True, False):
        s = [t for t in clean if t[1] == own]
        if not s:
            continue
        h = collections.Counter(min(t[2], 10) for t in s)
        print(f"    start of {'her own' if own else 'the other'} turn ({len(s)}): drew 4 {np.mean([t[3] for t in s]):.1%} | hand " +
              "  ".join(f"{k}{'+' if k == 10 else ''}:{h[k] / len(s):.0%}" for k in range(11)))


def near(x, key, a, m, names, st):
    """What she could still have done in the turn before a start with 5 cards (one too many): shares of those starts."""
    col = {n: names.index(n) for n in ("c_done", "c_powerup", "c_ability")}
    out = collections.Counter(); n = 0
    for g, own, h, trig, clean, i, j in st:
        if not clean or h != 5:
            continue
        n += 1
        t = [k for k in range(max(0, i - 400), i + 1) if key[k] == key[i] and np.rint(x[k, 22] * 30) == np.rint(x[i, 22] * 30)]
        combo = [k for k in t if x[k, 24] > 0.5]
        out["ended on a combo decision"] += x[i, 24] > 0.5
        out["a combo choice between cards"] += any(m[k, :4 * NR].sum() > 1 for k in combo)
        out["passed up a power-up"] += any(m[k, col["c_powerup"]] and a[k] == col["c_done"] for k in t)
        out["passed up the ability"] += any(m[k, col["c_ability"]] and a[k] == col["c_done"] for k in t)
    print(f"    starts with 5 cards ({n}): " + ", ".join(f"{k} {v / max(n, 1):.0%}" for k, v in out.items()))


def price(all_starts):
    """Win rate by hand at the start next to what life, hand and meter alone predict (logistic, games as clusters)."""
    F = np.array([f for f, _, _, _ in all_starts]); h = np.array([q for _, q, _, _ in all_starts]); y = np.array([w for _, _, w, _ in all_starts], float)
    g = np.array([k for _, _, _, k in all_starts])
    Z = np.c_[np.ones(len(F)), F]; w = np.zeros(Z.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-Z @ w)); w += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(w)), Z.T @ (y - p))
    r = y - 1 / (1 + np.exp(-Z @ w))
    for k in range(2, 10):
        s = h == k
        gs = np.unique(g[s], return_inverse=True)[1]; c = np.bincount(gs, r[s])
        print(f"    hand {k}: {s.sum():5d} starts, win rate {y[s].mean():.3f}, above what life, their hand and meter predict {r[s].mean():+.3f} (se {np.sqrt((c ** 2).sum()) / s.sum():.3f})")


def main():
    pooled = []
    for path in sys.argv[1:]:
        x, key, actor, a, m, result, names = load(path)
        key = key.astype(np.int64) * 2 + actor
        print(path)
        for who, opp in (("learner", False), ("opponent", True)):
            report(who, starts(x, key, actor, opp))
        st = starts(x, key, actor, False)
        near(x, key, a, m, names, st)
        won = {}
        for gk in np.unique(key):
            r = result.get(int(gk) // 2) if isinstance(result, dict) else None
            won[int(gk)] = None if r is None else r["winner"] == int(gk) % 2
        for g, own, h, trig, clean, i, j in st:
            if clean and won[g] is not None:   # the state before the turn's draws: life of both, their hand and both meters, whose turn
                b = x[i]; pooled.append(([x[j, 2], x[j, 12], b[18], b[3], b[13], float(own)], h, won[g], f"{path}:{g}"))
        mine, combo = x[:, 0] > 0, x[:, 24] > 0.5
        hand = np.rint(x[:, 2 + HAND - LIFE] * 10)
        play = m[:, :4 * NR].any(1); stop = np.array([names[i] == "c_done" for i in a])
        rows = mine & combo & play
        print(f"    learner's combo decisions with a card left to play ({rows.sum()}): stopped, by cards in hand: " +
              "  ".join(f"{h}:{stop[rows & (hand == h)].mean():.0%} of {(rows & (hand == h)).sum()}" for h in range(1, 10) if (rows & (hand == h)).any()))
    print(f"\nall files, the learner's Setsuki: {len(pooled)} turn starts")
    price(pooled)


if __name__ == "__main__":
    main()
