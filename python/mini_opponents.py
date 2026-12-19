"""Flawed opponents for the in-context exploitation test (docs/future-tests/in-context-opponent.md), mini-game v1.

An opponent is a fixed policy probs[info set, vocab action], a deliberate distortion of the equilibrium policy: tilt an
action up or down, never or always take it, add noise, or play the equilibrium's most likely action as a pure strategy.
Because the mini-game tree is solved exactly, every opponent has

  floor    the value to a player who ignores the opponent and plays the equilibrium policy,
  ceiling  the value of the exact best response to this opponent (the most any adapting player can win from it),

each averaged over the two seats (payoffs to the learner, range -1 to 1). A learner that does not know which opponent it
faces (no memory across games) can still play the best response to the *mixture* of the family (its prior): "prior-BR".
Its value against each opponent is exact too: Kuhn's theorem makes a type mixture equal to the reach-weighted average
behaviour policy. The room that memory can add is ceiling - max(floor, prior-BR) per opponent.

  python python/mini_opponents.py --data data/mini/v1/dataset --out data/mini/opponents-v1

writes <out>.json (all numbers, the family spec and held-out marks) and <out>.txt (the table).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_exact import load_tree


class Game:
    """The solved game: tree, legality mask, equilibrium policy, and exact evaluation of policy pairs."""

    def __init__(self, data):
        self.data = data
        self.t, self.M, self.keys, self.meta, self.actmap, self.player = load_tree(data)
        self.actions = self.meta["actions"]
        self.legal = self.M > 0
        P = np.load(os.path.join(data, "policy.npy")).astype(np.float64)
        self.eq = self.norm(P)
        self.nI = len(self.keys)

    def norm(self, P):
        """Zero illegal actions, renormalise over legal ones (uniform where nothing is left)."""
        P = np.where(self.legal, np.maximum(P, 0.0), 0.0)
        s = P.sum(1, keepdims=True)
        U = self.legal / np.maximum(self.legal.sum(1, keepdims=True), 1)
        return np.where(s > 1e-12, P / np.maximum(s, 1e-300), U)

    def value(self, p0, p1):
        """Expected payoff to P0 when P0 plays p0 and P1 plays p1."""
        return float(self.t.node_values(self.t.edge_probs(p0, p1))[0])

    def br(self, opp, learner_seat):
        """(value of the exact best response, value of the equilibrium policy) for a learner in `learner_seat`
        against the opponent policy `opp` (payoffs to the learner)."""
        eq = self.eq
        pe = self.t.edge_probs(eq, opp) if learner_seat == 0 else self.t.edge_probs(opp, eq)
        b, v_eq, _, _ = self.t.best_response(pe, learner_seat)
        return float(b), float(v_eq)

    def both(self, opp):
        """Seat-averaged (ceiling, floor) against an opponent that plays `opp` in either seat."""
        c0, f0 = self.br(opp, 0)
        c1, f1 = self.br(opp, 1)
        return (c0 + c1) / 2, (f0 + f1) / 2

    def usage(self):
        """How often the equilibrium takes each vocab action (reach weighted, both players)."""
        t = self.t
        pe = t.edge_probs(self.eq)
        rch = t.reach(pe)
        d = t.is_dec_edge
        w = np.bincount(t.edge_vocab[d], weights=(rch[t.edge_parent[d]] * pe[d]), minlength=len(self.actions))
        return w / w.sum()


def br_policy(G, opp):
    """The exact best response to `opp` as one policy array (the best action at every info set the opponent's play reaches
    for the learner, the equilibrium elsewhere): rows of seat-0 info sets answer `opp` playing P1, rows of seat-1 info sets
    answer `opp` playing P0."""
    t = G.t
    P = G.eq.copy()
    for seat in (0, 1):
        pe = t.edge_probs(G.eq, opp) if seat == 0 else t.edge_probs(opp, G.eq)
        _, _, _, bra = t.best_response(pe, seat)
        cf = t.reach(pe, exclude_player=seat)
        dn = np.nonzero((t.type == 2) & (t.player == seat))[0]
        w = np.bincount(t.infoset[dn], weights=cf[dn], minlength=G.nI)
        rows = np.nonzero((G.player == seat) & (bra >= 0) & (w > 1e-12))[0]
        P[rows] = 0.0; P[rows, bra[rows]] = 1.0
    return G.norm(P)


def seat_value(G, learner, opp):
    """Seat-averaged payoff to the learner policy `learner` against `opp` playing either seat."""
    v0 = G.value(learner, opp)      # learner is P0
    v1 = -G.value(opp, learner)     # learner is P1
    return (v0 + v1) / 2


# ---- the flaw family ------------------------------------------------------------------------------------------------

def tilt(G, a, k):
    """Equilibrium with action `a` made exp(k) times as likely wherever it is legal (k < 0: avoided)."""
    P = G.eq.copy(); j = G.actions.index(a)
    P[:, j] *= np.exp(k)
    return G.norm(P)


def never(G, a):
    P = G.eq.copy(); j = G.actions.index(a)
    only = G.legal.sum(1) == 1
    P[~only, j] = 0.0
    return G.norm(P)


def always(G, a):
    """Take `a` whenever it is legal, the equilibrium elsewhere."""
    P = G.eq.copy(); j = G.actions.index(a)
    has = G.legal[:, j]
    P[has] = 0.0; P[has, j] = 1.0
    return G.norm(P)


def noisy(G, eps):
    return G.norm((1 - eps) * G.eq + eps * (G.legal / np.maximum(G.legal.sum(1, keepdims=True), 1)))


def pure(G):
    """The equilibrium's most likely action everywhere (a deterministic, exploitable strategy)."""
    P = np.zeros_like(G.eq); P[np.arange(G.nI), np.argmax(np.where(G.legal, G.eq, -1), 1)] = 1.0
    return G.norm(P)


def family(G, min_usage=0.03):
    """[(name, kind, params, policy, held_out)] for the actions the equilibrium really uses. Roughly one in four is held
    out: whole kinds (always, noise) and the strongest tilts of two actions, to test generalisation to unseen flaws."""
    use = G.usage()
    acts = [a for a, u in zip(G.actions, use) if u >= min_usage and a != "-"]
    out = []
    for a in acts:
        for k in (-1.5, -0.7, 0.7, 1.5):
            out.append((f"tilt {a} {k:+.1f}", "tilt", dict(a=a, k=k), tilt(G, a, k), False))
        out.append((f"never {a}", "never", dict(a=a), never(G, a), False))
        out.append((f"always {a}", "always", dict(a=a), always(G, a), True))
    for eps in (0.2, 0.5):
        out.append((f"noise {eps}", "noise", dict(eps=eps), noisy(G, eps), True))
    out.append(("pure", "pure", {}, pure(G), False))
    for i, a in enumerate(acts[:2]):   # the strongest tilts of the first two actions are held out
        for j, (n, kd, pr, pol, held) in enumerate(out):
            if kd == "tilt" and pr["a"] == a and abs(pr["k"]) == 1.5:
                out[j] = (n, kd, pr, pol, True)
    return out


def prior_mixture(G, pols, weights=None):
    """The behaviour policy equivalent to drawing one of `pols` once per game (Kuhn): for each info set the opponent's
    own-reach-weighted average of the policies. One array serves both seats (info sets belong to one player)."""
    t = G.t
    n = len(pols); w = np.ones(n) / n if weights is None else np.asarray(weights, float) / np.sum(weights)
    num = np.zeros_like(G.eq); den = np.zeros(G.nI)
    for pl in (0, 1):
        for p, wk in zip(pols, w):
            pe = t.edge_probs(p)
            own = t.own_reach(pe[:], pl)   # probability that `pl`'s own choices (under p) lead to each node
            # reach of each node by the opponent's own choices only (their reach in the info set, chance and the other
            # player counted as 1): that is the weight of this type at the info set
            dn = np.nonzero((t.type == 2) & (t.player == pl))[0]
            r = np.bincount(t.infoset[dn], weights=own[dn], minlength=G.nI)
            # average over the info set's nodes: weight by own-reach (same for all nodes of one info set by perfect recall)
            cnt = np.bincount(t.infoset[dn], minlength=G.nI)
            r = r / np.maximum(cnt, 1)
            num += wk * r[:, None] * p * (G.player == pl)[:, None]
            den += wk * r * (G.player == pl)
    return G.norm(np.where(den[:, None] > 1e-300, num / np.maximum(den[:, None], 1e-300), G.eq))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini/v1/dataset")
    ap.add_argument("--out", default="data/mini/opponents-v1")
    ap.add_argument("--limit", type=int, default=0, help="only the first N opponents (a smoke test)")
    a = ap.parse_args()
    t0 = time.time()
    G = Game(a.data)
    use = G.usage()
    print("equilibrium action usage: " + ", ".join(f"{x} {u:.2f}" for x, u in zip(G.actions, use)), flush=True)
    c, f = G.both(G.eq)
    print(f"equilibrium vs itself: ceiling {c:+.4f} floor {f:+.4f} (the game value to P0 is {G.value(G.eq, G.eq):+.4f})", flush=True)
    fam = family(G)
    if a.limit:
        fam = fam[:a.limit]
    pols = [x[3] for x in fam]
    prior = prior_mixture(G, pols)
    prior_br = br_policy(G, prior)
    print(f"prior mixture of {len(pols)} opponents built; its best response scored below  [{time.time() - t0:.0f}s]", flush=True)
    rows = []
    for name, kind, params, pol, held in fam:
        ceil, floor = G.both(pol)
        pbr = seat_value(G, prior_br, pol)
        rows.append(dict(name=name, kind=kind, params=params, held_out=held, ceiling=ceil, floor=floor, prior_br=pbr, gap=ceil - floor,
                         room_for_memory=ceil - max(floor, pbr)))
        print(f"{name:14s} {'held' if held else '    '}  floor {floor:+.3f}  prior-BR {pbr:+.3f}  ceiling {ceil:+.3f}  gap {ceil - floor:+.3f}  memory room {ceil - max(floor, pbr):+.3f}  [{time.time() - t0:.0f}s]", flush=True)
    gaps = np.array([r["gap"] for r in rows])
    room = np.array([r["room_for_memory"] for r in rows]); pb = np.array([r["prior_br"] - r["floor"] for r in rows])
    print(f"{len(rows)} opponents: mean gap (ceiling - floor) {gaps.mean():.3f}, median {np.median(gaps):.3f}, max {gaps.max():.3f}; "
          f"prior-BR beats the floor by {pb.mean():+.3f} on average; room left for memory {room.mean():.3f} on average", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(rows=rows, usage=dict(zip(G.actions, use.tolist()))), open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
