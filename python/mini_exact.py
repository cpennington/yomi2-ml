"""Exact tree computations on the mini-game's exported tree (`Yomi.Mini export`), in numpy:
on-policy node values, reach probabilities, info-set values and action values, best responses with a per-info-set
breakdown of the best-response gain, and policy files <-> probability arrays.

A policy is an array probs[info set, vocab action] (the dataset's action vocabulary, meta["actions"]); illegal
actions are ignored. Values are payoffs to P0 unless noted.

Used by mini_selfplay.py (game sampling, Tree), mini_exploit_check.py and mini_diag.py.
"""
import os
import numpy as np


class Tree:
    def __init__(self, d):
        g = lambda n: np.load(os.path.join(d, f"tree_{n}.npy"))
        self.type, self.player, self.infoset = g("type"), g("player"), g("infoset")
        self.es, self.ec, self.value = g("edge_start"), g("edge_count"), g("value")
        self.child, prob = g("child"), g("prob").astype(np.float64)
        self.prob = prob
        # cumulative probability of each chance edge within its node
        self.cum = np.zeros_like(prob)
        chance = np.nonzero(self.type == 1)[0]
        for n in chance:
            s, c = self.es[n], self.ec[n]
            self.cum[s:s + c] = np.cumsum(prob[s:s + c])
            self.cum[s + c - 1] = 1.0 + 1e-9
        self.max_ec = int(self.ec.max())
        # chance sampling by one searchsorted: blocks in edge order, each chance block's cumulative probabilities offset by
        # 2 * its rank, so the first edge with cum >= u is found for every sampled node at once
        has = np.nonzero(self.ec > 0)[0]
        rank = np.zeros(len(self.type), dtype=np.int64)
        rank[has[np.argsort(self.es[has], kind="stable")]] = np.arange(len(has))
        self.block_rank = rank
        E_ = len(self.child)
        par_ = np.repeat(np.arange(len(self.type)), self.ec)
        e_ = np.repeat(self.es, self.ec) + (np.arange(E_) - np.repeat(np.cumsum(self.ec) - self.ec, self.ec))
        self.gkey = np.empty(E_); self.gkey[e_] = 2.0 * rank[par_] + np.where(self.type[par_] == 1, self.cum[e_], 0.0)
        # parent node and action position of every edge, for own-reach propagation
        # (a node's edges are contiguous at es[n], but edge blocks are not in node order)
        E = len(self.child)
        start = np.repeat(np.cumsum(self.ec) - self.ec, self.ec)
        pos = np.arange(E) - start
        e_idx = np.repeat(self.es, self.ec) + pos
        self.edge_parent = np.empty(E, dtype=np.int64); self.edge_parent[e_idx] = np.repeat(np.arange(len(self.type)), self.ec)
        self.edge_pos = np.empty(E, dtype=np.int64); self.edge_pos[e_idx] = pos
        d = np.zeros(len(self.type), dtype=np.int64)
        for _ in range(200):
            nd = d.copy(); nd[self.child] = d[self.edge_parent] + 1
            if (nd == d).all(): break
            d = nd
        self.node_depth = d
        self.depth = int(d.max()) + 1
        self._vocab = None

    def set_vocab(self, actmap, n_infosets):
        """edge_vocab[e] = vocab action of a decision edge (-1 elsewhere), from the dataset's actmap."""
        inv = np.full((n_infosets, actmap.shape[1]), -1)
        for v in range(actmap.shape[1]):
            ok = actmap[:, v] >= 0
            inv[np.nonzero(ok)[0], actmap[ok, v]] = v
        self.is_dec_edge = self.type[self.edge_parent] == 2
        self.edge_I = self.infoset[self.edge_parent]
        self.edge_vocab = np.full(len(self.child), -1)
        self.edge_vocab[self.is_dec_edge] = inv[self.edge_I[self.is_dec_edge], self.edge_pos[self.is_dec_edge]]
        self.n_infosets = n_infosets
        # edges grouped by the parent's depth, for level-by-level passes
        ed = self.node_depth[self.edge_parent]
        order = np.argsort(ed, kind="stable")
        bounds = np.searchsorted(ed[order], np.arange(self.depth + 1))
        self.edges_at = [order[bounds[k]:bounds[k + 1]] for k in range(self.depth)]
        self.par_at = []   # per level: (unique parent nodes, each edge's index into them)
        for e in self.edges_at:
            u, inv = np.unique(self.edge_parent[e], return_inverse=True)
            self.par_at.append((u, inv))

    def own_reach(self, probs_pos, player):
        """Per-node probability that `player`'s own choices lead there, given action probabilities per edge
        (probs_pos[e] = probability of the edge's action at its info set)."""
        par = self.edge_parent
        own = (self.type[par] == 2) & (self.player[par] == player)
        w = np.where(own, probs_pos, 1.0)
        r = np.ones(len(self.type))
        for _ in range(self.depth):
            r[self.child] = r[par] * w
        return r

    # ---- exact evaluation -------------------------------------------------------------------------------------
    def edge_probs(self, probs0, probs1=None):
        """Probability of every edge: chance edges their chance probability, decision edges the acting player's
        policy (probs0 for P0, probs1 for P1; one array for both by default)."""
        probs1 = probs0 if probs1 is None else probs1
        pe = self.prob.copy()
        d = self.is_dec_edge
        pl = self.player[self.edge_parent]
        e0 = d & (pl == 0); e1 = d & (pl == 1)
        pe[e0] = probs0[self.edge_I[e0], self.edge_vocab[e0]]
        pe[e1] = probs1[self.edge_I[e1], self.edge_vocab[e1]]
        # renormalize over legal actions (policies may carry mass on illegal ones)
        tot = np.bincount(self.edge_parent[d], weights=pe[d], minlength=len(self.type))
        pe[d] = pe[d] / np.maximum(tot[self.edge_parent[d]], 1e-300)
        return pe

    def node_values(self, pe):
        """Expected payoff to P0 at every node when play follows the edge probabilities pe."""
        val = np.where(self.type == 0, self.value, 0.0).astype(np.float64)
        for k in range(self.depth - 1, -1, -1):
            e = self.edges_at[k]
            if len(e) == 0: continue
            u, inv = self.par_at[k]
            val[u] = np.bincount(inv, weights=pe[e] * val[self.child[e]], minlength=len(u))
        return val

    def reach(self, pe, exclude_player=None):
        """Probability of reaching every node under pe; with exclude_player, that player's own choices count as 1
        (counterfactual reach)."""
        w = pe
        if exclude_player is not None:
            own = self.is_dec_edge & (self.player[self.edge_parent] == exclude_player)
            w = np.where(own, 1.0, pe)
        r = np.zeros(len(self.type)); r[0] = 1.0
        for k in range(self.depth):
            e = self.edges_at[k]
            r[self.child[e]] = r[self.edge_parent[e]] * w[e]
        return r

    def infoset_values(self, pe, val=None, rch=None):
        """On-policy value of every info set to its acting player, and Q(I, vocab action) (NaN where illegal),
        weighting the info set's nodes by their reach."""
        val = self.node_values(pe) if val is None else val
        rch = self.reach(pe) if rch is None else rch
        dn = np.nonzero(self.type == 2)[0]
        sign = np.where(self.player == 0, 1.0, -1.0)
        nI = self.n_infosets
        w = np.bincount(self.infoset[dn], weights=rch[dn], minlength=nI)
        V = np.bincount(self.infoset[dn], weights=rch[dn] * sign[dn] * val[dn], minlength=nI) / np.maximum(w, 1e-300)
        d = self.is_dec_edge
        par = self.edge_parent[d]
        nv = int(self.edge_vocab.max()) + 1
        flat = self.edge_I[d] * nv + self.edge_vocab[d]
        qs = np.bincount(flat, weights=rch[par] * sign[par] * val[self.child[d]], minlength=nI * nv)
        qw = np.bincount(flat, weights=rch[par], minlength=nI * nv)
        legal = np.bincount(flat, minlength=nI * nv) > 0
        Q = np.where(legal, qs / np.maximum(qw, 1e-300), np.nan).reshape(nI, nv)
        return V, Q, w

    def best_response(self, pe, player, full=False):
        """Exact best response of `player` against the other player's edge probabilities in pe.
        Returns (br value to `player`, on-policy value to `player`, per-info-set gain array, br action per info set).
        gain[I] = sum over I's nodes of reach_pi(n) * (Q_BR(n, a*) - sum_a pi(a|I) Q_BR(n, a)), in `player`'s
        payoff: these sum to br value - on-policy value (the policy's own reach, then best-response play after I)."""
        # Info sets of one player can sit at different tree depths (chance and opponent moves vary), but by perfect
        # recall all nodes of an info set have the same number of the player's own earlier decisions. Decide the
        # info sets from the most own decisions down; each stage re-evaluates the tree with the deeper choices fixed.
        sign = 1.0 if player == 0 else -1.0
        cf = self.reach(pe, exclude_player=player)
        rch = self.reach(pe)
        nI = self.n_infosets
        nv = int(self.edge_vocab.max()) + 1
        mine_e = self.is_dec_edge & (self.player[self.edge_parent] == player)
        od = np.zeros(len(self.type), dtype=np.int64)          # own decisions before each node
        for k in range(self.depth):
            e = self.edges_at[k]
            od[self.child[e]] = od[self.edge_parent[e]] + mine_e[e]
        em_all = np.nonzero(mine_e)[0]
        lvl = od[self.edge_parent[em_all]]
        gain = np.zeros(nI); bra = np.full(nI, -1)
        pbr = pe.copy()
        for k in range(int(lvl.max()), -1, -1):
            u = sign * self.node_values(pbr)
            em = em_all[lvl == k]
            pm = self.edge_parent[em]
            I = self.edge_I[em]; v = self.edge_vocab[em]
            flat = I * nv + v
            qn = u[self.child[em]]
            q = np.bincount(flat, weights=cf[pm] * qn, minlength=nI * nv)
            legal = np.bincount(flat, minlength=nI * nv) > 0
            q = np.where(legal, q, -np.inf).reshape(nI, nv)
            Is = np.unique(I)
            bra[Is] = np.argmax(q[Is], 1)
            take = (v == bra[I]).astype(np.float64)
            s_br = np.bincount(pm, weights=take * qn, minlength=len(u))
            s_pi = np.bincount(pm, weights=pe[em] * qn, minlength=len(u))
            nodes = np.unique(pm)
            gain += np.bincount(self.infoset[nodes], weights=rch[nodes] * (s_br[nodes] - s_pi[nodes]), minlength=nI)
            pbr[em] = take
        ub = sign * self.node_values(pbr)
        v_pi = sign * self.node_values(pe)[0]
        if full:   # also every node's best-response value (player's payoff), e.g. per matchup in a combined game
            return ub[0], v_pi, gain, bra, ub
        return ub[0], v_pi, gain, bra

    def exploitability_parts(self, pe, roots):
        """(exploitability, per-root exploitability) for a combined game whose root deals subgames at `roots`."""
        _, _, _, _, u0 = self.best_response(pe, 0, full=True)
        _, _, _, _, u1 = self.best_response(pe, 1, full=True)
        r = np.asarray(roots)
        parts = (u0[r] + u1[r]) / 2
        return float((u0[0] + u1[0]) / 2), parts

    def exploitability(self, pe):
        """NashConv / 2 of the profile pe (both players' policies), as Yomi.Mini eval reports it."""
        b0, _, _, _ = self.best_response(pe, 0)
        b1, _, _, _ = self.best_response(pe, 1)
        return (b0 + b1) / 2


def read_policy(path, keys, M, actions):
    """probs[info set, vocab action] from a policy file (key, actions, probabilities); info sets the file leaves
    out are uniform over legal actions."""
    idx = {k: i for i, k in enumerate(keys)}
    col = {a: j for j, a in enumerate(actions)}
    P = (M / M.sum(1, keepdims=True)).astype(np.float64)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"): continue
            k, acts, pr = line.rstrip("\n").split("\t")
            i = idx.get(k)
            if i is None: continue
            P[i] = 0
            for a_, p_ in zip(acts.split(","), pr.split(",")):
                P[i, col[a_]] = float(p_)
    return P


def load_tree(data):
    """(Tree with vocab, features, mask, keys, meta, actmap, player-of-infoset) of an exported dataset."""
    import json
    keys = open(os.path.join(data, "keys.txt"), encoding="utf-8").read().splitlines()
    meta = json.load(open(os.path.join(data, "meta.json"), encoding="utf-8"))
    M = np.load(os.path.join(data, "mask.npy"))
    actmap = np.load(os.path.join(data, "actmap.npy")).astype(np.int64)
    t = Tree(data); t.set_vocab(actmap, len(M))
    return t, M, keys, meta, actmap, np.load(os.path.join(data, "player.npy"))
