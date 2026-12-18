"""In-context opponent exploitation on the mini-game (docs/future-tests/in-context-opponent.md).

A causal transformer plays a set of N games against one fixed, flawed opponent (python/mini_opponents.py) that it is not told
about. Every earlier decision of the set, across games and in order, is context for the next action: tokens are
  state   the info set the learner decided at (its feature vector: only what the player sees),
  action  the action it took,
  end     after each game: the opponent's actions in that game (what the table showed) and the learner's payoff.
The opponent's hidden hand never enters the context. Trained with PPO on the payoff summed over the set (gamma 1), with a small
KL magnet to the equilibrium policy so the first game plays sensibly; the net starts from a supervised copy of the equilibrium.
  --memory set    the whole set is context (the test)       --memory game   only the current game (the no-memory control)

Scored per game index against each opponent's exact floor (equilibrium play) and ceiling (best response), from
data/mini/opponents-v1.json: captured share = sum(payoff - floor) / sum(ceiling - floor) over the opponents.

  python python/mini_incontext.py --out data/mini/incontext/set-s1 --memory set --seed 1
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_opponents import Game, family, br_policy
from progress import Progress

MAXOPP = 6          # most decisions one player takes in a game
TOK_PER_GAME = 2 * MAXOPP + 1


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class SetNet(nn.Module):
    def __init__(self, nfeat, nact, d=128, heads=4, layers=3, memory=True, games=12):
        super().__init__()
        self.nact, self.memory = nact, memory
        self.state = nn.Linear(nfeat, d)
        self.act = nn.Embedding(nact, d)
        self.end = nn.Linear(MAXOPP * nact + 1, d)
        self.typ = nn.Embedding(4, d)
        self.pos = nn.Embedding(TOK_PER_GAME + 1, d)
        self.game = nn.Embedding(games, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.pi = nn.Linear(d, nact)
        self.v = nn.Linear(d, 1)
        self.tend = nn.Linear(d, nact)   # auxiliary: the opponent's action tendency (usage distribution) as seen so far

    def forward(self, feats, typ, idx, tokO, tokR, gid, wpos):
        """Tensors [B, T] (tokO [B, T, MAXOPP]); returns policy logits and values at every token."""
        B, T = typ.shape
        x = self.typ(typ) + self.pos(wpos)
        if self.memory:
            x = x + self.game(gid.clamp(min=0))
        s = typ == 1
        if s.any():
            x[s] = x[s] + self.state(feats[idx[s]])
        a = typ == 2
        if a.any():
            x[a] = x[a] + self.act(idx[a])
        e = typ == 3
        if e.any():
            oh = F.one_hot(tokO[e] + 1, self.nact + 1)[..., 1:].reshape(-1, MAXOPP * self.nact).float()
            x[e] = x[e] + self.end(torch.cat([oh, tokR[e][:, None]], 1))
        ok = torch.ones(T, T, dtype=torch.bool, device=typ.device).tril()
        mask = ok[None, None]
        if not self.memory:
            mask = mask & (gid[:, :, None] == gid[:, None, :])[:, None]
        for b in self.blocks:
            x = b(x, mask)
        x = self.ln(x)
        self.hid = x
        return self.pi(x), self.v(x).squeeze(-1)


class Env:
    """The solved game, its opponents, and batched set sampling."""

    def __init__(self, data, opp_json, dev, held_only=False):
        self.dev = dev
        self.G = G = Game(data)
        self.t = G.t
        fam = family(G)
        info = {r["name"]: r for r in json.load(open(opp_json))["rows"]}
        self.names = [f[0] for f in fam]
        self.held = np.array([f[4] for f in fam])
        self.floor = np.array([info[n]["floor"] for n in self.names])
        self.ceil = np.array([info[n]["ceiling"] for n in self.names])
        self.prior_br = np.array([info[n]["prior_br"] for n in self.names])
        self.OPP = torch.tensor(np.stack([f[3] for f in fam]), dtype=torch.float32, device=dev)
        self.feats = torch.from_numpy(np.load(os.path.join(data, "features.npy"))).float().to(dev)
        self.mask = torch.from_numpy(G.M > 0).to(dev)
        self.eq = torch.tensor(G.eq, dtype=torch.float32, device=dev)
        self.actmap = G.actmap
        self.nv = G.M.shape[1]
        self.fam_pols = [f[3] for f in fam]
        self.br_cache = os.path.join(os.path.dirname(os.path.abspath(opp_json)), "br-" + os.path.basename(opp_json).replace(".json", ".npz"))
        self.teacher = None; self.map_floor = 1.0; self.base_games = 0; self.decay = 1.0
        self.n0 = len(self.names); self.n_random = 0

    def add_random(self, R, seed=777, sigma=1.0):
        """R extra training opponents: the equilibrium with a random log-weight per vocab action (each action's weight is zero with
        probability 1/2, else N(0, sigma^2)), the family's flaws in unseen combinations. No exact floor or ceiling is computed (they are
        never scored); the teacher's best responses are cached in their own file. Indices n0 .. n0+R-1."""
        if R <= 0:
            return
        r = np.random.default_rng(seed); G = self.G; pols = []
        for _ in range(R):
            w = np.where(r.random(len(G.actions)) < 0.5, 0.0, r.normal(0, sigma, len(G.actions)))
            P = G.eq.copy() * np.exp(w)[None, :]
            pols.append(G.norm(P))
        self.fam_pols = self.fam_pols + pols; self.n_random = R
        self.OPP = torch.cat([self.OPP, torch.tensor(np.stack(pols), dtype=torch.float32, device=self.dev)])
        self.br_cache = self.br_cache.replace(".npz", f"-rand{R}-s{seed}.npz")

    def train_ids(self):
        return np.concatenate([np.nonzero(~self.held)[0], np.arange(self.n0, self.n0 + self.n_random)])

    def build_teacher(self):
        """The privileged teacher: for each opponent the exact best-response action at every info set the opponent's play
        reaches (cached; about 4 s per opponent). teacher[k] is a [info sets, actions] one-hot where reached, else the equilibrium."""
        if os.path.exists(self.br_cache):
            z = np.load(self.br_cache); idx, reached = z["idx"], z["reached"]
        else:
            idx = np.zeros((len(self.fam_pols), self.G.nI), np.int8); reached = np.zeros((len(self.fam_pols), self.G.nI), bool)
            for k, pol in enumerate(self.fam_pols):
                P = br_policy(self.G, pol)
                reached[k] = P.max(1) > 0.999999
                idx[k] = P.argmax(1)
            np.savez(self.br_cache, idx=idx, reached=reached)
        self.br_idx = torch.from_numpy(idx.astype(np.int64)).to(self.dev); self.br_reached = torch.from_numpy(reached).to(self.dev)

    def build_usage(self):
        """u[k, a]: how often opponent k takes vocab action a at its decisions, reach-weighted, over both seats (the learner
        plays the equilibrium). The summary statistic a no-transformer learner can use to tell the opponents apart."""
        t = self.t; u = np.zeros((len(self.fam_pols), self.nv))
        d = t.is_dec_edge
        for k, pol in enumerate(self.fam_pols):
            for seat in (0, 1):   # the learner is `seat`, the opponent the other
                pe = t.edge_probs(self.G.eq, pol) if seat == 0 else t.edge_probs(pol, self.G.eq)
                rch = t.reach(pe)
                mine = d & (t.player[t.edge_parent] != seat)
                u[k] += np.bincount(t.edge_vocab[mine], weights=(rch[t.edge_parent[mine]] * pe[mine]), minlength=self.nv)
            u[k] /= u[k].sum()
        self.usage_logp = torch.tensor(np.log(np.maximum(u, 1e-6)), dtype=torch.float32, device=self.dev)

    def label(self, k, I, beta):
        """Soft training target at info sets I for opponents k: (1 - beta) * equilibrium + beta * best response."""
        eq = self.eq[I]
        onehot = F.one_hot(self.br_idx[k, I], self.nv).float()
        br = torch.where(self.br_reached[k, I][:, None], onehot, eq)
        return (1 - beta) * eq + beta * br

    def sample(self, net, opp_ids, N, mode="net", rng=None, opp2=None, sw=None):
        """Play one set of N games for each entry of opp_ids (an opponent index per set). Returns the token arrays, the learner
        decisions (set, token position, action, old log prob, value, reward) and the payoff of every game (sets x N).
        opp2 / sw: sets that switch opponent (opp2 >= 0 is the opponent played after the switch; sw[b] = (game, opponent decision
        index within that game) where it takes over, so the switch can fall in the middle of a game)."""
        t, dev, rng = self.t, self.dev, rng or np.random.default_rng()
        B = len(opp_ids); Tc = TOK_PER_GAME * N
        typ = np.zeros((B, Tc), np.int64); idx = np.zeros((B, Tc), np.int64); gid = np.full((B, Tc), -1, np.int64)
        wpos = np.zeros((B, Tc), np.int64); tokO = np.full((B, Tc, MAXOPP), -1, np.int64); tokR = np.zeros((B, Tc), np.float32)
        lens = np.zeros(B, np.int64)
        opp_t = torch.as_tensor(opp_ids, device=dev)
        if opp2 is not None:
            opp2 = np.asarray(opp2); opp2_t = torch.as_tensor(opp2, device=dev); swg = np.asarray(sw)[:, 0]; swj = np.asarray(sw)[:, 1]
            late = lambda ix, g, cnt: (g > swg[ix]) | ((g == swg[ix]) & (cnt >= swj[ix]))   # the new opponent is playing
        rk = []
        if mode == "map":   # posterior over the family from the opponent's action counts so far (naive Bayes on usage)
            logpost = torch.zeros(B, len(self.names), device=dev); kmap = torch.zeros(B, dtype=torch.long, device=dev)
        seat0 = rng.integers(0, 2, B)
        rb, rp, ra, rl, rv, rg = [], [], [], [], [], []
        rew = []   # reward per record, grown as records are appended
        last_rec = np.full(B, -1)
        pay = np.zeros((B, N)); rew_arr = None
        nrec = 0
        for g in range(N):
            seat = (seat0 + g) % 2
            node = np.zeros(B, np.int64)
            oppseq = np.full((B, MAXOPP), -1, np.int64); oppn = np.zeros(B, np.int64)
            ended = np.zeros(B, bool); gstart = lens.copy()
            while not ended.all():
                ty = t.type[node]
                term = np.nonzero((ty == 0) & ~ended)[0]
                if len(term):
                    p = t.value[node[term]] * np.where(seat[term] == 0, 1.0, -1.0)
                    q = lens[term]
                    typ[term, q] = 3; tokO[term, q] = oppseq[term]; tokR[term, q] = p; gid[term, q] = g; wpos[term, q] = q - gstart[term]
                    lens[term] += 1; ended[term] = True; pay[term, g] = p
                    if mode == "map":
                        if self.decay < 1.0:
                            logpost[torch.from_numpy(term).to(dev)] *= self.decay
                        for j in range(MAXOPP):
                            aj = oppseq[term, j]; ok = aj >= 0
                            if ok.any():
                                tr = torch.from_numpy(term[ok]).to(dev)
                                logpost[tr] += self.usage_logp[:, torch.from_numpy(aj[ok]).to(dev)].T
                        kmap = logpost.argmax(1)
                    lr = last_rec[term]
                    for lri, pi_ in zip(lr, p):
                        if lri >= 0:
                            rew[lri] += pi_
                ch = np.nonzero(ty == 1)[0]
                if len(ch):
                    n = node[ch]; u = rng.random(len(ch))
                    j = np.minimum(np.searchsorted(t.gkey, u + 2.0 * t.block_rank[n], side="left") - t.es[n], t.ec[n] - 1)
                    node[ch] = t.child[t.es[n] + j]
                dc = np.nonzero(ty == 2)[0]
                if len(dc):
                    n = node[dc]; I = t.infoset[n]; mine = t.player[n] == seat[dc]
                    a = np.empty(len(dc), np.int64)
                    om = ~mine
                    if om.any():
                        sets = dc[om]
                        ksel = opp_t[sets]
                        if opp2 is not None:
                            use2 = late(sets, g, oppn[sets]) & (opp2[sets] >= 0)
                            ksel = torch.where(torch.from_numpy(use2).to(dev), opp2_t[sets], ksel)
                        pr = self.OPP[ksel, torch.from_numpy(I[om]).to(dev)]
                        ao = torch.multinomial(pr, 1).squeeze(1).cpu().numpy()
                        a[om] = ao
                        oppseq[sets, oppn[sets]] = ao; oppn[sets] += 1
                    if mine.any():
                        sel = dc[mine]; Im = I[mine]; p = lens[sel].copy()
                        typ[sel, p] = 1; idx[sel, p] = Im; gid[sel, p] = g; wpos[sel, p] = p - gstart[sel]
                        lens[sel] += 1
                        Im_t = torch.from_numpy(Im).to(dev); mk = self.mask[Im_t]
                        if mode == "map":
                            ks = kmap[torch.from_numpy(sel).to(dev)]
                            pm = torch.softmax(logpost, 1).max(1).values[torch.from_numpy(sel).to(dev)]
                            beta = torch.zeros_like(pm) if g == 0 else ((pm - self.map_floor) / (1 - self.map_floor)).clamp(0, 1) if self.map_floor < 1 else torch.ones_like(pm)
                            eqp_, brp_ = self.eq[Im_t], self.label(ks, Im_t, 1.0)
                            pr = (1 - beta[:, None]) * eqp_ + beta[:, None] * brp_
                            am = torch.multinomial(pr, 1).squeeze(1)
                            lp = torch.zeros(len(sel), device=dev); v = torch.zeros(len(sel), device=dev)
                        elif mode == "eq" or g < self.base_games:   # a frozen base policy plays the first games (context only)
                            am = torch.multinomial(self.eq[Im_t], 1).squeeze(1)
                            lp = torch.zeros(len(sel), device=dev); v = torch.zeros(len(sel), device=dev)
                        else:
                            L = int(lens[sel].max())
                            with torch.no_grad():
                                lg, val = net(self.feats, *[torch.from_numpy(x[sel, :L]).to(dev) for x in (typ, idx, tokO, tokR, gid, wpos)])
                                r = torch.arange(len(sel), device=dev); pp = torch.from_numpy(p).to(dev)
                                lg = lg[r, pp].masked_fill(~mk, -1e9); v = val[r, pp]
                                lsm = F.log_softmax(lg, -1)
                                am = torch.multinomial(lsm.exp(), 1).squeeze(1)
                                lp = lsm.gather(1, am[:, None]).squeeze(1)
                        amn = am.cpu().numpy()
                        q = lens[sel]
                        typ[sel, q] = 2; idx[sel, q] = amn; gid[sel, q] = g; wpos[sel, q] = q - gstart[sel]
                        lens[sel] += 1
                        a[mine] = amn
                        k = len(sel)
                        kk = np.asarray(opp_ids)[sel]
                        if opp2 is not None:
                            kk = np.where(late(sel, g, oppn[sel]) & (opp2[sel] >= 0), opp2[sel], kk)
                        rk.append(kk)
                        rb.append(sel); rp.append(p); ra.append(amn); rl.append(lp.cpu().numpy()); rv.append(v.float().cpu().numpy()); rg.append(np.full(k, g))
                        rew.extend([0.0] * k); last_rec[sel] = np.arange(nrec, nrec + k); nrec += k
                    pos = self.actmap[I, a]
                    node[dc] = t.child[t.es[n] + pos]
        cat = np.concatenate
        recs = dict(b=cat(rb), pos=cat(rp), a=cat(ra), lp=cat(rl), v=cat(rv), g=cat(rg), rew=np.array(rew, np.float32))
        recs["k"] = cat(rk)
        if self.base_games and mode != "eq":   # the base policy's games are context, not training data
            keep = recs["g"] >= self.base_games
            recs = {k_: v_[keep] for k_, v_ in recs.items()}
        toks = dict(typ=typ, idx=idx, tokO=tokO, tokR=tokR, gid=gid, wpos=wpos, lens=lens)
        return toks, recs, pay


def gae(recs, B, lam=0.95):
    n = len(recs["b"]); adv = np.zeros(n, np.float32)
    nv = np.zeros(B, np.float32); na = np.zeros(B, np.float32)
    for i in range(n - 1, -1, -1):
        b = recs["b"][i]
        delta = recs["rew"][i] + nv[b] - recs["v"][i]
        na[b] = delta + lam * na[b]
        nv[b] = recs["v"][i]; adv[i] = na[b]
    return adv, adv + recs["v"]


def to_dev(toks, dev):
    return {k: torch.from_numpy(v).to(dev) for k, v in toks.items() if k != "lens"}


def forward_sets(net, env, T, rows):
    L = int(T["_len"][rows].max())
    return net(env.feats, *[T[k][rows, :L] for k in ("typ", "idx", "tokO", "tokR", "gid", "wpos")])


def train_step(net, opt, env, toks, recs, args, mode):
    """One epoch(s) of updates on a sampled batch. mode 'sup': cross-entropy to the equilibrium at every learner state;
    'ppo': clipped PPO with a value loss, entropy bonus and the KL magnet to the equilibrium."""
    dev = env.dev; B = len(toks["lens"])
    T = to_dev(toks, dev); T["_len"] = torch.from_numpy(toks["lens"]).to(dev)
    rb = torch.from_numpy(recs["b"]).to(dev); rp = torch.from_numpy(recs["pos"]).to(dev); ra = torch.from_numpy(recs["a"]).to(dev)
    I_all = T["idx"][rb, rp]
    rkall = torch.from_numpy(recs["k"]).to(dev)
    if mode == "ppo":
        adv, ret = gae(recs, B, args.lam)
        adv_t = torch.from_numpy(adv).to(dev); ret_t = torch.from_numpy(ret).to(dev)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
        lp_old = torch.from_numpy(recs["lp"]).to(dev)
    if mode == "distill":
        rk = torch.from_numpy(recs["k"]).to(dev)
        target = env.label(rk, I_all, args.beta)
        if args.g1_eq:   # game 1 carries no information about the opponent: its label is the equilibrium
            first = torch.from_numpy(recs["g"] == 0).to(dev)
            target = torch.where(first[:, None], env.eq[I_all], target)
    stats = {}
    for ep in range(args.epochs):
        perm = torch.randperm(B, device=dev)
        for s in range(0, B, args.mb):
            S = perm[s:s + args.mb]
            local = torch.full((B,), -1, dtype=torch.long, device=dev); local[S] = torch.arange(len(S), device=dev)
            m = local[rb] >= 0
            if not m.any():
                continue
            lg, val = forward_sets(net, env, T, S)
            lr_ = local[rb[m]]; pp = rp[m]
            logits = lg[lr_, pp].masked_fill(~env.mask[I_all[m]], -1e9)
            logp_all = F.log_softmax(logits, -1)
            eqp = env.eq[I_all[m]]
            if mode == "sup":
                loss = -(eqp * logp_all.clamp(min=-30)).sum(-1).mean()
            elif mode == "distill":
                loss = -(target[m] * logp_all.clamp(min=-30)).sum(-1).mean()
            else:
                logp = logp_all.gather(1, ra[m][:, None]).squeeze(1)
                ratio = torch.exp(logp - lp_old[m]); A = adv_t[m]
                pg = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                vl = 0.5 * (val[lr_, pp] - ret_t[m]).square().mean()
                pr = logp_all.exp()
                ent = -(pr * logp_all.clamp(min=-30)).sum(-1).mean()
                kl = (pr * (logp_all.clamp(min=-30) - eqp.clamp(min=1e-8).log())).sum(-1).mean()
                loss = pg + args.vf * vl - args.ent * ent + args.alpha * kl
                stats = dict(pg=pg.item(), vl=vl.item(), ent=ent.item(), kl=kl.item())
            if args.tend > 0:   # auxiliary: predict the opponent's action tendency (what it does, not who it is) from the state token
                tl = F.log_softmax(net.tend(net.hid[lr_, pp]), -1)
                tgt = env.usage_logp[rkall[m]].exp()
                tloss = -(tgt * tl).sum(-1).mean()
                loss = loss + args.tend * tloss
                stats["tend"] = tloss.item()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            stats["loss"] = loss.item()
    return stats


@torch.no_grad()
def evaluate(net, env, N, per_opp, rng):
    """Mean payoff by game index for every opponent (per_opp sets each), and the captured share of the floor-to-ceiling gap."""
    K = len(env.names); ids = np.repeat(np.arange(K), per_opp)
    pays = []
    for s in range(0, len(ids), 2048):
        _, _, pay = env.sample(net, ids[s:s + 2048], N, "net", rng)
        pays.append(pay)
    pay = np.concatenate(pays).reshape(K, per_opp, N).mean(1)         # [K, N]
    gap = env.ceil - env.floor
    out = {}
    for name, sel in (("train", ~env.held), ("held", env.held)):
        out[name] = [float((pay[sel, g] - env.floor[sel]).sum() / gap[sel].sum()) for g in range(N)]
    # the best a memoryless player can do: the best response to the prior mixture, exactly
    for name, sel in (("train", ~env.held), ("held", env.held)):
        out[name + "_prior_br"] = float((env.prior_br[sel] - env.floor[sel]).sum() / gap[sel].sum())
    out["pay"] = pay.tolist()
    return out


@torch.no_grad()
def evaluate_switch(net, env, N, pairs, per_pair, rng, gs=None, js=2, mode="net"):
    """Captured share by game for sets whose opponent changes from a to b at game gs, after js opponent decisions (so in the middle of that
    game). The reference for a game before the switch is a's floor and ceiling, after it b's, and for the game that straddles it their
    average (an approximation: exact only if the switch were at a game boundary)."""
    gs = N // 2 if gs is None else gs
    a_ = np.repeat(pairs[:, 0], per_pair); b_ = np.repeat(pairs[:, 1], per_pair)
    pays = []
    for s in range(0, len(a_), 2048):
        n = len(a_[s:s + 2048])
        _, _, pay = env.sample(net, a_[s:s + 2048], N, mode, rng, opp2=b_[s:s + 2048], sw=np.stack([np.full(n, gs), np.full(n, js)], 1))
        pays.append(pay)
    pay = np.concatenate(pays)
    fl = np.zeros_like(pay); ce = np.zeros_like(pay)
    for g in range(N):
        wa = 1.0 if g < gs else 0.0 if g > gs else 0.5
        fl[:, g] = wa * env.floor[a_] + (1 - wa) * env.floor[b_]; ce[:, g] = wa * env.ceil[a_] + (1 - wa) * env.ceil[b_]
    return [float((pay[:, g] - fl[:, g]).sum() / (ce[:, g] - fl[:, g]).sum()) for g in range(N)]


def switch_pairs(env, rng, n_train=120, n_held=60):
    """Pairs (a, b), a != b: n_train among the training opponents, n_held among the held-out ones (at least one of the two held out)."""
    tr = np.nonzero(~env.held)[0]; he = np.nonzero(env.held)[0]; allk = np.arange(env.n0)
    p_tr = np.stack([rng.choice(tr, n_train), rng.choice(tr, n_train)], 1); p_tr = p_tr[p_tr[:, 0] != p_tr[:, 1]]
    p_he = np.stack([rng.choice(allk, n_held), rng.choice(he, n_held)], 1); p_he = p_he[p_he[:, 0] != p_he[:, 1]]
    return p_tr, p_he


@torch.no_grad()
def first_game_exploitability(net, env):
    """Exact exploitability of the policy the net plays in game 1 (no context): every info set as a one-token sequence."""
    G, dev = env.G, env.dev
    nI = len(G.keys); P = np.zeros((nI, env.nv))
    for s in range(0, nI, 8192):
        I = torch.arange(s, min(nI, s + 8192), device=dev)
        n = len(I)
        z = torch.zeros(n, 1, dtype=torch.long, device=dev)
        lg, _ = net(env.feats, z + 1, I[:, None], torch.full((n, 1, MAXOPP), -1, dtype=torch.long, device=dev),
                    torch.zeros(n, 1, device=dev), z, z)
        P[s:s + n] = F.softmax(lg[:, 0].masked_fill(~env.mask[I], -1e9), -1).cpu().numpy()
    return float(G.t.exploitability(G.t.edge_probs(P)))


class Warm:
    """The one-token equilibrium loss: each info set as a one-token sequence (game 1, no history), sampled by its reach under
    the equilibrium. Used as a warm start, and mixed into the set-level supervised stage so that game 1 stays at equilibrium."""

    def __init__(self, env, batch=4096):
        G, dev = env.G, env.dev
        self.env, self.batch = env, batch
        pe = G.t.edge_probs(G.eq); rch = G.t.reach(pe)
        dn = np.nonzero(G.t.type == 2)[0]
        w = np.bincount(G.t.infoset[dn], weights=rch[dn], minlength=len(G.keys))
        self.w = torch.tensor(w / w.sum(), dtype=torch.float32, device=dev)
        self.ones = torch.ones(batch, 1, dtype=torch.long, device=dev); self.z = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.nopp = torch.full((batch, 1, MAXOPP), -1, dtype=torch.long, device=dev); self.zr = torch.zeros(batch, 1, device=dev)

    def step(self, net, opt):
        env = self.env
        I = torch.multinomial(self.w, self.batch, replacement=True)
        lg, _ = net(env.feats, self.ones, I[:, None], self.nopp, self.zr, self.z, self.z)
        logp = F.log_softmax(lg[:, 0].masked_fill(~env.mask[I], -1e9), -1)
        loss = -(env.eq[I] * logp.clamp(min=-30)).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        return loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini/v1/dataset")
    ap.add_argument("--opponents", default="data/mini/opponents-v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", choices=["set", "game"], default="set")
    ap.add_argument("--games", type=int, default=6, help="games per set")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--warm-steps", type=int, default=1500, help="steps of the one-token equilibrium warm start")
    ap.add_argument("--sup-iters", type=int, default=60)
    ap.add_argument("--mix-warm", type=int, default=8, help="one-token equilibrium steps mixed into each set-level supervised iteration")
    ap.add_argument("--ppo-warm", type=int, default=0, help="one-token equilibrium steps mixed into each PPO iteration (keeps game 1 at equilibrium)")
    ap.add_argument("--iters", type=int, default=0, help="PPO iterations (after the distillation, if any)")
    ap.add_argument("--distill-iters", type=int, default=600, help="iterations of privileged-teacher distillation (the student acts, the teacher labels)")
    ap.add_argument("--g1-eq", type=int, default=1, help="label game 1 with the equilibrium (no information yet)")
    ap.add_argument("--beta", type=float, default=1.0, help="teacher label: (1 - beta) equilibrium + beta best response to the opponent")
    ap.add_argument("--sets", type=int, default=256, help="sets per iteration")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=64, help="sets per minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--alpha", type=float, default=0.03, help="KL magnet to the equilibrium policy")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-sets", type=int, default=256, help="sets per opponent at evaluation")
    ap.add_argument("--base-games", type=int, default=0, help="the first k games of every set are played by the frozen equilibrium (context only); the net plays the rest")
    ap.add_argument("--switch", type=float, default=0.0, help="share of training sets whose opponent changes tendency at a random point (game and opponent decision) of the set")
    ap.add_argument("--random-opps", type=int, default=0, help="extra training opponents: the equilibrium with random per-action tilts (python/mini_incontext.py Env.add_random)")
    ap.add_argument("--tend", type=float, default=0.0, help="weight of the auxiliary loss: predict the active opponent's action usage from each state token")
    ap.add_argument("--eval-switch", type=int, default=0, help="also score sets with a mid-game opponent switch (pairs of training and held-out opponents); implied by --switch")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--progress", default="", help="progress file for the dashboard (python/progress.py)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    env = Env(a.data, a.opponents, dev)
    env.base_games = a.base_games
    env.add_random(a.random_opps)
    train_ids = env.train_ids()
    if a.tend > 0:
        env.build_usage()
    sw_pairs = switch_pairs(env, np.random.default_rng(99)) if (a.switch > 0 or a.eval_switch) else None

    def draw(B):
        """Opponent ids for B training sets and, when --switch, the switch plan of each set."""
        ids = rng.choice(train_ids, B)
        if a.switch <= 0:
            return ids, {}
        sw = rng.random(B) < a.switch
        o2 = np.where(sw, rng.choice(train_ids, B), -1)
        return ids, dict(opp2=o2, sw=np.stack([rng.integers(0, a.games, B), rng.integers(0, MAXOPP, B)], 1))
    print(f"{len(env.names)} opponents ({len(train_ids)} for training, {int(env.held.sum())} held out); device {dev}", flush=True)
    net = SetNet(env.feats.shape[1], env.nv, a.d, 4, a.layers, a.memory == "set").to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    log = open(os.path.join(a.out, "metrics.jsonl"), "a")
    t0 = time.time()

    def report(tag, it):
        ev = evaluate(net, env, a.games, a.eval_sets, rng)
        ex = first_game_exploitability(net, env)
        row = dict(tag=tag, it=it, first_game_expl=ex, **{k: v for k, v in ev.items() if k != "pay"})
        if sw_pairs is not None:
            row["switch_train"] = evaluate_switch(net, env, a.games, sw_pairs[0], 32, rng)
            row["switch_held"] = evaluate_switch(net, env, a.games, sw_pairs[1], 32, rng)
        log.write(json.dumps(row) + "\n"); log.flush()
        fmt = lambda xs: " ".join(f"{x:+.2f}" for x in xs)
        print(f"[{tag} {it}] captured share by game  train {fmt(ev['train'])} | held {fmt(ev['held'])} | prior-BR {ev['train_prior_br']:+.2f}/{ev['held_prior_br']:+.2f} | "
              f"first-game exploitability {ex:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        if sw_pairs is not None:
            print(f"    switch at game {a.games // 2 + 1} mid-game: train pairs {fmt(row['switch_train'])} | held pairs {fmt(row['switch_held'])}", flush=True)

    prog = Progress(a.progress, a.warm_steps + a.sup_iters + a.distill_iters + a.iters, "steps")
    warm = Warm(env)
    wopt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for s_ in range(1, a.warm_steps + 1):
        wl = warm.step(net, wopt); prog.update(s_)
        if s_ % 300 == 0:
            print(f"warm start {s_}: loss {wl:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    print(f"after the warm start: first-game exploitability {first_game_exploitability(net, env):.4f}", flush=True)
    for it in range(1, a.sup_iters + 1):
        ids, kw = draw(a.sets); toks, recs, _ = env.sample(net, ids, a.games, "eq", rng, **kw)
        st = train_step(net, opt, env, toks, recs, a, "sup"); prog.update(a.warm_steps + it)
        for _ in range(a.mix_warm):
            warm.step(net, opt)
        if it % 20 == 0:
            print(f"sup {it}: loss {st['loss']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    report("sup", a.sup_iters)
    if a.distill_iters:
        env.build_teacher()
    for it in range(1, a.distill_iters + 1):
        ids, kw = draw(a.sets); toks, recs, pay = env.sample(net, ids, a.games, "net", rng, **kw)
        st = train_step(net, opt, env, toks, recs, a, "distill"); prog.update(a.warm_steps + a.sup_iters + it)
        for _ in range(a.ppo_warm):
            warm.step(net, opt)
        if it % 10 == 0:
            print(f"distill {it}: payoff {pay.mean():+.3f} (game 1 {pay[:, 0].mean():+.3f}, last {pay[:, -1].mean():+.3f}) loss {st['loss']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        if it % a.eval_every == 0 or it == a.distill_iters:
            report("distill", it)
    for it in range(1, a.iters + 1):
        ids, kw = draw(a.sets); toks, recs, pay = env.sample(net, ids, a.games, "net", rng, **kw)
        st = train_step(net, opt, env, toks, recs, a, "ppo")
        for _ in range(a.ppo_warm):
            warm.step(net, opt)
        if it % 5 == 0:
            print(f"ppo {it}: payoff {pay.mean():+.3f} (game 1 {pay[:, 0].mean():+.3f}, last {pay[:, -1].mean():+.3f})  " + " ".join(f"{k} {v:.3f}" for k, v in st.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            report("ppo", it)
    torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
    prog.update(prog.total, finished=True)


if __name__ == "__main__":
    main()
