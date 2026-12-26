"""Stage 4b: regularized self-play on the mini-game, graded by exact exploitability.

Games are sampled by walking the mini-game's explicit tree (exported by `Yomi.Mini export`), so the
simulator is exactly the C# game. One network plays both seats (the features say which seat it is).

The update is python/ppo_update.py, the same code the full-game trainer (full_stream.py) runs:
  - PPO-style clipped policy gradient on sampled games (the clip is the pull toward the previous policy),
  - plus alpha * KL(pi || magnet) at the visited info sets, where the magnet is a frozen copy of the
    network that is reset to the current network every --magnet-every iterations (or fixed: --magnet,
    or the best checkpoint so far: --magnet-best),
  - plus a value head trained on the game result (or GAE targets, --gae-lambda), used as the baseline.
Every --eval-every iterations the network's policy over every info set is written and scored with
`Yomi.Mini eval` (exact best response): the last iterate, the sequence-form average and the EMA of the weights
(--ema, as full_stream's ema.pt).
Not shared with the full game (no counterpart here): the oracle critic (the mini features have no hidden part to
add), the hand-guesser aux loss, adapters, leagues and opponent pools.

usage:
  python python/mini_selfplay.py --data data/mini/v0/dataset --game "--deck0 A,C,E,T,L,H,G --hand 3" \
      [--init data/mini/v0/net/net.pt] [--iters 300] [--games 4096] [--alpha 0.05]
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_supervised import Net, SepNet, load, write_policy, grade  # noqa: E402
from mini_exact import Tree  # noqa: E402
from game_pause import wait_while_gaming  # noqa: E402
from plasticity import Dormancy  # noqa: E402
from ppo_update import gae, ppo_update, set_precision, autocast, Ema, refresh_magnet, PRECISIONS, GradNoise  # noqa: E402  (shared with full_stream.py)


def sample_games(tree, net, feats, masks, actmap, n_games, walkers, dev, rng, opp=None, values=None, probs=None):
    """Play n_games of self-play. Returns per-decision arrays (infoset, vocab action, old logp, player, game)
    and the payoff to P0 of each game. With opp (a [info sets, actions] probability tensor on dev), the net plays
    only seat game_id % 2 and opp the other; only the net's decisions are returned. With values (a list), the
    value head's output at each returned decision is appended to it (for GAE)."""
    node = np.zeros(walkers, dtype=np.int64)
    gid = np.arange(walkers)
    next_gid = walkers
    outcome = np.full(n_games, np.nan)   # games numbered n_games and up are only played to keep the walkers busy
    rec_I, rec_a, rec_lp, rec_p, rec_g = [], [], [], [], []
    done = 0
    while done < n_games:
        t = tree.type[node]
        term = np.nonzero(t == 0)[0]
        if len(term):
            fin = gid[term] < n_games
            outcome[gid[term][fin]] = tree.value[node[term][fin]]
            done += int((gid[term] < n_games).sum())
            node[term] = 0
            gid[term] = np.arange(next_gid, next_gid + len(term))
            next_gid += len(term)
            t = tree.type[node]
        ch = np.nonzero(t == 1)[0]
        if len(ch):
            n = node[ch]
            u = rng.random(len(ch))
            # first edge of the node's block with cumulative probability >= u (the old per-position loop, vectorized)
            j = np.minimum(np.searchsorted(tree.gkey, u + 2.0 * tree.block_rank[n], side="left") - tree.es[n], tree.ec[n] - 1)
            node[ch] = tree.child[tree.es[n] + j]
        dc = np.nonzero(t == 2)[0]
        if len(dc):
            n = node[dc]
            I = tree.infoset[n]
            mine = np.ones(len(dc), bool) if opp is None else tree.player[n] == gid[dc] % 2
            a = np.empty(len(dc), dtype=np.int64)
            if (~mine).any():
                Io = torch.from_numpy(I[~mine]).to(dev)
                a[~mine] = torch.multinomial(opp[Io], 1).squeeze(1).cpu().numpy()
            if mine.any():
                It = torch.from_numpy(I[mine]).to(dev)
                with torch.no_grad():
                    logits, v = net(feats[It], masks[It])
                    logp = F.log_softmax(logits, -1)
                    am = torch.multinomial(logp.exp(), 1).squeeze(1)
                    lp = logp.gather(1, am[:, None]).squeeze(1)
                a[mine] = am.cpu().numpy()
            pos = actmap[I, a]
            assert (pos >= 0).all()
            node[dc] = tree.child[tree.es[n] + pos]
            keep = (gid[dc] < n_games)[mine]
            sel = np.nonzero(mine)[0][keep]
            rec_I.append(I[sel]); rec_a.append(a[sel]); rec_lp.append(lp.cpu().numpy()[keep] if mine.any() else np.zeros(0, np.float32))
            rec_p.append(tree.player[n][sel]); rec_g.append(gid[dc][sel])
            if values is not None:
                values.append(v.float().cpu().numpy()[keep] if mine.any() else np.zeros(0, np.float32))
            if probs is not None:   # the playing policy over all actions (for all-actions updates)
                probs.append(logp.exp().float()[torch.from_numpy(np.nonzero(keep)[0]).to(dev)] if mine.any()
                             else torch.zeros(0, masks.shape[1], device=dev))
    cat = np.concatenate
    return cat(rec_I), cat(rec_a), cat(rec_lp), cat(rec_p), cat(rec_g), outcome[:n_games]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--game", default="", help="Yomi.Mini game options (not needed for a combined game, graded in Python)")
    ap.add_argument("--adapters", action="store_true", help="combined game: character adapters (python/char_adapter.py) on the shared net")
    ap.add_argument("--separate", action="store_true", help="combined game: a separate net per (my, opponent) character pair (no sharing)")
    ap.add_argument("--init", default=None, help="warm-start weights (net.pt from mini_supervised.py)")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--games", type=int, default=4096, help="games per iteration")
    ap.add_argument("--walkers", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--layernorm", action="store_true", help="LayerNorm before each hidden ReLU (cold start only)")
    ap.add_argument("--dormant-every", type=int, default=0, help="dormant/dead hidden units every N iterations (plasticity.Dormancy) -> dormancy.jsonl under --out")
    ap.add_argument("--gns", action="store_true", help="measure the gradient noise scale each update (ppo_update.GradNoise); per-iteration rows in gns.jsonl under --out")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.05, help="weight of KL(pi || magnet)")
    ap.add_argument("--magnet-every", type=int, default=20, help="refresh the magnet to the current net (0 = never)")
    ap.add_argument("--magnet", default=None, help="fixed magnet weights (net.pt; implies --magnet-every 0)")
    ap.add_argument("--magnet-best", action="store_true",
                    help="magnet = best checkpoint so far by last-iterate exploitability (starts as --init; implies --magnet-every 0)")
    ap.add_argument("--adv", choices=["sampled", "exact-v", "exact-q"], default="sampled",
                    help="ceilings from the exact tree (computed every iteration for the current policy): exact-v = the "
                         "value baseline (GAE bootstrap) is the true on-policy V (a perfect critic); exact-q = all-actions "
                         "update with the true advantages Q(I,a) - V(I) (a perfect Q, the limit of Q-boosting)")
    ap.add_argument("--gae-lambda", type=float, default=1.0,
                    help="below 1: per-move credit by GAE over each player's decisions in a game, bootstrapped from the "
                         "value head at play time (1 = final result minus value, the original update)")
    ap.add_argument("--ema", default="0.99",
                    help="decay of an EMA of the weights (updated once per iteration), graded exactly at every eval as "
                         "ema_exploitability; 0 = off. Never played. A comma list (0.99,0.995,0.999) keeps one EMA per "
                         "decay: the first is ema_exploitability / ema.pt, every one is also in the row's 'emas' "
                         "({decay: exploitability}) and saved as ema-<decay>.pt")
    ap.add_argument("--grade", choices=["auto", "mini", "py"], default="auto",
                    help="exact grading by Yomi.Mini eval (rebuilds the tree each time) or in Python on the loaded tree "
                         "(mini_exact; same numbers); auto = Python above 5M nodes (hand-5 variants)")
    ap.add_argument("--precision", choices=PRECISIONS, default="fp32")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--avg-from", type=int, default=0, help="first iteration included in the average policy")
    ap.add_argument("--avg-linear", action="store_true", help="weight snapshot t by t in the average (like CFR+)")
    ap.add_argument("--alpha-final", type=float, default=None, help="anneal alpha linearly to this value")
    ap.add_argument("--lr-final", type=float, default=None, help="anneal the learning rate linearly to this value")
    ap.add_argument("--no-pause", action="store_true", help="keep running while a game is played on this PC (default: wait, as full_stream)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-evals", action="store_true", help="keep net-<it>.pt and policy_avg-<it>.tsv at every eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    set_precision(a.precision); ac = autocast(dev, a.precision)

    X, M, P, V, R, keys, meta = load(a.data)
    actmap = np.load(os.path.join(a.data, "actmap.npy")).astype(np.int64)
    tree = Tree(a.data)
    comb = meta.get("combined")   # a combined multi-matchup game (python/mini_combine.py): graded exactly in Python, per matchup
    grade_py = a.grade == "py" or (a.grade == "auto" and len(tree.type) > 5_000_000)
    if a.adv != "sampled" or comb or grade_py:
        tree.set_vocab(actmap, len(X))
    feats, masks = torch.tensor(X, device=dev), torch.tensor(M, device=dev)
    nc = len(comb["chars"]) if comb else 0
    if (a.adapters or a.separate) and not comb:
        sys.exit("--adapters/--separate need a combined game (python/mini_combine.py)")
    net = (SepNet(X.shape[1], M.shape[1], a.hidden, nc) if a.separate else
           Net(X.shape[1], M.shape[1], a.hidden, adapters=nc if a.adapters else 0, ln=a.layernorm)).to(dev)
    if a.init and a.layernorm:
        sys.exit("--layernorm nets start cold (no --init)")
    if a.init:
        r_ = net.load_state_dict(torch.load(a.init, map_location=dev), strict=not a.adapters)
        if a.adapters and (r_.unexpected_keys or any(not k.startswith("ad.") for k in r_.missing_keys)):
            sys.exit(f"--init does not fit: {r_}")
    magnet = copy.deepcopy(net).eval()
    if a.magnet:
        magnet.load_state_dict(torch.load(a.magnet, map_location=dev)); a.magnet_every = 0
    if a.magnet_best:
        a.magnet_every = 0
    decays = [float(x) for x in str(a.ema).split(",") if float(x) > 0]
    emas = [(d_, Ema(net, d_)) for d_ in decays]
    ema = emas[0][1] if emas else None
    ema_net = copy.deepcopy(net).eval() if ema else None
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.data)), f"selfplay-{'warm' if a.init else 'cold'}-s{a.seed}")
    os.makedirs(out, exist_ok=True)
    ref = os.path.join(os.path.dirname(os.path.abspath(a.data)), "policy.tsv")
    print(f"{meta['game']}\n{len(X):,} info sets, tree {len(tree.type):,} nodes, init {a.init or 'random'}, device {dev}, out {out}")

    curve = []
    # Sequence-form average of the evaluated snapshots (the self-play analogue of CFR's average strategy):
    # sum over snapshots of own-reach(I) * pi(.|I), normalised per info set.
    avg_sum = np.zeros_like(M, dtype=np.float64)
    node_I = tree.infoset
    edge_I = node_I[tree.edge_parent]
    is_dec_edge = tree.type[tree.edge_parent] == 2
    edge_vocab = np.full(len(tree.child), -1)
    # vocab index of each decision edge's action: invert actmap
    inv = np.full((len(X), actmap.shape[1]), -1)
    for v in range(actmap.shape[1]):
        ok = actmap[:, v] >= 0
        inv[np.nonzero(ok)[0], actmap[ok, v]] = v
    edge_vocab[is_dec_edge] = inv[edge_I[is_dec_edge], tree.edge_pos[is_dec_edge]]
    is_player = np.load(os.path.join(a.data, "player.npy"))
    first_node = np.full(len(X), -1)
    dn = np.nonzero(tree.type == 2)[0]
    first_node[node_I[dn[::-1]]] = dn[::-1]

    def policy_of(m_):
        m_.eval()
        with torch.no_grad():
            pr = torch.cat([F.softmax(m_(feats[b:b + 65536], masks[b:b + 65536])[0], -1)
                            for b in range(0, len(X), 65536)]).cpu().numpy().astype(np.float64)
        return pr

    roots = [v_["node"] for v_ in comb["variants"]] if comb else None

    def score(probs, path, use_ref=False):
        """Exact exploitability of a policy: Yomi.Mini eval on a policy file, or (combined game) mini_exact in Python,
        with the per-matchup values."""
        if comb:
            e, parts = tree.exploitability_parts(tree.edge_probs(probs), roots)
            return e, {v_["name"]: round(float(x), 5) for v_, x in zip(comb["variants"], parts)}
        write_policy(path, keys, M, probs, meta["actions"])
        if grade_py:
            return round(float(tree.exploitability(tree.edge_probs(probs))), 6), None
        return grade(path, a.game, ref if use_ref and os.path.exists(ref) else None)[0], None

    def evaluate(it):
        probs = policy_of(net)
        net.train()
        pol = os.path.join(out, "policy.tsv")
        if a.save_evals:
            torch.save(net.state_dict(), os.path.join(out, f"net-{it:05d}.pt"))
        expl, parts = score(probs, pol, True)
        row = {"iter": it, "exploitability": expl, "seconds": time.time() - t0}
        if parts: row["matchups"] = parts
        msg = f"iter {it:4d} {time.time() - t0:7.1f}s  exploitability last {expl:.4f}"
        if it >= a.avg_from:
            pe = np.ones(len(tree.child))
            pe[is_dec_edge] = probs[edge_I[is_dec_edge], edge_vocab[is_dec_edge]]
            for pl in (0, 1):
                r = tree.own_reach(pe, pl)
                rows = np.nonzero(is_player == pl)[0]
                avg_sum[rows] += (max(it, 1) if a.avg_linear else 1.0) * r[first_node[rows]][:, None] * probs[rows]
            tot = avg_sum.sum(1, keepdims=True)
            avg = np.where(tot > 0, avg_sum / np.maximum(tot, 1e-300), M / M.sum(1, keepdims=True))
            apol = os.path.join(out, "policy_avg.tsv")
            aexpl, parts = score(avg, apol)
            if parts: row["avg_matchups"] = parts
            if a.save_evals and not comb:
                import shutil; shutil.copyfile(apol, os.path.join(out, f"policy_avg-{it:05d}.tsv"))
            row["avg_exploitability"] = aexpl
            msg += f", average {aexpl:.4f}"
        for j_, (d_, em_) in enumerate(emas):
            ema_net.load_state_dict(em_.state_dict())
            epol = os.path.join(out, "policy_ema.tsv" if j_ == 0 else f"policy_ema-{d_:g}.tsv")
            ex_, parts = score(policy_of(ema_net), epol)
            if j_ == 0:
                row["ema_exploitability"] = ex_
                if parts: row["ema_matchups"] = parts
            if len(emas) > 1:
                row.setdefault("emas", {})[f"{d_:g}"] = ex_
                if parts: row.setdefault("emas_matchups", {})[f"{d_:g}"] = parts
            msg += f", EMA{'' if len(emas) == 1 else f' {d_:g}'} {ex_:.4f}"
        curve.append(row)
        print(msg + f"  ({100 * expl / 2:.2f}% of range)", flush=True)
        return expl

    t0 = time.time()
    best = evaluate(0)
    torch.save(net.state_dict(), os.path.join(out, "best.pt"))
    for it in range(1, a.iters + 1):
        if not a.no_pause:
            wait_while_gaming()   # Cale's games come first (Steam app, data/full/PAUSE)
        frac = (it - 1) / max(1, a.iters - 1)
        alpha = a.alpha if a.alpha_final is None else a.alpha + frac * (a.alpha_final - a.alpha)
        if a.lr_final is not None:
            for gr in opt.param_groups: gr["lr"] = a.lr + frac * (a.lr_final - a.lr)
        net.eval()
        vals = [] if a.gae_lambda < 1 or a.adv == "exact-v" else None
        pos_ = [] if a.adv == "exact-q" else None
        I, act, lp_old, pl, g, outc = sample_games(tree, net, feats, masks, actmap, a.games, a.walkers, dev, rng,
                                                   values=vals, probs=pos_)
        QA = PO = None
        if a.adv != "sampled":   # exact on-policy values of the policy that played these games
            pe_ = tree.edge_probs(policy_of(net))
            Vx, Qx, _ = tree.infoset_values(pe_)
            if a.adv == "exact-v":
                vals = [Vx[I].astype(np.float32)]
            else:
                QA = torch.tensor(np.nan_to_num(Qx[I] - Vx[I][:, None]), dtype=torch.float32, device=dev)
                PO = torch.cat(pos_)
            net.train()
        net.train()
        ret = (outc[g] * np.where(pl == 0, 1.0, -1.0)).astype(np.float32)
        It = torch.from_numpy(I).to(dev); At = torch.from_numpy(act).to(dev)
        LPo = torch.from_numpy(lp_old).to(dev); Gt = torch.tensor(ret, dtype=torch.float32, device=dev)
        ADV = None
        if vals is not None:   # decisions are recorded in play order, as gae() needs
            adv_np, tgt_np = gae(g, pl, ret, np.concatenate(vals), a.gae_lambda)
            ADV = torch.from_numpy(adv_np).to(dev); Gt = torch.from_numpy(tgt_np).to(dev)
        n = len(I)
        dorm = Dormancy(net) if a.dormant_every and not a.separate and (it == 1 or it % a.dormant_every == 0) else None
        st = ppo_update(net, opt, magnet, n, lambda i: (feats[It[i]], masks[It[i]]), At, LPo, Gt, ADV,
                        clip=a.clip, alpha=alpha, epochs=a.epochs, batch=a.batch, dev=dev, ac=ac, QA=QA, PO=PO,
                        gns=GradNoise() if a.gns else None)
        if dorm is not None:
            with open(os.path.join(out, "dormancy.jsonl"), "a") as df:
                df.write(json.dumps({"it": it, **dorm.result()}) + "\n")
        if a.gns:
            with open(os.path.join(out, "gns.jsonl"), "a") as gf:
                gf.write(json.dumps({"it": it, "decisions": n, **{k: v for k, v in st.items() if k.startswith("gns_")}}) + "\n")
        for _, em_ in emas:
            em_.update(net)
        if a.magnet_every and it % a.magnet_every == 0:
            refresh_magnet(magnet, net)
        if it % a.eval_every == 0 or it == a.iters:
            e = evaluate(it)
            if e < best:
                best = e
                torch.save(net.state_dict(), os.path.join(out, "best.pt"))
                if a.magnet_best:
                    refresh_magnet(magnet, net)
            curve[-1].update({"kl": st["kl"], "entropy": st["entropy"]})
            print(f"           {n / a.games:.1f} decisions/game, P0 mean payoff {np.nanmean(outc):+.3f}, last kl {st['kl']:.4f}, entropy {st['entropy']:.3f}", flush=True)
    torch.save(net.state_dict(), os.path.join(out, "last.pt"))
    for j_, (d_, em_) in enumerate(emas):
        torch.save(em_.state_dict(), os.path.join(out, "ema.pt" if j_ == 0 else f"ema-{d_:g}.pt"))
    from yomi.db import put_blob   # 2026-12-14: the curve is a row of the database (blobs, named <out>/curve.json), not a file
    put_blob(os.path.join(out, "curve.json"), {"args": vars(a), "curve": curve, "best_exploitability": best})
    print(f"best exploitability {best:.4f}; wrote {out}")


if __name__ == "__main__":
    main()
