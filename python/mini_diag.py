"""Exact diagnostics of a mini-game policy net, from the true on-policy values (tree evaluation of the net's own
policy, python/mini_exact.py):

1. Value head: error of the net's value output against the true on-policy value of each info set (to the acting
   player), weighted by how often the info set is reached and unweighted.
2. Advantage estimators: on sampled self-play decisions, the true advantage is Q(I, a) - V(I) under the net's own
   policy. Compared estimators: GAE(lambda = 0, 0.95, 1) bootstrapped from the value head (what training uses),
   the same with the exact V (an oracle critic with no error), and the Expected-SARSA / Q-boosting target with
   exact Q (sum_b pi(b|I') Q(I', b) at the next own decision = TD(0) on exact V). Reported per estimator: bias
   (mean error), MSE split into variance (spread around the per-(I, a) mean estimate) and bias^2 (per-(I, a) mean
   vs truth), and correlation with the truth.
3. Exploitability by decision type: each player's exact best-response gain, split over the info sets where the
   policy loses it (gain[I] = reach * (Q_BR(I, a*) - sum_a pi Q_BR(I, a)); the gains sum to the best-response value
   minus the on-policy value). Types: combo choices, and card choices by turn and by whether the player is the
   active one (wins speed ties). This is the EXPLOITER-side split: it credits the info set where the best responder
   deviates, which is often an early info set it reaches in every game even when what it exploits is a later
   mistake of the target. Kept as a labelled extra; section 4 is the target-side attribution.
4. Target-side attribution, by turn (each info set of the target, i.e. the seat being exploited):
   - local regret vs a best-responding opponent: the opponent plays its exact best response to the target; at each
     target info set I, regret(I) = sum over I's nodes h of reach(h) * (Q(h, a*) - V(h)), a* = argmax of the
     aggregated Q(I, .), with the target's own policy after I. Weighted by the full reach this is exactly the payoff
     gain of changing the target's play at I alone (perfect recall: I occurs at most once on a path), so it is the
     target's mistake at I in units of game payoff. The counterfactual version (opponent and chance reach only, CFR's
     immediate regret) is reported beside it.
   - the same against the target's own policy as the opponent (self-play),
   - loss to the equilibrium opponent: v* - u(target, CFR+ opponent), split exactly over the target's info sets by the
     best-response-gain formula (target best-responding after I); a lower bound on each seat's exploitability that
     only counts mistakes the equilibrium punishes,
   - per turn both the total share and the total divided by the reach mass of the turn (expected number of target
     decisions at that turn), so long and short turns compare,
   - fix-one-turn: the target's policy at turn t replaced by the CFR+ policy (both seats), exploitability recomputed;
     the drop per turn, and the exploitability with ONLY turn t left as the net plays it (all other turns CFR+).

  python python/mini_diag.py --variant v1 [--net data/mini/v1/net/net.pt | --policy <policy.tsv>] [--games 65536]
      [--skip-adv] [--no-fix]
Writes <net dir>/diag-<net name>.txt (and prints it).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_supervised import Net, load  # noqa: E402
from mini_exact import load_tree, read_policy  # noqa: E402
from mini_selfplay import sample_games  # noqa: E402
from ppo_update import gae  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def decision_types(X, M, meta):
    f = meta["features"]
    act = X[:, f.index("iAmActive")] > 0
    combo = X[:, f.index("combo")] > 0
    tv = X[:, f.index("turn")]
    turns = np.unique(tv)
    t = np.searchsorted(turns, tv) + 1          # turn number 1, 2, ... (feature may be scaled)
    lab = np.empty(len(X), dtype=object)
    for i in range(len(X)):
        if combo[i]:
            lab[i] = "combo choice"
        else:
            lab[i] = f"turn {min(t[i], 3)}{'+' if t[i] >= 3 else ''} card, {'active' if act[i] else 'defending'}"
    return lab


def turn_of(X, meta):
    """Turn number (1, 2, ...) of every info set, from the (scaled) turn feature."""
    tv = X[:, meta["features"].index("turn")]
    return np.searchsorted(np.unique(tv), tv) + 1


def br_edges(tree, pe, player, bra):
    """pe with `player`'s decision edges replaced by its pure best-response actions bra[info set]."""
    e = tree.is_dec_edge & (tree.player[tree.edge_parent] == player)
    out = pe.copy()
    out[e] = (tree.edge_vocab[e] == bra[tree.edge_I[e]]).astype(np.float64)
    return out


def local_regret(tree, pe, target):
    """Per info set of `target` under the profile pe: (full-reach local regret, counterfactual regret, reach mass).
    regret(I) = sum_h w(h) * (Q(h, a*) - V(h)), a* = argmax_a sum_h w(h) Q(h, a), the target's own policy after I;
    w = full reach (exact gain of changing I alone) or counterfactual reach (target's own choices counted as 1)."""
    sign = 1.0 if target == 0 else -1.0
    val = sign * tree.node_values(pe)
    rch = tree.reach(pe); cf = tree.reach(pe, exclude_player=target)
    nI = tree.n_infosets; nv = int(tree.edge_vocab.max()) + 1
    e = np.nonzero(tree.is_dec_edge & (tree.player[tree.edge_parent] == target))[0]
    par = tree.edge_parent[e]
    flat = tree.edge_I[e] * nv + tree.edge_vocab[e]
    legal = np.bincount(flat, minlength=nI * nv) > 0
    nodes = np.unique(par)
    out = []
    for w in (rch, cf):
        q = np.bincount(flat, weights=w[par] * val[tree.child[e]], minlength=nI * nv)
        q = np.where(legal, q, -np.inf).reshape(nI, nv)
        v = np.bincount(tree.infoset[nodes], weights=w[nodes] * val[nodes], minlength=nI)
        r = q.max(1) - v
        r[~np.isfinite(r)] = 0.0
        out.append(np.maximum(r, 0.0))
    mass = np.bincount(tree.infoset[nodes], weights=rch[nodes], minlength=nI)
    return out[0], out[1], mass


def perf_diff(tree, pe, pe_eq, target):
    """Performance-difference split of D = u_target(CFR+ at the target's info sets, opponent as in pe) - u_target(pe):
    per target info set, sum over its nodes h of reach_pe(h) * (V_c(h) - sum_a pi(a|I) Q_c(h, a)), where the
    continuation c plays CFR+ for the target and pe's opponent. Exact (telescopes over the target's decisions); the
    target's own reach, so a mistake is credited where the target makes it. Returns (per info set, D)."""
    sign = 1.0 if target == 0 else -1.0
    mine = tree.is_dec_edge & (tree.player[tree.edge_parent] == target)
    pe_c = pe.copy(); pe_c[mine] = pe_eq[mine]
    vc = sign * tree.node_values(pe_c)
    rch = tree.reach(pe)
    e = np.nonzero(mine)[0]; par = tree.edge_parent[e]
    nodes = np.unique(par)
    s_pi = np.bincount(par, weights=pe[e] * vc[tree.child[e]], minlength=len(tree.type))
    d = np.bincount(tree.infoset[nodes], weights=rch[nodes] * (vc[nodes] - s_pi[nodes]), minlength=tree.n_infosets)
    D = vc[0] - sign * tree.node_values(pe)[0]
    return d, float(D)


def stats(est, true, I, a):
    err = est - true
    key = I.astype(np.int64) * 64 + a
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    mean_est = np.bincount(inv, weights=est) / cnt
    multi = cnt[inv] > 1
    var = float(np.mean((est[multi] - mean_est[inv][multi]) ** 2 * (cnt[inv][multi] / (cnt[inv][multi] - 1))))
    bias2 = float(np.mean((mean_est[inv][multi] - true[multi]) ** 2))
    return {"bias": float(err.mean()), "mse": float((err ** 2).mean()), "variance": var, "bias2": bias2,
            "corr": float(np.corrcoef(est, true)[0, 1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v1", help="folder under data/mini (v1, v3, m-h4/Gwen-Rook, long/...)")
    ap.add_argument("--net", default=None, help="mini_supervised Net weights (default: the variant's supervised net)")
    ap.add_argument("--policy", default=None, help="grade a policy file instead of a net (sections 1-2 skipped)")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--games", type=int, default=65536)
    ap.add_argument("--skip-adv", action="store_true", help="skip sections 1-2 (value head, advantage estimators)")
    ap.add_argument("--shapley-max", type=int, default=6, help="Shapley split over turns up to this many turns (2^turns evals)")
    ap.add_argument("--no-fix", action="store_true", help="skip the fix-one-turn exploitability runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    vdir = os.path.join(ROOT, "data", "mini", a.variant); data = os.path.join(vdir, "dataset")
    X, M, Peq, _, _, keys, meta = load(data)
    Peq = Peq.astype(np.float64)
    tree, _, _, _, actmap, isp = load_tree(data)
    if a.policy:
        P = read_policy(a.policy, keys, M, meta["actions"]); net = None; a.skip_adv = True
        src = a.policy
    else:
        a.net = a.net or os.path.join(vdir, "net", "net.pt"); src = a.net
        feats, masks = torch.tensor(X, device=dev), torch.tensor(M, device=dev)
        net = Net(X.shape[1], M.shape[1], a.hidden).to(dev)
        net.load_state_dict(torch.load(a.net, map_location=dev)); net.eval()
        with torch.no_grad():
            outs = [net(feats[b:b + 65536], masks[b:b + 65536]) for b in range(0, len(X), 65536)]
        P = torch.cat([F.softmax(o[0], -1) for o in outs]).double().cpu().numpy()
        Vh = torch.cat([o[1] for o in outs]).double().cpu().numpy()
    t0 = time.time()
    pe = tree.edge_probs(P)
    val = tree.node_values(pe); rch = tree.reach(pe)
    V, Q, w = tree.infoset_values(pe, val, rch)
    lines = [f"mini_diag: {src} on {a.variant} ({meta['game']})", ""]
    res2 = {}
    if not a.skip_adv:
        # 1. value head
        reached = w > 0
        err = Vh - V
        lines += ["1. Value head vs true on-policy info-set value (acting player's payoff, range -1..1)",
                  f"   RMSE unweighted {np.sqrt(np.mean(err[reached] ** 2)):.4f}, reach-weighted {np.sqrt(np.sum(w * err ** 2) / w.sum()):.4f}, "
                  f"mean error (reach-weighted) {np.sum(w * err) / w.sum():+.4f}; std of true values (reach-weighted) "
                  f"{np.sqrt(np.sum(w * (V - np.sum(w * V) / w.sum()) ** 2) / w.sum()):.4f}", ""]
        res2["value_rmse_reach"] = float(np.sqrt(np.sum(w * err ** 2) / w.sum()))

        # 2. advantage estimators on sampled self-play decisions
        vals = []
        I, act, _, pl, g, outc = sample_games(tree, net, feats, masks, actmap, a.games, 4096, dev, rng, values=vals)
        vhead = np.concatenate(vals).astype(np.float64)
        ret = outc[g] * np.where(pl == 0, 1.0, -1.0)
        true_adv = Q[I, act] - V[I]
        vex = V[I]
        est = {}
        for lam in (0.0, 0.95, 1.0):
            est[f"GAE {lam} (value head)"] = gae(g, pl, ret, vhead.astype(np.float32), lam)[0].astype(np.float64)
        for lam in (0.0, 0.95, 1.0):
            est[f"GAE {lam} (exact V, oracle critic)"] = gae(g, pl, ret, vex.astype(np.float32), lam)[0].astype(np.float64)
        est["Q-boost: Expected-SARSA, exact Q"] = est.pop("GAE 0.0 (exact V, oracle critic)")
        lines += [f"2. Advantage estimators vs true A = Q(I,a) - V(I) on {len(I):,} sampled decisions ({a.games:,} self-play games); "
                  f"std of true A {true_adv.std():.4f}",
                  "   | Estimator | Bias | MSE | Variance | Bias^2 (per I,a) | Corr with true A |",
                  "   |---|---|---|---|---|---|"]
        for k, e in est.items():
            s_ = stats(e, true_adv, I, act); res2[k] = s_
            lines.append(f"   | {k} | {s_['bias']:+.4f} | {s_['mse']:.4f} | {s_['variance']:.4f} | {s_['bias2']:.4f} | {s_['corr']:.3f} |")
        lines += ["   (All-actions exact advantages, Q(I, .) - V(I) for every legal action, have zero error by construction: the"
                  " ceiling for any learned Q.)", ""]

    # 3. exploitability by decision type, exploiter side (where the best responder deviates)
    lab = decision_types(X, M, meta)
    b0, v0, g0, br0 = tree.best_response(pe, 0); b1, v1, g1, br1 = tree.best_response(pe, 1)
    expl = (b0 + b1) / 2
    gain = np.where(isp == 0, g0, g1) / 2      # each player's gains, halved: they sum to the exploitability
    lines += [f"3. Exploitability {expl:.4f} (BR gains: P0 {b0 - v0:.4f}, P1 {b1 - v1:.4f}). EXPLOITER-side split (old): by "
              "the decision type of the info set where the best responder deviates, not where the target errs",
              "   | Decision type | Info sets | Reach share | Exploitability share | Gain |", "   |---|---|---|---|---|"]
    res3 = {}
    tot_w = w.sum()
    for t in sorted(set(lab)):
        m = lab == t
        res3[t] = {"infosets": int(m.sum()), "gain": float(gain[m].sum()), "reach": float(w[m].sum() / tot_w)}
        lines.append(f"   | {t} | {m.sum():,} | {w[m].sum() / tot_w:.1%} | {gain[m].sum() / expl:.1%} | {gain[m].sum():.4f} |")
    top = np.argsort(-gain)[:8]
    lines += ["   Largest single info sets: " + "; ".join(f"{keys[i]} ({lab[i]}) {gain[i]:.4f}" for i in top), ""]

    # 4. target-side attribution by turn
    turn = turn_of(X, meta); nT = int(turn.max())
    combo = X[:, meta["features"].index("combo")] > 0
    nI = len(X)
    pdl_br, lr_br, cf_br, mass_br = (np.zeros(nI) for _ in range(4))
    pdl_sp, lr_sp, mass_sp = (np.zeros(nI) for _ in range(3))
    pe_eq = tree.edge_probs(Peq)
    tot = {"pdl_br": 0.0, "pdl_sp": 0.0}
    for tgt, bra_opp in ((0, br1), (1, br0)):
        mine = isp == tgt
        pe_br = br_edges(tree, pe, 1 - tgt, bra_opp)
        d_, D_ = perf_diff(tree, pe_br, pe_eq, tgt); pdl_br[mine] = d_[mine]; tot["pdl_br"] += D_
        r, c, m_ = local_regret(tree, pe_br, tgt)
        lr_br[mine], cf_br[mine], mass_br[mine] = r[mine], c[mine], m_[mine]
        d_, D_ = perf_diff(tree, pe, pe_eq, tgt); pdl_sp[mine] = d_[mine]; tot["pdl_sp"] += D_
        r, _, m_ = local_regret(tree, pe, tgt)
        lr_sp[mine], mass_sp[mine] = r[mine], m_[mine]
    for arr in (pdl_br, lr_br, cf_br, pdl_sp, lr_sp):   # halve, as the exploitability averages the two seats
        arr /= 2
    # fix-one-turn and the Shapley split over turns: e(S) = exploitability with the turns in S replaced by CFR+
    ecache = {}

    def e_of(S):
        if S not in ecache:
            m = np.isin(turn, list(S))[:, None]
            ecache[S] = expl if not S else tree.exploitability(tree.edge_probs(np.where(m, Peq, P)))
        return ecache[S]
    fix, shap = {}, {}
    if not a.no_fix:
        T = list(range(1, nT + 1))
        for t in T:
            fix[t] = expl - e_of(frozenset([t]))
        if nT <= a.shapley_max:
            from itertools import combinations
            from math import factorial
            for t in T:
                rest = [u for u in T if u != t]; s_ = 0.0
                for k in range(len(rest) + 1):
                    wk = factorial(k) * factorial(nT - k - 1) / factorial(nT)
                    for S in combinations(rest, k):
                        s_ += wk * (e_of(frozenset(S)) - e_of(frozenset(S) | {t}))
                shap[t] = s_
    e_all = e_of(frozenset(range(1, nT + 1))) if shap else None
    lines += [f"4. TARGET-side attribution by turn (the seat being exploited; both seats averaged like the exploitability {expl:.4f}).",
              f"   Performance-difference split vs the exploiter (main measure): D = u(CFR+ target, exploiter) - u(target, exploiter) "
              f"= {tot['pdl_br'] / 2:.4f} (split sums to {pdl_br.sum():.4f}; >= the exploitability {expl:.4f}; the gap is how much CFR+ itself beats the pure exploiter),",
              "   split exactly over the target's info sets as reach(target's own play, exploiter) x (V_CFR+(h) - sum_a pi(a|I) Q_CFR+(h,a)):",
              "   the value lost at I by the target's own choice there, CFR+ play afterwards, so later mistakes are not credited to earlier turns.",
              f"   Same vs the target's own policy as opponent (self-play): {tot['pdl_sp'] / 2:.4f}. Local regret (best single-info-set fix, "
              f"target's own play after): vs exploiter {lr_br.sum():.4f}, vs self-play {lr_sp.sum():.4f};",
              f"   counterfactual (CFR immediate) regret vs exploiter {cf_br.sum():.4f}. Local regret vs the exploiter is dominated by"
              " punishing the exploiter's pure replies, not by the target's mistakes.",
              "   raw = the turn's share of the column total; per dec. = the turn's total / its reach mass (expected target decisions",
              "   per game at that turn), relative to the all-turn mean (1.00 = an average decision).",
              f"   Shapley = Shapley value of the turn in e(turns replaced by CFR+) (sums to {expl:.4f} - {e_all if e_all is not None else float('nan'):.4f});"
              " fix = exploitability drop from replacing that turn alone.",
              "   | Turn | Target decisions / game | Perf-diff vs exploiter: raw | per dec. | Shapley: raw | per dec. | Fix one turn: drop | "
              "Local regret vs exploiter: raw | Counterfactual vs exploiter: raw | Perf-diff vs self-play: raw | Local regret vs self-play: raw | per dec. |",
              "   |---|---|---|---|---|---|---|---|---|---|---|---|"]
    res4 = {"pdl_br": tot["pdl_br"] / 2, "pdl_sp": tot["pdl_sp"] / 2, "sum_local_br": float(lr_br.sum()),
            "sum_cf_br": float(cf_br.sum()), "sum_local_sp": float(lr_sp.sum()), "e_all_fixed": e_all, "turns": {}}
    mb_all = mass_br.sum() / 2; ms_all = mass_sp.sum() / 2

    def sh(x, m): return x[m].sum() / x.sum() if abs(x.sum()) > 1e-12 else float("nan")

    def pdec(x, m, mm, mall):   # per-decision rate of the turn relative to the all-turn rate
        return (x[m].sum() / max(mm[m].sum() / 2, 1e-300)) / (x.sum() / mall) if abs(x.sum()) > 1e-12 else float("nan")
    shap_tot = sum(shap.values()) if shap else None
    for t in range(1, nT + 1):
        m = turn == t
        mb = mass_br[m].sum() / 2
        row = {"decisions": float(mb), "decisions_sp": float(mass_sp[m].sum() / 2),
               "pdl_br": float(pdl_br[m].sum()), "pdl_br_share": sh(pdl_br, m), "pdl_br_per_dec": pdec(pdl_br, m, mass_br, mb_all),
               "local_br_share": sh(lr_br, m), "cf_br_share": sh(cf_br, m), "pdl_sp_share": sh(pdl_sp, m),
               "local_sp_share": sh(lr_sp, m), "local_sp_per_dec": pdec(lr_sp, m, mass_sp, ms_all),
               "combo_share_of_turn_pdl_br": float(pdl_br[m & combo].sum() / pdl_br[m].sum()) if abs(pdl_br[m].sum()) > 1e-12 else None}
        sv = fx = "-"
        spd = "-"
        if t in shap:
            row["shapley"] = shap[t]; row["shapley_share"] = shap[t] / shap_tot
            row["shapley_per_dec"] = (shap[t] / max(mb, 1e-300)) / (shap_tot / mb_all)
            sv = f"{row['shapley_share']:.1%}"; spd = f"{row['shapley_per_dec']:.2f}"
        if t in fix:
            row["fix_drop"] = fix[t]; fx = f"{fix[t]:+.4f} ({fix[t] / expl:.0%})"
        res4["turns"][t] = row
        lines.append(f"   | {t} | {mb:.2f} | {row['pdl_br_share']:.1%} | {row['pdl_br_per_dec']:.2f} | {sv} | {spd} | {fx} | "
                     f"{row['local_br_share']:.1%} | {row['cf_br_share']:.1%} | {row['pdl_sp_share']:.1%} | {row['local_sp_share']:.1%} | "
                     f"{row['local_sp_per_dec']:.2f} |")
    lines.append(f"   Combo choices' share of the perf-diff vs exploiter: {pdl_br[combo].sum() / pdl_br.sum():.1%}.")
    if fix:
        lines.append(f"   Fix-one-turn drops sum to {sum(fix.values()):.4f} of {expl:.4f} (turns interact: CFR+ at one turn is not a best "
                     "reply to the target's other turns).")
    top = np.argsort(-pdl_br)[:8]
    lines += ["   Largest target losses vs exploiter: " + "; ".join(f"{keys[i]} (turn {turn[i]}) {pdl_br[i]:.4f}" for i in top), ""]
    txt = "\n".join(lines)
    print(txt)
    base = os.path.splitext(os.path.basename(src))[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(src)), f"diag-{base}")
    open(out + ".txt", "w", encoding="utf-8").write(txt + "\n")
    json.dump({"net": src, "variant": a.variant, "exploitability": expl, "advantage": res2, "by_type": res3,
               "target_side": res4}, open(out + ".json", "w"), indent=1)
    print(f"[{time.time() - t0:.0f}s] wrote {out}.txt")


if __name__ == "__main__":
    main()
