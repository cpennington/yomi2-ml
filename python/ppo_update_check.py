"""Bitwise check of python/ppo_update.ppo_update against the update loop full_stream.py had before the refactor
(commit 1c82692, kept below as old_update), on synthetic buffers, for the paths the league uses: fp32, tf32, GAE,
bf16 with oracle critic + belief aux + adapters, bf16-critic, adapters-only with --adapter-keys mine. Rerun after any
change to ppo_update.py that should not change behaviour:  .venv/Scripts/python.exe python/ppo_update_check.py"""
import copy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from nets import Net
from ppo_update import autocast, gae, ppo_update, set_precision
from belief import NR as BNR, OFF_UNSEEN, OPP_REVEALED
from aux_losses import BeliefAux

dev = torch.device("cuda")
NF, NA, ORC = 2789, 257, 2515
P25, P26 = 1000, 1001   # stand-ins for opener phase columns


def old_update(a, net, opt, magnet, critic, opt_c, n, FSd, M, A, LPo, G, ADV, ac, bel_cols, bel_stats, dev):
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        for b in range(0, n, a.batch):
            i = perm[b:b + a.batch]
            x, m = FSd[i], M[i]
            if critic is not None:
                with ac(critic=True):
                    vc = critic(x, m)[1]; lc = F.mse_loss(vc.float(), G[i])
                opt_c.zero_grad(); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
                if bel_cols is not None:
                    o = a.oracle_from
                    first = x[:, bel_cols[0]] > 0
                    sel = first | (x[:, bel_cols[1]] > 0)
                    hand = (4 * x[:, o:o + BNR]).round(); table = x[:, o + BNR:o + 2 * BNR].round()
                    rev = (4 * x[:, OPP_REVEALED:OPP_REVEALED + BNR]).round()
                    hid = (hand + (~first)[:, None] * table - rev).clamp_min(0).float()
                    U = (4 * x[:, OFF_UNSEEN + BNR:OFF_UNSEEN + 2 * BNR]).round().float()
                    sel = sel & (hid.sum(1) > 0) & (hid <= U).all(1)
                x = x.clone(); x[:, a.oracle_from:] = 0
            with ac():
                logits, v = net(x, m)
                lb = 0.0
                if bel_cols is not None and sel.any():
                    prior = torch.log(U[sel].clamp_min(1e-9)) + (U[sel] <= 0) * -1e9
                    z = net.bel(net.last_h[sel]).float()
                    lb_sum = -(hid[sel] * torch.log_softmax(z + prior, -1)).sum()
                    with torch.no_grad():
                        bel_stats[0] += lb_sum.item(); bel_stats[2] += hid[sel].sum().item()
                        bel_stats[1] += -(hid[sel] * torch.log_softmax(prior, -1)).sum().item()
                    lb = a.belief_aux * lb_sum / hid[sel].sum()
                logp = F.log_softmax(logits, -1)
                lp = logp.gather(1, A[i][:, None]).squeeze(1)
                adv = G[i] - v.detach() if ADV is None else ADV[i]
                ratio = (lp - LPo[i]).exp()
                pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                with torch.no_grad():
                    mlogp = F.log_softmax(magnet(x, m)[0], -1)
                pi = logp.exp()
                kl = (pi * (logp - mlogp) * m).sum(-1).mean()
                ent = -(pi * logp * m).sum(-1).mean()
                loss = pg + a.alpha * kl + 0.5 * F.mse_loss(v, G[i]) + lb
            opt.zero_grad(); loss.backward()
            if a.adapter_keys == "mine" and hasattr(net, "ad"):
                for B_ in net.ad.B:
                    B_.grad[:, net.ad.nc * net.ad.rc:] = 0
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return kl.item(), ent.item()


class A_: pass


def case(name, precision, oracle, belief, adapters, adapters_only, mine, gae_lam, n=20000):
    torch.manual_seed(123); g = torch.Generator(device="cpu").manual_seed(5)
    a = A_(); a.epochs, a.batch, a.clip, a.alpha = 2, 4096, 0.2, 0.1
    a.oracle_from = ORC if oracle else 0; a.belief_aux = 0.5 if belief else 0; a.adapter_keys = "mine" if mine else "all"
    set_precision(precision); ac = autocast(dev, precision)
    # synthetic sparse-ish rows: character/gem one-hots, opener phase flags, quarter-valued hidden cards
    X = torch.zeros(n, NF)
    X[torch.arange(n), torch.randint(0, 22, (n,), generator=g)] = 1
    X[torch.arange(n), 22 + torch.randint(0, 22, (n,), generator=g)] = 1
    X[torch.arange(n), 44 + torch.randint(0, 6, (n,), generator=g)] = 1
    X[torch.arange(n), 50 + torch.randint(0, 6, (n,), generator=g)] = 1
    X[:, 60:900] = (torch.rand(n, 840, generator=g) < 0.05).float() * torch.rand(n, 840, generator=g)
    X[torch.arange(n), P25 + torch.randint(0, 3, (n,), generator=g).clamp_max(1)] = (torch.rand(n, generator=g) < 0.6).float()
    X[:, ORC:ORC + BNR] = torch.randint(0, 2, (n, BNR), generator=g).float() * (torch.rand(n, BNR, generator=g) < 0.08) / 4
    X[:, OFF_UNSEEN + BNR:OFF_UNSEEN + 2 * BNR] = torch.randint(0, 5, (n, BNR), generator=g).float() / 4
    X = X.half().float().to(dev)
    M = torch.rand(n, NA, generator=g) < 0.1; M[:, 0] = True; M = M.to(dev)
    A = torch.multinomial(M.float(), 1).squeeze(1)
    LPo = -torch.rand(n, device=dev) * 2
    G = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1).to(dev)
    ADV = None
    if gae_lam < 1:
        key = np.repeat(np.arange(n // 10), 10); actor = np.tile([0, 1], n // 2)
        vals = np.random.default_rng(1).uniform(-1, 1, n).astype(np.float32)
        adv_np, tgt_np = gae(key, actor, G.cpu().numpy(), vals, gae_lam)
        ADV = torch.from_numpy(adv_np).to(dev); G = torch.from_numpy(tgt_np).to(dev)
    net = Net(NF, NA, 256, 3, ad=adapters).to(dev)
    if adapters:   # nonzero B so adapters matter
        with torch.no_grad():
            for B_ in net.ad.B: B_.normal_(0, 0.01)
    if belief:
        net.bel = nn.Linear(net.pi.in_features, BNR).to(dev)
        nn.init.normal_(net.bel.weight, 0, 0.01); nn.init.zeros_(net.bel.bias)
    magnet = Net(NF, NA, 256, 3, ad=adapters).to(dev).eval()
    critic = Net(NF, NA, 256, 3, ad=adapters).to(dev) if oracle else None
    if adapters_only:
        for n_, p_ in net.named_parameters(): p_.requires_grad_(n_.startswith("ad."))
    states = []
    for impl in ("old", "new"):
        net2 = copy.deepcopy(net); crit2 = copy.deepcopy(critic)
        opt = torch.optim.Adam([p for p in net2.parameters() if p.requires_grad], lr=3e-4)
        opt_c = torch.optim.Adam(crit2.parameters(), lr=3e-4) if crit2 is not None else None
        stats = [0.0, 0.0, 0.0]
        torch.manual_seed(77)
        if impl == "old":
            kl, ent = old_update(a, net2, opt, magnet, crit2, opt_c, n, X, M, A, LPo, G, ADV, ac,
                                 (P25, P26) if belief else None, stats, dev)
        else:
            aux = BeliefAux(a.belief_aux, a.oracle_from, (P25, P26), stats) if belief else None

            def mine_only(net_):
                for B_ in net_.ad.B:
                    B_.grad[:, net_.ad.nc * net_.ad.rc:] = 0
            st = ppo_update(net2, opt, magnet, n, lambda i: (X[i], M[i]), A, LPo, G, ADV, clip=a.clip, alpha=a.alpha,
                            epochs=a.epochs, batch=a.batch, dev=dev, ac=ac, critic=crit2, opt_c=opt_c,
                            hide_from=a.oracle_from if crit2 is not None else 0, aux=aux,
                            grad_hook=mine_only if mine and hasattr(net2, "ad") else None)
            kl, ent = st["kl"], st["entropy"]
        states.append((net2.state_dict(), crit2.state_dict() if crit2 is not None else {}, kl, ent, list(stats)))
    (s0, c0, k0, e0, b0), (s1, c1, k1, e1, b1) = states
    same = all(torch.equal(s0[k], s1[k]) for k in s0) and all(torch.equal(c0[k], c1[k]) for k in c0)
    moved = max((s0[k] - net.state_dict()[k]).abs().max().item() for k in s0 if s0[k].dtype.is_floating_point)
    print(f"{name:28s} weights {'IDENTICAL' if same else 'DIFFER'} (max change from start {moved:.2e}); "
          f"kl {k0:.6f}/{k1:.6f} entropy {e0:.6f}/{e1:.6f} belief stats equal {b0 == b1} {b0[2]:.0f} cards")
    return same and k0 == k1 and e0 == e1 and b0 == b1


def gae_case():
    """ppo_update.gae (all sequences stepped back at once) against gae_loop (row by row): bit-identical."""
    from ppo_update import gae, gae_loop
    rng = np.random.default_rng(1); same = True
    for games, lo, hi, lam in [(1, 1, 1, 0.95), (3, 1, 4, 0.95), (50, 1, 30, 1.0), (300, 3, 200, 0.95), (40, 1, 1, 0.5), (2048, 3, 110, 0.95)]:
        key, actor = [], []
        for g in range(games):
            lens = rng.integers(lo, hi + 1, size=2); i = [0, 0]; cur = 0; seq = []
            while i[0] < lens[0] or i[1] < lens[1]:
                if i[cur] < lens[cur]:
                    k = min(int(rng.integers(1, 6)), lens[cur] - i[cur]); seq += [cur] * k; i[cur] += k
                cur ^= 1
            key += [g * 1000 + int(rng.integers(0, 5))] * len(seq); actor += seq
        key = np.array(key, np.int64); actor = np.array(actor, np.int64); n = len(key)
        ret = np.where(rng.random(n) < .5, 1.0, -1.0).astype(np.float32); v = (rng.random(n) * 2 - 1).astype(np.float32)
        same &= all(np.array_equal(p_, q_) and p_.dtype == q_.dtype for p_, q_ in zip(gae_loop(key, actor, ret, v, lam), gae(key, actor, ret, v, lam)))
    print(f"gae vs gae_loop (6 cases up to 2048 games): identical {same}")
    return same


ok = gae_case()
ok &= case("fp32 plain", "fp32", False, False, False, False, False, 1.0)
ok &= case("tf32 plain", "tf32", False, False, False, False, False, 1.0)
ok &= case("tf32 gae0.95", "tf32", False, False, False, False, False, 0.95)
ok &= case("bf16 oracle+belief+gae (league)", "bf16", True, True, True, False, False, 0.95)
ok &= case("bf16-critic oracle", "bf16-critic", True, False, False, False, False, 0.95)
ok &= case("tf32 adapters-only mine", "tf32", True, True, True, True, True, 0.95)
print("ALL IDENTICAL" if ok else "MISMATCH")
