"""Fixed networks, sampled moves, no training: do the hub's games come out alike with the compact engine (YOMI_ENGINE=1) and without? The draws differ between the two (another order of
the decisions), so this compares averages over many games: win rates, game length, how often each action is made. The deals are the same in both.
usage: hub_engine_fixed.py <hub exe> <engine dll> <folder with net-U.bin, net-W.bin, net-X.bin> <folder for the rows files> [calls] [games a call] [gpu|cpu]
Three of four games are U against the Hard AI, the others U against itself, W and X; laid out as the trainer does: 16 specs, k 64, chunk 64."""
import json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
exe, dll, nets, out = sys.argv[1:5]
calls, games, backend = int((sys.argv[5:6] or [60])[0]), int((sys.argv[6:7] or [2048])[0]), (sys.argv[7:8] or ["gpu"])[0]
base = dict(os.environ, YOMI_SPEED_INPUTS="1", YOMI_ORACLE="1", YOMI_NO_BACKOUT="1", YOMI_TURN_BUDGET="50", YOMI_GEM_INPUTS="1", YOMI_GEMS8="1", YOMI_DDTRACE="0", YOMI_HUB_LISTEN="off", YOMI_ENGINE_DLL=dll)
NETS = {"learner": [f"{nets}/net-U.bin", "1"], "b": [f"{nets}/net-W.bin", "1"], "c": [f"{nets}/net-X.bin", "1"]}
g = games // 16
KIND = ["hard"] * 12 + ["self", "W", "W", "X"]   # per spec
def specs(call):
    l = []
    for i, kind in enumerate(KIND):
        s = 800_000_001 + (call * 16 + i) * g   # deals no training game had
        if kind == "hard": l.append(["net", "builtin", g, s, 0, None] if i % 2 == 0 else ["builtin", "net", g, s, 1, None])
        else: l.append(["net", "net", g, s, -1 if kind == "self" else i % 2, None if kind == "self" else {"W": "b", "X": "c"}[kind]])
    return l
def run(on):
    rows = f"{out}/fixed-{on}.rows"; err = open(f"{out}/fixed-{on}.err", "w")
    p = subprocess.Popen([exe, "selfplay-hub"] + (["--backend", "cpu"] if backend == "cpu" else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=dict(base, YOMI_ENGINE=str(on)), text=True)
    json.loads(p.stdout.readline()); won = {}; length = {}; act = {}; t0 = time.time(); batches = 0
    for call in range(calls):
        p.stdin.write(json.dumps({"cmd": "play", "nets": NETS, "specs": specs(call), "k": 64, "record": True, "feature_limit": 2521, "record_feature_limit": 0, "greedy": False,
                                  "seed": 77_000 + call * 2, "rows": rows, "gather_frac": 0.5, "gather_ms": 0.5, "chunk": 64}) + "\n"); p.stdin.flush()
        r = json.loads(p.stdout.readline())
        if "error" in r: raise SystemExit(f"arm {on}: {r['error'][:1500]}")
        batches += r["prof"]["batches"]
        for x in r["results"]:
            kind = KIND[x[0]]; seat = specs(0)[x[0]][4]; won.setdefault(kind, {})[x[2]] = 0.5 if x[3] < 0 else float(x[3] == max(seat, 0)); length.setdefault(kind, {})[x[2]] = float(x[4])
        n, _, na = np.fromfile(rows, "<i4", 3); key = np.fromfile(rows, "<i8", n, offset=12); a = np.fromfile(rows, "<i4", n, offset=12 + 12 * n); lp = np.fromfile(rows, "<f4", n, offset=12 + 16 * n)
        u, inv = np.unique(key, return_inverse=True)   # the learner's decisions, by game
        c = np.zeros((len(u), na + 2)); np.add.at(c, (inv, a), 1); np.add.at(c, (inv, na), 1); np.add.at(c, (inv, na + 1), lp)
        s = act.setdefault("sums", np.zeros((3, na + 2))); s[0] += len(u); s[1] += c.sum(0); s[2] += (c * c).sum(0)
    p.stdin.write('{"cmd":"quit"}\n'); p.stdin.flush(); p.wait(60); os.remove(rows)
    return won, length, act["sums"], time.time() - t0, batches / calls
with ThreadPoolExecutor(2) as ex: A, B = ex.map(run, [0, 1])
print(f"{calls} calls of {games} games an arm; {A[3]:.0f} s and {B[3]:.0f} s, side by side; {A[4]:.0f} and {B[4]:.0f} batches a call")
def pair(a, b):
    assert a.keys() == b.keys(), (len(a), len(b)); d = np.array([b[k] - a[k] for k in a]); se = d.std(ddof=1) / math.sqrt(len(d)); return len(d), np.mean(list(a.values())), np.mean(list(b.values())), d.mean(), se
for name, i in (("U wins", 0), ("turns", 1)):
    for kind in ("hard", "W", "X", "self"):
        n, x, y, d, se = pair(A[i][kind], B[i][kind]); print(f"{name} {kind:5} {n:6} games: old {x:.4f} new {y:.4f}, difference {d:+.4f} +- {se:.4f} (z {d / max(se, 1e-9):+.2f})")
(na_, ca, qa), (nb_, cb, qb) = A[2], B[2]; ma, mb = ca / na_, cb / nb_
se = np.sqrt((qa / na_ - ma ** 2) / na_ + (qb / nb_ - mb ** 2) / nb_); z = (mb - ma) / np.maximum(se, 1e-12); common = (ca + cb >= 1000); common[-2:] = False
print(f"per game: decisions old {ma[-2]:.3f} new {mb[-2]:.3f} (z {z[-2]:+.2f}); summed log-probability of the moves made old {ma[-1]:.3f} new {mb[-1]:.3f} (z {z[-1]:+.2f})")
zz = z[common]; top = np.argsort(-np.abs(np.where(common, z, 0)))[:5]
print(f"{common.sum()} actions made at least 1,000 times: root mean square z {math.sqrt((zz ** 2).mean()):.2f} (by chance about 1), largest " + ", ".join(f"#{i} {ma[i]:.3f}/{mb[i]:.3f} z {z[i]:+.2f}" for i in top))
