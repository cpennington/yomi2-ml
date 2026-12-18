"""Character, gem and seat win rates from logged full-game data, per source, with 95% intervals.

  python python/balance_report.py
"""
import glob, json
from itertools import combinations
import numpy as np

V = json.load(open('data/full/vocab.json')); CH, GM = V['characters'], V['gems']


def from_res(pattern='data/full/imit/shard*.res'):
    ch, gm, p0 = {c: [0, 0] for c in CH}, {g: [0, 0] for g in GM}, [0, 0]
    for f in glob.glob(pattern):
        for _, _, w, t, c0, c1, g0, g1 in np.fromfile(f, dtype='<i4').reshape(-1, 8):
            if w not in (0, 1) or t == 0:
                continue
            p0[0] += w == 0; p0[1] += 1
            for seat, c, g in ((0, c0, g0), (1, c1, g1)):
                if c0 != c1: ch[CH[c]][0] += w == seat; ch[CH[c]][1] += 1
                if g0 != g1: gm[GM[g]][0] += w == seat; gm[GM[g]][1] += 1
    return ch, gm, p0


def from_log(runs, lo=0, hi=10 ** 9):
    ch, gm, p0 = {c: [0, 0] for c in CH}, {g: [0, 0] for g in GM}, [0, 0]; have_gem = False
    for run in runs:
        for line in open(f'data/full/{run}/metrics.jsonl'):
            r = json.loads(line); G = r.get('games')
            if not isinstance(G, dict) or 'matchups' not in G or not (lo <= r['step'] <= hi):
                continue
            for k, (n, a, b, d) in G['matchups'].items():
                c0, c1 = k.split('|'); p0[0] += a; p0[1] += a + b
                if c0 != c1:
                    ch[c0][0] += a; ch[c0][1] += a + b; ch[c1][0] += b; ch[c1][1] += a + b
            for k, (n, a, b, d) in G.get('gempairs', {}).items():
                g0, g1 = k.split('|'); have_gem = True
                if g0 != g1:
                    gm[g0][0] += a; gm[g0][1] += a + b; gm[g1][0] += b; gm[g1][1] += a + b
    return ch, (gm if have_gem else None), p0


def main():
    srcs = {'hard vs hard': from_res(), 'sp2 self-play 60-200': from_log(['sp2'], 60, 200),
            'sp4+sp5 league': from_log(['sp4', 'sp5'])}
    names = list(srcs)
    for s in names:
        w, n = srcs[s][2]
        print(f'P0 win rate, {s}: {w / n:.3f} +-{1.96 * np.sqrt(.25 / n):.3f} (n={n})')
    R = {s: {c: (w / n if n else np.nan, n) for c, (w, n) in srcs[s][0].items()} for s in names}
    order = sorted(CH, key=lambda c: -np.nanmean([R[s][c][0] for s in names]))
    print('%-11s' % 'character' + ''.join('%25s' % s for s in names))
    for c in order:
        print('%-11s' % c + ''.join('   %.3f +-%.3f n=%7d' % (R[s][c][0], 1.96 * np.sqrt(.25 / max(1, R[s][c][1])), R[s][c][1])
                                     for s in names))
    for a, b in combinations(names, 2):
        x = np.argsort(np.argsort([R[a][c][0] for c in CH])); y = np.argsort(np.argsort([R[b][c][0] for c in CH]))
        print(f'rank correlation {a} vs {b}: {np.corrcoef(x, y)[0, 1]:.2f}')
    for s in names:
        g = srcs[s][1]
        if g:
            print(f'gems, {s}: ' + ', '.join(f'{k} {w / n:.3f}' for k, (w, n) in sorted(g.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1])))
                  + f'  (+-{1.96 * np.sqrt(.25 / max(1, min(n for _, n in g.values()))):.3f})')


if __name__ == '__main__':
    main()
