"""Opponent choice by ability with the dealt character and gem (2026-12-15, Cale): the league games a main plays against pool nets are drawn per
opponent character, favoring the nets that are strongest with that character (and a gem), so a main keeps facing the best players of each.

Skill of a net: its win rate with each character and with each gem over its games against the sealed panel mains (panel rows from 2026-12-21, `by_char`, python/panel.py), combined
additively around its overall panel win rate: skill(net, c, g) = overall + (win rate with c - overall) + (win rate with g - overall). In a block of games
whose opponent plays character c and gem g, a pool net's draw weight is its usual difficulty weight times exp(beta * z), z = the net's skill(c, g) standardised
over the pool (nets without a panel row: z = 0). beta is the island's setting (table char_opps; default off).

  python -m yomi charopps status | on <island|all> [beta] | off <island|all>      (python python/charskill.py ... works too)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_BETA = 0.5   # mild: a net one standard deviation above the pool in skill is drawn 1.65 times as often


def _rel(p):
    from yomi.db import ROOT
    p = os.path.normpath(p).replace("\\", "/")
    r = os.path.relpath(p, ROOT).replace("\\", "/") if os.path.isabs(p) else p
    return r


def table(paths, chars, gems):
    """{net path: (overall, win rate per character (nan where unplayed), win rate per gem)} for the paths with a panel row that has by_char."""
    import json
    from yomi.db import connect
    db = connect(); out = {}
    want = {_rel(p): p for p in paths if p != "builtin"}
    for path, raw in db.execute("SELECT path, raw FROM panel WHERE path IS NOT NULL AND raw LIKE '%by_char_of%' ORDER BY id"):
        k = _rel(path)
        if k not in want:
            continue
        try:
            rec = json.loads(raw.strip()); bc = rec["by_char"]
        except Exception:
            continue
        def rate(d, keys):
            return np.array([d[str(x)][0] / d[str(x)][1] if str(x) in d and d[str(x)][1] else np.nan for x in keys])
        wc, wg = rate(bc["c"], chars), rate(bc["g"], gems)
        n = sum(v[1] for v in bc["c"].values())
        overall = sum(v[0] for v in bc["c"].values()) / max(1, n)
        out[want[k]] = (overall, wc, wg)
    return out


class Skill:
    """Per pool net skill for a (character, gem) block."""
    def __init__(self, league, tab, chars, gems):
        self.n = len(league); self.have = np.array([o in tab for o in league])
        self.ov = np.array([tab[o][0] if o in tab else np.nan for o in league])
        self.wc = np.array([tab[o][1] if o in tab else np.full(len(chars), np.nan) for o in league])   # nets x chars
        self.wg = np.array([tab[o][2] if o in tab else np.full(len(gems), np.nan) for o in league])
        self.chars, self.gems = list(chars), list(gems)

    def z(self, ci, gi):
        """Standardised skill of every league entry for character index ci and gem index gi (0 for nets without a row)."""
        s = self.ov + np.nan_to_num(self.wc[:, ci] - self.ov) + np.nan_to_num(self.wg[:, gi] - self.ov)
        z = np.zeros(self.n)
        if self.have.sum() >= 3:
            m, sd = np.nanmean(s[self.have]), np.nanstd(s[self.have])
            if sd > 1e-9:
                z[self.have] = (s[self.have] - m) / sd
        return z


def blocks(league, w, skill, beta, n_games, nets_per_block, rng, chars, gems, max_chars=0):
    """The league games as blocks (seat of the learner, opponent character, opponent gem, games, opponent entry index) over 2 seats x every character:
    each block's opponents are drawn without replacement with weight w * exp(beta * z) and share its games. Returns [(seat, char, gem, games, index)]."""
    cs = list(range(len(chars)))
    if 0 < max_chars < len(cs):   # 2026-12-16: only this many characters per iteration (drawn afresh each time), so the games form as few groups (workers, opponent nets) as before the feature
        cs = sorted(rng.choice(len(cs), size=max_chars, replace=False).tolist())
    nb = 2 * len(cs); per_block = max(2, n_games // nb // 2 * 2); out = []
    for seat in (0, 1):
        for ci in cs:
            c = chars[ci]
            gi = int(rng.integers(len(gems)))
            wb = w * np.exp(beta * skill.z(ci, gi)); wb /= wb.sum()
            k = min(nets_per_block, len(league))
            picks = rng.choice(len(league), size=k, replace=False, p=wb)
            share = wb[picks] / wb[picks].sum()
            gms = np.maximum(2, (share * per_block / 2).round().astype(int) * 2)
            for p_, g_ in zip(picks, gms):
                out.append((seat, c, gems[gi], int(g_), int(p_)))
    return out


# ---- the island switch (table char_opps)
def blocks_n(island, db=None):
    """Characters drawn per iteration for the island (0 = all of them); python -m yomi charopps blocks <island|all> N."""
    from yomi.db import connect
    db = db or connect()
    r = db.execute("SELECT blocks FROM char_opps WHERE island=?", (island,)).fetchone()
    return int(r[0]) if r and r[0] else 0


def beta(island, db=None):
    from yomi.db import connect
    db = db or connect()
    r = db.execute("SELECT beta FROM char_opps WHERE island=?", (island,)).fetchone()
    return float(r[0]) if r and r[0] else 0.0


def main(rest):
    import registry
    from yomi.db import connect
    db = connect(); cmd = rest[0] if rest else "status"
    if cmd == "blocks":
        with db:
            for I in (list(registry.ISLANDS) if rest[1] == "all" else [rest[1]]):
                db.execute("INSERT OR IGNORE INTO char_opps(island, beta) VALUES(?,0)", (I,))
                db.execute("UPDATE char_opps SET blocks=? WHERE island=?", (int(rest[2]), I))
    if cmd in ("on", "off"):
        with db:
            for I in (list(registry.ISLANDS) if rest[1] == "all" else [rest[1]]):
                db.execute("INSERT OR REPLACE INTO char_opps(island, beta) VALUES(?,?)", (I, (float(rest[2]) if len(rest) > 2 else DEFAULT_BETA) if cmd == "on" else 0.0))
    for I in registry.ISLANDS:
        b = beta(I, db); print(f"{I}: {'beta ' + str(b) + (f', {blocks_n(I, db)} characters per iteration' if blocks_n(I, db) else ', all characters per iteration') if b else 'off'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
