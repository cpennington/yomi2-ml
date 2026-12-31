"""Daily puzzles for the replay site, from combats of bot games solved over the hands both players may hold (Yomi.ReplayReview --combat --weigh, src/Yomi.ReplayReview/OpenerGame.cs and HandWeights.cs).

A puzzle is one seat of one position with one of its hands: how likely the opponent holds a kind of card, how often they play each kind, and which card is best against that. It is kept only when the answer
does not hang on one bot: the card must be best against the nets' average range, at least --gap points ahead, and never more than SLACK points behind the best one against any single net's range or the
solved mix, by the prices of either judge. It must not be the card that is best with no read. The nets must also roughly agree on the range, and the first net must like the card itself.

  python python/daily_puzzle.py data/combat-game/puzzle.jsonl --out data/puzzles [--gap 2]
  python python/daily_puzzle.py data/combat-game/puzzle.jsonl --check      only how good the weighed hands are

The output is derived from the game (card keys and results): it stays in data/ and goes to the site with scripts/upload-puzzles.mjs of the replay site, never into git.
"""
import argparse, collections, json, os, re
import numpy as np
from combat_gap import flip, load, solve

KINDS = ["attack", "reversal", "throw", "dodge", "block"]
# Lasting states the page explains beside a player (STATES in the replay site's src/lib/puzzle.ts), by the engine's tag: any player's, then those of one character. A number is how many combats are left.
STATES = {"LR": "longrange", "GS+": "boost", "RO": "restrained", "PO": "poisoned", "PR": "prohibited", "DE": "countdown"}
OWN = {"River": {"FS": "finesse", "HS": "hyper"}, "Quince": {"TT": "truths", "PM": "mirror"}, "Lum": {"BA": "bamboo", "BO": "bomb", "CA": "cake", "CH": "cherries", "FW": "fireworks", "FI": "fish"},
       "Jaina": {"AS": "arcshot"}, "Zane": {"CB": "crashbomb"}, "Onimaru": {"CS": "soldiers", "FA": "authority"}, "Persephone": {"LP": "pets"}, "Gwen": {"DP": "portal", "DS": "desperation"}, "Troq": {"GG": "growth"},
       "Grave": {"WS": "wind"}, "Valerie": {"RD": "rainbow", "BU": "burst"}, "Vendetta": {"FR": "frostweb"}, "Setsuki": {"IN": "gift"}, "Bal-Bas-Beta": {"KA": "keepaway"}}
COUNTED = {"DE": r"\d+", "PM": r"\d", "FW": r"\d", "TT": "[XYZ]"}   # what to keep of the rest of the tag

SLACK = 1.0   # win chance in points: less than half the lead a puzzle needs, so a near tie for one bot does not throw a clear answer out


def tables(path):
    """combat_gap's positions with the second judge's table as u2 (None without one)."""
    out = load(path); second = {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("value2"): second[d["game"]] = d["value2"]
    for d in out:
        v = second.get(d["game"]); d["u2"] = None; d.pop("value2", None)
        if v is None: continue
        d["u2"] = np.full(d["u"].shape, np.nan); at = [{m: k for k, m in enumerate(n)} for n in d["names"]]
        for i, hand in enumerate(d["moves"][0]):
            for j, other in enumerate(d["moves"][1]):
                d["u2"][i, j][np.ix_([at[0][m] for m in hand], [at[1][m] for m in other])] = np.array(v[i][j], dtype=float)
    return out


def levels(against, start, held):
    """The Yomi levels: my card with no read, their best answer to it, my best answer to that, and so on. None when they do not go round (a level repeats the one before)."""
    t = np.array([[np.nan if v is None else v for v in row] for row in against]); can = [k for k in range(len(KINDS)) if held[k] >= 0.25 and not np.isnan(t[:, k]).any()]
    if len(can) < 2: return None
    you, they = [start], []
    for _ in range(2):
        k = min(can, key=lambda k: t[you[-1], k]); they.append(k); you.append(int(t[:, k].argmax()))
    return (you, they) if you[0] != you[1] != you[2] and they[0] != they[1] else None


def worth(u, q):
    """Win chance of every card [my hand, their hand, my card] against the mix q [their hand, their card]."""
    return 0.5 + np.einsum("ijab,jb->iaj", np.nan_to_num(u), q) / 2


def kinds_of(cell, weight, kind):
    """Win chance in percent against each kind of card, None for one they cannot play. cell and weight [their hand, their card]: the cards of a kind count as often as they play them, so that the kinds add up to the
    win chance against the range; the caller adds a little of an even mix for the kinds they hardly play."""
    x = np.where(np.isnan(cell), 0, weight); return [float(100 * (np.nan_to_num(cell) * x)[:, kind == k].sum() / x[:, kind == k].sum()) if x[:, kind == k].any() else None for k in range(5)]


def states(seat):
    """The states of a seat of the board, such as "finesse", "fireworks:2" or "truths:X"."""
    out = ["dragon"] if seat["character"] == "Dragon Midori" else []; tags = STATES | OWN.get(seat["character"], {})
    for e in seat["effects"]:
        t = next((t for t in tags if e.startswith(t)), None)
        if t is None: continue
        rest = re.match(COUNTED[t], e[len(t):]) if t in COUNTED else None
        if t in COUNTED and not rest: continue
        out.append(tags[t] + (f":{int(rest[0]) if rest[0].isdigit() else rest[0]}" if rest else ""))
    return sorted(set(out))


def aside(seat, h=None):
    """The cards a seat has set aside (River's hand in a stance, Midori's human hand): what the other player knows of it, or with h all of that hand."""
    x = seat.get("aside")
    if not x: return {}
    return {"aside": {"known": count(x["known"]), "hidden": x["hidden"]} if h is None else count(x["hands"][h])}


def count(cards):
    return [{"key": k, "n": n} for k, n in sorted(collections.Counter(cards).items())]


def puzzles(d, gap=2.0, min_hands=40, why=None):
    """The best puzzle of a position, or None; why counts what stopped each seat."""
    why = collections.Counter() if why is None else why; b = d["board"]
    if b["storm"]: why["gem storm"] += 2; return None
    both = d["u"] if d["u2"] is None else (d["u"] + d["u2"]) / 2; solved = solve(both, d["legal"]); found = []
    for s in (0, 1):
        o = 1 - s; turn = (lambda x: x) if s == 0 else flip; me, op = b["seats"][s], b["seats"][o]
        if op["effective"] < min_hands: why["too few likely hands"] += 1; continue
        key = [{m: k for ms, ks in zip(d["moves"][z], b["seats"][z]["cards"]) for m, k in zip(ms, ks)} for z in (0, 1)]
        if None in key[0].values() or None in key[1].values(): why["an opening that is no card"] += 1; continue
        kind = np.array([KINDS.index(k) if k in KINDS else -1 for k in (b["kinds"][key[o][m]] for m in d["names"][o])])
        if (kind < 0).any(): why["an opening that is no card"] += 1; continue
        ranges = {n: d["p"][k][o] for k, n in enumerate(d["nets"]) if "@" not in n}; nets = list(ranges); ranges["solved"] = solved[o]
        share = {n: np.array([q.mean(0)[kind == k].sum() for k in range(5)]) for n, q in ranges.items()}
        apart = np.mean([abs(share[x] - share[y]).sum() / 2 for i, x in enumerate(nets) for y in nets[:i]]) if len(nets) > 1 else 0
        if apart >= 0.3: why["the nets disagree on the range"] += 1; continue
        mean = np.mean([ranges[n] for n in nets], 0); even = d["legal"][o] / d["legal"][o].sum(1, keepdims=True); u = turn(both)
        judges = [turn(x) for x in (d["u"], d["u2"]) if x is not None]; reads = [worth(j, q).mean(2) for j in judges for q in ranges.values()]
        w, blind = worth(u, mean), worth(u, even).mean(2); held = [float(d["legal"][o][:, kind == k].any(1).mean()) for k in range(5)]
        hold = [k for k in range(5) if 0.1 <= op["hold"][k][1] <= 0.9]; best_hand = None; stop = "the best card depends on the bot"
        if not hold: why["nothing to ask about the hand"] += 1; continue
        for h in range(len(w)):
            a = np.flatnonzero(d["legal"][s][h])
            if not 4 <= len(a) <= 9: continue
            m = w[h][a].mean(1); order = np.argsort(-m); best = int(order[0])
            if any(100 * (r[h][a].max() - r[h][a][best]) >= SLACK for r in reads): continue
            diff = w[h][a[best]] - w[h][a[order[1]]]; ahead = 100 * diff.mean(); noise = 100 * diff.std(ddof=1) / len(diff) ** 0.5
            if ahead < max(gap, 2 * noise): stop = "too close"; continue
            if 100 * (m[best] - m[order[2]]) > 30: stop = "hardly a choice"; continue   # all but one or two cards lose at once
            start = int(blind[h][a].argmax())
            if start == best: stop = "best with no read too"; continue
            if d["p"][0][s][h][a].argmax() != best: stop = "the first net plays another card"; continue
            cell = 0.5 + u[h][:, a] / 2; against = [kinds_of(cell[:, i], mean + 0.02 * even, kind) for i in range(len(a))]   # cell [their hand, my card, their card]
            lad = levels(against, start, held)
            if lad is None: stop = "the levels do not go round"; continue
            if best_hand is None or ahead > best_hand[0]: best_hand = (ahead, h, a, m, best, against, lad)
        if best_hand is None: why[stop] += 1; continue
        ahead, h, a, m, best, against, (you, they) = best_hand; ask = min(hold, key=lambda k: abs(op["hold"][k][1] - 0.5)); pct = lambda v: round(100 * float(v), 1)
        side = lambda x: {k: x[k] for k in ("character", "gem", "life", "meter", "kd", "edge")} | {k: count(x[k]) for k in ("known", "discard", "ongoing", "bottom")} | {"states": states(x)}
        seen = {"known": count(me["aside"]["known"])} if me["stance"] else {}   # the stance cards are public anyway
        found.append((ahead, s, {
            "format": "yomi-puzzle/1", "turn": d["turn"], "you": side(me) | {"hand": count(me["hands"][h])} | aside(me, h) | seen, "them": side(op) | {"hidden": op["hidden"]} | aside(op), "unseen": count(op["unplaced"]),
            "history": [{"you": x["cards"][s], "them": x["cards"][o], "result": "even" if x["winner"] < 0 else "won" if x["winner"] == s else "lost"} for x in b["history"]],
            "hold": {"kind": KINDS[ask], "count": pct(op["hold"][ask][0]), "read": pct(op["hold"][ask][1])} | ({"aside": True} if op["stance"] else {}),
            "range": {"avg": [pct(share_) for share_ in np.mean([share[n] for n in nets], 0)], "lo": [pct(min(share[n][k] for n in nets)) for k in range(5)], "hi": [pct(max(share[n][k] for n in nets)) for k in range(5)]},
            "options": [{"key": key[s][d["names"][s][c]], "win": pct(m[i]), "against": [None if v is None else round(v, 1) for v in against[i]]} for i, c in enumerate(a)],
            "best": best, "ladder": {"you": you, "they": [KINDS[k] for k in they]}, "bots": len(nets)}))
    if not found: return None
    why["used"] += 1; return max(found, key=lambda x: x[0])


def check(pos):
    """Are the weighed hands better than counting cards? The real hand is the first part of 'unplaced'. Mean squared error of 'holds at least one of this kind', and the difference with its standard error."""
    rows = []
    for d in pos:
        for s in d["board"]["seats"]:
            real = {d["board"]["kinds"][k] for k in s["unplaced"][:s.get("asked", s["hidden"])]}
            rows += [(d["game"], (c - (k in real)) ** 2, (r - (k in real)) ** 2) for k, (c, r) in zip(KINDS, s["hold"]) if 0.02 < c < 0.98]
    x = np.array(rows); games = np.unique(x[:, 0]); diff = np.array([(x[x[:, 0] == g, 1] - x[x[:, 0] == g, 2]).mean() for g in games])
    se = diff.std(ddof=1) / len(diff) ** 0.5; used = [s["used"] for d in pos for s in d["board"]["seats"]]; eff = [s["effective"] for d in pos for s in d["board"]["seats"]]
    print(f"does the player hold a kind, {len(x)} questions: squared error {x[:, 1].mean():.4f} by counting, {x[:, 2].mean():.4f} weighed; better by {diff.mean():.4f} +- {se:.4f} a game")
    print(f"past choices looked at: median {np.median(used):.0f}; evenly weighed hands they leave: median {np.median(eff):.0f}, lowest tenth {np.percentile(eff, 10):.0f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--out"); ap.add_argument("--gap", type=float, default=2.0); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); pos = tables(a.file); check(pos)
    if a.check: return
    if not a.out: ap.error("--out <folder> or --check")
    os.makedirs(a.out, exist_ok=True); why = collections.Counter(); n = 0
    for d in pos:
        x = puzzles(d, a.gap, why=why)
        if x is None: continue
        n += 1; ahead, s, p = x; best = p["options"][p["best"]]
        with open(os.path.join(a.out, f"{d['nets'][0]}-{d['game']}-{s}.json"), "w", encoding="utf-8") as f: json.dump(p, f)
        print(f"game {d['game']} seat {s}: {p['you']['character']} against {p['them']['character']}, {best['key']} {best['win']:.0f}%, {ahead:.1f} points ahead" + "".join(f", {z['character']} has {', '.join(z['effects'])}" for z in d['board']['seats'] if z['effects']))   # the page shows those in STATES and OWN: look at the others by hand
    print(f"{n} puzzles from {len(pos)} positions"); print("\n".join(f"  {v} {k}" for k, v in why.most_common()))


if __name__ == "__main__":
    main()
