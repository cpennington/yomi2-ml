"""The lasting states that change how a character plays or must be answered, for the analyses of an exploiter of one character (python/same_spot.py).

River's stances (2026-12-28), and, asked for by Cale the same day, Midori's Dragon Form and Lum's items; BalBasBeta's Long Range is of the same kind. Each state is a set of
conditions on FullEncoder's columns, read for the side that has the character ("side" 0: the acting player's own, 1: the other's).

Dragon Midori is a character of the engine that the encoder's one-hot does not have: it falls on index 0, Grave's (the nets still know it by its effects: docs/research-log.md, 2026-12-28). In a game where the side is known to be Midori the empty Midori column
is therefore Dragon Form; elsewhere it is told from Grave by the effect that only Dragon Form has (dragon())."""
import csv, os

NC, NR, ZONES = 22, 57, 76
EFFECTS, FINESSE, HYPER, HUMAN_CARDS = 1029, 94, 44, 106   # own effects (128 hashed columns, then the other side's); "FS", "HS", "HY" (the destroyed cards of the human form)
LONG_RANGE = 123                                           # "LR"
MIDORI = 2
ITEMS = {"Bamboo": 28, "Bomb": 30, "Cake": 31, "Cherries": 32, "Fireworks": 34, "Fish": 35}   # ranks; the other two (Bell, Coin) act once and do not stay
RANKS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "J": 7, "Throw": 8, "High Block": 9, "Low Block": 10, "Full Block": 11, "Dodge": 12, "X": 13, "Y": 14, "Z": 15, "Super 1": 16, "Super 2": 17, "Ability": 18}
DRAGON_CARDS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dumps", "cards.csv")


def states(char, side):
    """{state: [(column, on)]} of the side's character; {} for a character without one. River's, Midori's and BalBasBeta's exclude each other, Lum's items can be there together. Pure."""
    fx = EFFECTS + 128 * side
    if char == "River":
        return {"base stance": [(fx + FINESSE, 0), (fx + HYPER, 0)], "Finesse": [(fx + FINESSE, 1), (fx + HYPER, 0)], "Hyper Finesse": [(fx + FINESSE, 0), (fx + HYPER, 1)]}
    if char == "Midori":
        return {"human form": [(NC * side + MIDORI, 1)], "Dragon Form": [(NC * side + MIDORI, 0)]}
    if char == "BalBasBeta":
        return {"normal range": [(fx + LONG_RANGE, 0)], "Long Range": [(fx + LONG_RANGE, 1)]}
    if char == "Lum":
        there = {k: ZONES + NR * (3 + 8 * side) + r for k, r in ITEMS.items()}   # the side's cards that stay in play
        return {"no item": [(c, 0) for c in there.values()], "any item": None} | {k: [(c, 1)] for k, c in there.items()}
    return {}


def columns(char, side):
    """The columns states() reads. Pure."""
    return sorted({c for v in states(char, side).values() for c, _ in v or []})


def masks(char, side, X):
    """{state: rows in it}; X: rows by columns(char, side). A state of None is the opposite of the first. Pure."""
    at = {c: i for i, c in enumerate(columns(char, side))}; out = {}
    for k, v in states(char, side).items():
        if v is None:
            out[k] = ~next(iter(out.values())); continue
        m = X[:, 0] == X[:, 0]
        for c, on in v:
            m = m & ((X[:, at[c]] > 0.01) == bool(on))
        out[k] = m
    return out


def ranges(cond):
    """The hub's swap ranges for a state's conditions. Pure."""
    return [(c, 0.01, 999.0) if on else (c, -0.01, 0.01) for c, on in cond]


def state_arms(phases, char, side):
    """Arms of python/swap_test.py: the combat card in one state at a time, and by the character's hand where the state comes with another hand. Pure."""
    from swap_test import KINDS, PHASE0
    ph = sorted(phases); card = [PHASE0 + ph.index(x) for x in KINDS["card"]]; hand = 72 if side else 62; out = {}
    for k, v in states(char, side).items():
        if v is None:
            continue
        out[f"card, {char}: {k}"] = (card, False, ranges(v))
        for w, lo, hi in (("at most 7", -99, 7), ("from 8", 8, 99)) if char in ("River", "Midori") else ():
            out[f"card, {char}: {k}, its hand {w}"] = (card, False, ranges(v) + [(hand, (lo - 0.5) / 10, (hi + 0.5) / 10)])
    return out


def dragon_kinds(K, kinds, path=DRAGON_CARDS):
    """[gem, rank] -> index in kinds for Dragon Midori: Midori's gem cards from K [character, gem, rank], the rest from the card list."""
    rows = list(csv.reader(open(path, encoding="utf-8-sig"))); i = next(j for j, r in enumerate(rows) if r and r[0] == "Dragon Midori") + 1
    out = K[MIDORI].copy(); out[:, list(RANKS.values())] = kinds.index("other")
    while rows[i][1]:
        rank, typ, speed = rows[i][0], rows[i][1], rows[i][8]
        if typ == "Attack":
            s = int(speed); k = 0 if s <= 3 else 1 if s <= 6 else 2 if s <= 10 else 3   # as card_habits.kind_table
        else:
            k = kinds.index({"Dodge": "dodge", "Low Block": "low block", "High Block": "high block", "Full Block": "full block", "Ability": "ability"}[typ]) if typ != "Throw" else 4 if int(speed) <= 6 else 5
        out[:, RANKS[rank]] = k; i += 1
    return out


def dragon(x, side):
    """Rows of the encoder's x where the side is Dragon Midori: on Grave's index with an effect of Dragon Form."""
    return (x[:, NC * side] > 0) & (x[:, EFFECTS + 128 * side + HUMAN_CARDS] > 0)
