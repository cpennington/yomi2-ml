"""python/daily_puzzle.py on a made-up combat: the opponent blocks too much, so the throw is the read and the attack is best with no read."""
import copy, json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from daily_puzzle import kinds_of, levels, puzzles, states, tables

MOVES = ["play A0", "play T0", "play d0", "play L0"]; KEYS = ["X/Normal_A", "X/Throw", "X/Dodge", "X/Low_Block"]
M = np.array([[0.0, 0.5, 0.4, -0.2], [-0.5, 0.0, 0.3, 0.6], [-0.4, 0.2, 0.0, 0.0], [0.2, -0.6, 0.0, 0.0]])   # the row player's worth: attack, throw, dodge, block
BLOCKS = [0.05, 0.1, 0.05, 0.8]; ATTACKS = [0.1, 0.7, 0.1, 0.1]


def line(n=8, mine=ATTACKS, theirs=BLOCKS, second=None):
    seat = {"character": "X", "gem": "Red", "life": 50, "meter": 1, "kd": False, "edge": False, "effects": [], "known": KEYS[:1], "discard": [KEYS[1], KEYS[1]], "ongoing": [], "bottom": [], "aside": None, "asked": 3, "stance": False, "hidden": 3, "unplaced": KEYS[1:] + KEYS,
            "hold": [[0.4, 0.45], [0, 0], [0.7, 0.95], [0.5, 0.6], [0.5, 0.7]], "used": 3, "effective": 90.0, "hands": [KEYS] * n, "cards": [KEYS] * n}
    table = np.broadcast_to(M, (n, n, 4, 4)).tolist()
    return {"game": 7, "combat": 2, "mover": 0, "turn": 2, "nets": ["a", "b"], "characters": ["X", "X"], "moves": [[MOVES] * n] * 2, "odds": [[[mine] * n] * 2, [[theirs] * n] * 2], "value": table,
            "value2": np.broadcast_to(M if second is None else second, (n, n, 4, 4)).tolist(),
            "board": {"seats": [seat, copy.deepcopy(seat)], "history": [{"cards": [KEYS[0], None], "winner": 0}, {"cards": [KEYS[1], KEYS[0]], "winner": 1}], "storm": None,
                      "kinds": dict(zip(KEYS, ["attack", "throw", "dodge", "block"]))}}


def solve_as(monkey):   # (load sorts the cards: attack, block, throw, dodge) the solved mix of the toy table is not the point here: let it agree with the nets
    import daily_puzzle
    daily_puzzle.solve = lambda u, legal: monkey


def run(d):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f: f.write(json.dumps(d) + "\n")
    pos = tables(f.name); os.unlink(f.name)
    solve_as([np.tile(np.array(x)[[0, 3, 1, 2]], (8, 1)) for x in (ATTACKS, BLOCKS)])
    return puzzles(pos[0])


def test_the_read_is_a_puzzle():
    ahead, seat, p = run(line())
    assert seat == 0 and p["options"][p["best"]]["key"] == "X/Throw", p
    assert abs(p["options"][p["best"]]["win"] - 100 * (0.5 + (M[1] @ BLOCKS) / 2)) < 0.11
    assert [round(x) for x in p["range"]["avg"]] == [5, 0, 10, 5, 80]
    assert [p["options"][i]["key"] for i in p["ladder"]["you"]] == [KEYS[0], KEYS[1], KEYS[3]] and p["ladder"]["they"] == ["block", "attack"], p["ladder"]
    assert p["history"] == [{"you": "X/Normal_A", "them": None, "result": "won"}, {"you": "X/Throw", "them": "X/Normal_A", "result": "lost"}]
    assert p["hold"] == {"kind": "attack", "count": 40.0, "read": 45.0} and p["options"][0]["against"][1] is None


def test_a_second_judge_that_disagrees_drops_it():
    other = M.copy(); other[1, 3] = -0.9
    x = run(line(second=other)); assert x is None or x[1] == 1, x


def test_storms_drop_it():
    d = line(); d["board"]["storm"] = "Red"; assert run(d) is None


def test_states_come_from_the_tags():
    seat = lambda c, *e: {"character": c, "effects": list(e)}
    assert states(seat("River", "FS", "BKA1", "AIOx")) == ["finesse"] and states(seat("Dragon Midori", "HHA1", "HY")) == ["dragon"]
    assert states(seat("Lum", "FW2F1", "BOB2", "LR")) == ["bomb", "fireworks:2", "longrange"] and states(seat("Quince", "TTX", "PM1")) == ["mirror:1", "truths:X"]
    assert states(seat("Rook", "CAx", "DE12", "GS+")) == ["boost", "countdown:12"]
    assert states(seat("Troq", "GG!0", "LR")) == ["growth", "longrange"] and states(seat("Jaina", "AS!0", "PR")) == ["arcshot", "prohibited"]


def test_a_position_where_most_cards_lose_at_once_is_no_puzzle():
    d = line(second=np.where(np.arange(4)[:, None] == 1, M, -1.0)); d["value"] = d["value2"]; x = run(d); assert x is None or x[1] == 1, x


def test_a_hand_set_aside_is_what_the_first_question_asks_about():
    d = line(); them = d["board"]["seats"][1]
    them.update(stance=True, hidden=0, known=KEYS, effects=["FS"], character="River", aside={"known": KEYS[:1], "hidden": 3, "hands": [KEYS] * 8})
    _, _, p = run(d)
    assert p["hold"]["aside"] and p["them"]["hidden"] == 0 and p["them"]["aside"] == {"known": [{"key": KEYS[0], "n": 1}], "hidden": 3} and p["them"]["states"] == ["finesse"] and "aside" not in p["you"]


def test_the_kinds_add_up_to_the_range():
    cell = np.array([[0.9, 0.1, 0.5], [0.8, np.nan, 0.4]]); q = np.array([[0.6, 0.2, 0.2], [0.5, 0.0, 0.5]]); kind = np.array([0, 0, 4]); got = kinds_of(cell, q, kind)
    share = [q[:, kind == k].sum() / 2 for k in range(5)]
    assert got[1:4] == [None] * 3 and abs(sum(s * v for s, v in zip(share, got) if v is not None) - 50 * np.nansum(cell * q)) < 1e-9, got


def test_levels_must_go_round():
    assert levels([[50] * 5, [40] * 5], 0, [1] * 5) is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
