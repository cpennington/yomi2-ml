"""When a stage of the alternating loop ends (2026-12-24, Cale: "the main trains until it is winning against its current set of opponents, and then the exploiter trains until it
finds a new weakness, and then that loops"). Used by full_stream.py (--stop-main, --stop-exploiter); the fixed-round islands do not use it.

  main:       done once its win rate is at least GOAL against every exploiter kept so far, each judged on at least NEED recent games; "stuck" when the mean over the exploiters it still
              loses to has not risen by EPS in the last WINDOW iterations (compared with the WINDOW before them).
  exploiter:  done once its win rate against the main is at least its goal over the last LAST evals together; "stuck" by the same rule.
A stage that is stuck ends too: more of the same training does not get there. Neither stops before MIN iterations.

The loop itself now works in turns of a fixed length (turn(), python/loop_league.py)."""

GOAL, NEED, EPS, WINDOW, MIN, LAST = 0.5, 400, 0.01, 500, 300, 5
REST = 0.45   # of several exploiters attacked together, one that wins less than this gets no share of its own until it is back at GOAL
LITTLE = 0.02   # the weight of one that wins about half, when the parts follow what each still wins: one at 0.75 gets 0.25, five times the games of one at 0.55
CAST_GAIN = 0.1   # the sum over 22 exploiters moves by about 0.04 from chance alone
PATIENCE, GAIN = 3, 0.02   # turns of one side in a row, and how far they have to move the exploiter's win rate
LEVEL = 2, 0.02, 8        # an exploiter of the whole main has levelled off when this many turns together gained less than this, or after this many turns in all
CHAR_LEVEL = 1, 0.03, 4   # looser, for one that attacks a single character


def stuck(hist, window=WINDOW, eps=EPS):
    """hist: [(iteration, value)]. The mean of the last `window` iterations is not eps above the mean of the `window` before them; False until both are covered. Pure."""
    if not hist or hist[-1][0] - hist[0][0] < 2 * window - 1:
        return False
    end = hist[-1][0]
    new, old = [v for i, v in hist if i > end - window], [v for i, v in hist if end - 2 * window < i <= end - window]
    return bool(new and old) and sum(new) / len(new) < sum(old) / len(old) + eps


class Recent:
    """The learner's win rate against each opponent over its latest `need` games or a little more (whole iterations are dropped from the old end)."""
    def __init__(self, need=NEED):
        self.need, self.d = need, {}

    def add(self, opp, wins, games):
        q = self.d.setdefault(opp, []); q.append((wins, games))
        while sum(g for _, g in q[1:]) >= self.need:
            q.pop(0)

    def rate(self, opp):
        """The win rate, or None before `need` games."""
        q = self.d.get(opp, []); n = sum(g for _, g in q)
        return sum(w for w, _ in q) / n if n >= self.need else None


def main_verdict(it, rates, hist, goal=GOAL, least=MIN):
    """("goal" | "stuck" | None, the value to remember for this iteration). rates: {exploiter: win rate or None}; hist: the values so far, [(iteration, value)]. Pure.
    The value is the mean over all exploiters of min(rate, goal): how much of the goal is reached, so that gains against a net already beaten do not count."""
    if not rates or any(r is None for r in rates.values()):
        return None, None
    v = sum(min(r, goal) for r in rates.values()) / len(rates)
    if it >= least and min(rates.values()) >= goal:
        return "goal", v
    return ("stuck" if it >= least and stuck(hist + [(it, v)], eps=EPS / 2) else None), v


def turn(win, hist):
    """Whose turn it is: "main", "exploiter" or "new" (a new exploiter). win: the current exploiter's win rate against the current main, None without an exploiter; hist: its rates since the side
    that is losing now took over, the current one last. A side that moved the rate by less than GAIN in its last PATIENCE turns is stuck. Pure."""
    if win is None:
        return "new"
    losing = "main" if win >= GOAL else "exploiter"
    if len(hist) > PATIENCE:
        moved = hist[-1] - hist[-1 - PATIENCE]
        if (moved if losing == "exploiter" else -moved) < GAIN:
            return "new"
    return losing


def focus_weights(rates):
    """How a group of exploiters divides its part of the main's games when that follows what they still win (2027-01-01, Cale): by how far each is above GOAL, LITTLE at least. rates: {exploiter: win rate};
    {exploiter: weight}, together 1. Pure."""
    w = {p: max(v - GOAL, LITTLE) for p, v in rates.items()}; whole = sum(w.values())
    return {p: x / whole for p, x in w.items()}


def cast_done(rates, hist):
    """Whether the main has done what it can against a whole cast of exploiters, so that the next cycle begins: none wins more than half, or what they win together beyond half (hist: still_open after
    each of its turns) fell by less than CAST_GAIN in the last PATIENCE turns. Pure."""
    return max(rates) <= GOAL or len(hist) > PATIENCE and hist[-1 - PATIENCE] - hist[-1] < CAST_GAIN


def still_open(rates):
    """What a group of exploiters together still wins beyond half, on top of GOAL: the number to follow while the main trains against several at once (turn()'s hist). rates: their win rates. Pure."""
    return GOAL + sum(max(0.0, r - GOAL) for r in rates)


def resting(rates, before=(), goal=GOAL, rest=REST):
    """The exploiters of a group that are beaten well enough to leave their share of the main's games to the others (2026-12-30, Cale). rates: {exploiter: what it wins now};
    before: those that rested until now, which stay out until they win goal again. Pure."""
    return {p for p, v in rates.items() if v < rest or p in before and v < goal}


def levelled(rates, rule=LEVEL):
    """Whether an exploiter has levelled off (Cale, 2026-12-27). rates: its win rate after each turn of this run; rule: LEVEL or CHAR_LEVEL. Pure."""
    turns, gain, most = rule
    return len(rates) >= most or len(rates) > turns and rates[-1] - rates[-1 - turns] < gain


def char_rule(turn_iters, char_turn_iters=0):
    """CHAR_LEVEL for turns of char_turn_iters iterations (0: turn_iters): the most turns of a run are as many iterations as with turns of turn_iters, 10 of 200 for 4 of 500 (2026-12-30, Cale). Pure."""
    turns, gain, most = CHAR_LEVEL
    return turns, gain, max(most, round(most * turn_iters / (char_turn_iters or turn_iters)))


def exploiter_verdict(it, evals, goal, least=MIN, last=LAST):
    """"goal", "stuck" or None. evals: [(iteration, win rate against the main)], the start's own eval included. Pure."""
    v = [r for _, r in evals[-last:]]
    if it >= least and len(v) == last and sum(v) / last >= goal:
        return "goal"
    return "stuck" if it >= least and stuck(evals) else None
