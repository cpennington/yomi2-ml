"""Which games an iteration of training plays: against whom, from which seat, how many, on which workers.

A plan is a list of GameGroups that together have about --games games. Three ways to fill it, by flag:

  pool_games     --pool-frac, --hard-frac: random pool nets and the Hard AI, the rest self-play
  league_games   --league-frac: opponents drawn from one list (the pool and the Hard AI), harder ones more often
  mixed_games    --group-mix: fixed shares for elite nets, exploiter snapshots, recent own nets and the Hard AI

assign_workers() then shares the worker processes among the groups. Everything random comes from the trainer's rng, so
a seeded run draws the same opponents: keep the order of the draws when changing this file.
"""
import os
from typing import NamedTuple, Optional

import numpy as np

NET_COST = 1.3   # a game against another net, in worker CPU, relative to self-play (1); --hard-cost is the Hard AI's
SELF_PLAY, PAST_NET, HARD_AI = "net vs net", "net vs past net", "net vs hard"   # game labels, as logged


class GameGroup(NamedTuple):
    """Games of one kind: the learner in one seat (None: in both, i.e. self-play) against one opponent."""
    agent0: str             # "net" or "builtin" (the Hard AI)
    agent1: str
    learner_seat: Optional[int]
    games: int
    opponent: Optional[str]   # the other net's checkpoint
    label: str
    cost: float             # relative cost of a game, for sharing workers
    options: str = ""       # engine options that fix a seat's character or gem ("--c1 5 --g1 2")


def self_play(games):
    return GameGroup("net", "net", None, games, None, SELF_PLAY, 1.0)


def against_net(path, seat, games, options=""):
    return GameGroup("net", "net", seat, games, path, PAST_NET, NET_COST, options)


def against_hard(seat, games, cost, options=""):
    agents = ("net", "builtin") if seat == 0 else ("builtin", "net")
    return GameGroup(*agents, seat, games, None, HARD_AI, cost, options)


def against(opponent, seat, games, hard_cost, options=""):
    """opponent: a checkpoint or "builtin"."""
    if opponent == "builtin":
        return against_hard(seat, games, hard_cost, options)
    return against_net(opponent, seat, games, options)


def hard_games(games, cost):
    """The Hard AI from both seats, games in all (none for 0)."""
    return [against_hard(seat, games // 2, cost) for seat in (0, 1)] if games else []


def character_option(seat, char):
    """The engine option that gives a seat its character ("" for None: dealt as usual)."""
    return "" if char is None else f"--c{seat} {char}"


def even(x):
    """x rounded down to an even number of games, so both seats get the same."""
    return int(x) // 2 * 2


def net_key(path):
    """A checkpoint's path in the form the trainer compares paths in ("builtin" stays)."""
    return path if path == "builtin" else os.path.normcase(os.path.abspath(path))


# --- drawing opponents ----------------------------------------------------------------------------------------

def difficulty(opponents, win_rate):
    """(1 - the learner's win rate)^2 per opponent, with a small floor; 0.5 where it is not known yet."""
    return np.array([(1 - win_rate.get(o, 0.5)) ** 2 + 0.01 for o in opponents])


def draw_weights(raw, uniform):
    """Raw weights as probabilities, with `uniform` of a uniform choice mixed in (--league-uniform)."""
    w = raw / raw.sum()
    return (1 - uniform) * w + uniform / len(w) if uniform > 0 else w


def draw(weights, picks, games, rng):
    """[(opponent index, its games)]: `picks` different opponents, sharing the games by weight (even, at least 2 each)."""
    drawn = rng.choice(len(weights), size=min(picks, len(weights)), replace=False, p=weights)
    share = weights[drawn] / weights[drawn].sum()
    per_opponent = np.maximum(2, (share * games / 2).round().astype(int) * 2)
    return [(int(i), int(n)) for i, n in zip(drawn, per_opponent)]


def slots(weights, n, rng):
    """{index: how many of n equal slots it gets}, drawn so that each gets weight * n slots on average and never more than one away from that (systematic sampling in a random order)."""
    order = rng.permutation(len(weights)); w = np.asarray(weights, float)[order]; edges = np.cumsum(w / w.sum()) * n; edges[-1] = n
    hit = np.searchsorted(edges, rng.random() + np.arange(n), side="right")
    return {int(order[k]): int(c) for k, c in zip(*np.unique(hit, return_counts=True))}


# --- the three plans ------------------------------------------------------------------------------------------

def pool_games(a, pool, rng):
    """--pool-frac of the games against a pool net drawn per seat, --hard-frac against the Hard AI, the rest self-play."""
    n_pool = even(a.games * a.pool_frac) if pool else 0
    n_hard = even(a.games * a.hard_frac)
    groups = [self_play(a.games - n_pool - n_hard)]
    for seat in (0, 1):
        if n_pool:
            groups.append(against_net(pool[rng.integers(len(pool))], seat, n_pool // 2, character_option(1 - seat, a.opp_char)))
        if n_hard:
            groups.append(against_hard(seat, n_hard // 2, a.hard_cost))
    return groups


def league(pool):
    """The league's opponents: the Hard AI and every pool net once."""
    return ["builtin", *dict.fromkeys(pool)]


def league_games(a, opponents, win_rate, rng, fixed_weights=None, skill=None):
    """--league-frac of the games against --league-opps opponents, drawn by difficulty or by fixed_weights
    (--league-weights: {net_key: weight}, e.g. the population's Nash mixture), --hard-frac on top against the Hard AI,
    the rest self-play. With skill (charskill.Skill, --char-opps) the league games come in blocks per opponent
    character instead, opponents drawn by their skill with it (2026-12-15)."""
    if fixed_weights is not None:
        raw = np.array([fixed_weights.get(net_key(o), 0.0) for o in opponents]) + 1e-3
    else:
        raw = difficulty(opponents, win_rate)
    weights = draw_weights(raw, a.league_uniform)
    n_league, n_hard = even(a.games * a.league_frac), even(a.games * a.hard_frac)
    drawn = draw(weights, a.league_opps, n_league, rng)   # drawn with skill too, so the rng goes on the same either way
    if skill:
        import charskill
        blocks = charskill.blocks(opponents, weights, skill, a.char_opps, n_league, a.char_opp_nets, rng, skill.chars, skill.gems, a.char_blocks)
        groups = [against(opponents[i], seat, n, a.hard_cost, f"--c{1 - seat} {char} --g{1 - seat} {gem}") for seat, char, gem, n, i in blocks]
    else:
        groups = [against(opponents[i], seat, n // 2, a.hard_cost) for i, n in drawn for seat in (0, 1)]
    n_self = max(0, a.games - sum(g.games for g in groups) - n_hard)
    return [self_play(n_self), *hard_games(n_hard, a.hard_cost), *groups]


def shares(spec, number=float):
    """"hard=0.15,elite=0.4" as a dict."""
    return {name: number(value) for name, value in (item.split("=") for item in spec.split(","))}


def mixed_games(a, pool, group_of, win_rate, rng, own_chars, focus={}):
    """--group-mix (2026-12-19, Cale): each group of opponents has a fixed share of the games, so the number of
    near-identical entries (this stage's checkpoints) no longer sets the share of the old strong nets. Within a group
    --group-picks nets are drawn by difficulty. A group without nets leaves its games to self-play.
    group_of(path): "elite", "snap", "recent" or None. own_chars: {net_key: the learner's character against it}.
    focus: {net_key: weight}: these nets share --focus-share of the games by weight, at least two games each; the groups divide the rest (2026-12-28, Cale; weights 2027-01-01).
    --focus-slots N: not all of them each iteration, but N equal slots dealt by weight, so each gets its part on average: every net in play costs time (22 at once made an iteration half as long again)."""
    mix, picks = shares(a.group_mix), shares(a.group_picks, int)
    total = sum(mix.values())
    mix = {name: share / total for name, share in mix.items()}
    groups, focused = [], [o for o in dict.fromkeys(pool) if net_key(o) in focus]
    if focused:
        mix = {name: share * (1 - a.focus_share) for name, share in mix.items()}
        whole = sum(focus[net_key(o)] for o in focused)
        n = getattr(a, "focus_slots", 0); each = a.games * a.focus_share
        part = {focused[i]: max(2, even(each * k / n)) for i, k in slots([focus[net_key(o)] for o in focused], n, rng).items()} if 0 < n < len(focused) else {o: max(2, even(each * focus[net_key(o)] / whole)) for o in focused}
        groups = [against_net(o, seat, part[o] // 2, character_option(seat, own_chars.get(net_key(o)))) for o in part for seat in (0, 1)]
    n_hard = even(a.games * mix.get("hard", 0))
    for name in ("elite", "snap", "recent"):
        members = [o for o in dict.fromkeys(pool) if group_of(o) == name and o not in focused]
        n_group = even(a.games * mix.get(name, 0))
        if not members or n_group < 2:
            continue
        weights = draw_weights(difficulty(members, win_rate), a.league_uniform)
        for i, n in draw(weights, picks.get(name, 3), n_group, rng):
            char = own_chars.get(net_key(members[i]))
            groups += [against_net(members[i], seat, n // 2, character_option(seat, char)) for seat in (0, 1)]
    n_self = max(0, a.games - sum(g.games for g in groups) - n_hard)
    return [self_play(n_self), *groups, *hard_games(n_hard, a.hard_cost)]


# --- workers --------------------------------------------------------------------------------------------------

def assign_workers(groups, workers, first_seed):
    """Shares the worker processes among the groups by expected work, at least one each. Returns hub specs
    [(agent0, agent1, games, first game seed)] and the group index of each; game seeds run on from first_seed."""
    from hub_eval import split
    jobs, seed = [], first_seed
    for g in groups:
        jobs.append((g.agent0, g.agent1, g.games, seed, g.cost))
        seed += g.games
    return split(jobs, workers)
