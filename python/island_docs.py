"""What each island is (the dashboard's "About the islands" card, 2026-12-16, Cale).

The facts come from the registry, the island list in data/full/ISLANDS, each island's reader-args file, the char_opps table and the database (rounds run, last
round, last activity), so they stay current. The story of where an island came from is the short text below; when a new island is added to python/registry.py
add its line here (tests/test_island_docs.py fails if one is missing) and give the details in docs/research-log.md.
"""
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STORY = {
    "A": "The original two-population league (folder twopop2; steady and reader populations), joined at round 27. Anchored, with character adapters. Old line, not trained any more.",
    "B": "Second early island, started from the strong self-play net sp6 without the anchor to a steady population, to see whether another start ends elsewhere. Old line, not trained any more.",
    "C": "Third early island, started from the vshard net with the anchor. Old line, not trained any more.",
    "D": "The first fresh-start island (folder fresh), 2026-12-09: a LayerNorm net imitating the Hard AI, then league training (anchored, isolated from the new islands). Character and gem adapters from round 24, a warm learning-rate restart from round 18. Off after round 43, level; on again from round 44 (2026-12-22) with S's opponents (groups with the elite set) and exploiters (from strong nets, reset at 80% or a plateau).",
    "E": "2026-12-10: D's recipe again from a different Hard-imitation net (new seeds), to see whether imitation ends in the same place. Isolated. The strongest island on the cross-play so far.",
    "F": "2026-12-10: zero start. A random LayerNorm net with no Hard imitation, to see whether self-play bootstraps past the Hard AI. Isolated and without the base nets; its pool is its own rounds plus guests. Periodic redo of part of the net.",
    "G": "2026-12-11: fork of E from its round-2 reader main, with fresh seeds, to see whether the same run diverges. It tracked E over its first eight rounds; started again on 2026-12-21 for eight more, because the sealed score showed it still gaining.",
    "H": "2026-12-11: fork of E from its round-4 reader main, same idea as G. Eight rounds, then eight more from 2026-12-21. S started from its round 8, so the two compare E's recipe with S's setup.",
    "I": "2026-12-15: F's start again (random LayerNorm net, new weights) with the character and gem adapters on from round 1, and every current procedure (AlphaStar mix, exploiters that reset, guests, stopping rule). Isolated, without the base nets.",
    "J": "2026-12-15: the first of L's three mains split off as its own island, history included (L's rounds up to 23 are its history). Single population, F-style, with its own main exploiter. L's league exploiters were replaced by the shared exploiters.",
    "K": "2026-12-15: the second of L's three mains split off as its own island (see J).",
    "L": "2026-12-12: AlphaStar-style league with three mains from three random starts in one league, plus main and league exploiters. Retired 2026-12-15, split into the islands J, K and M.",
    "R": "2026-12-19 (Cale): the opponent-pool test. A fork of E's round-25 reader main at the learning-rate floor with P's exploiter scheme, but its league is played by groups (python/elite.py, python/full_stream.py --group-mix): fixed shares for Hard, an elite set of strong nets that play differently from each other (chosen from every island by held-out panel score and move-choice distance on a position bank), exploiter snapshots, the island's own recent nets, and self-play. Eight rounds, in nobody's pool, no shared exploiters; P is the control.",
    "U": "2026-12-24 (Cale): the alternating loop. T's round-8 main continued with T's pool and history, but no stage has a fixed length: exploiters train until one wins 60% of its games or none improves, those that beat the main join the pool, and the main then trains until it wins half against every exploiter it has. T goes on with fixed rounds as the comparison; the two take turns by training iterations (24,000 each) and do not train against each other. Judged by a new exploiter with a fixed amount of training.",
    "V": "2026-12-26 (Cale): is loop U ahead of T because of its opponents? T's round-22 main continued with T's recipe, fixed rounds, pool, history and current exploiter. The one difference: U's shares of opponents, 42% of the games against exploiters (T 15%) and 25% against the elite set (T 44%). T is paused meanwhile. Judged by the sealed score of rounds 4 to 6 against T's rounds 20 to 22, on the sealed nets of other families.",
    "W": "2026-12-26 (Cale): one of three loops of different families that train with each other. N's round-13 main (E's family) continued as an alternating loop like U; its strong opponents are the mains of U and X, and their exploiters are in its pool.",
    "X": "2026-12-26 (Cale): one of three loops of different families that train with each other. F's round-27 main (from random weights) continued as an alternating loop like U; its strong opponents are the mains of U and W, and their exploiters are in its pool.",
    "T": "2026-12-22 (Cale): does an exploiter in the pool every round keep weaknesses from staying open? D's round-48 main continued for 8 rounds with D's recipe, pool, history and current exploiter. The one difference: every round's exploiter joins the pool, however strong it is; on D only at 70%, or at a plateau from 40%. Round n compares with D's round 48+n; judged by a new exploiter with a fixed amount of training against T r8 and D r56. From round 9 (2026-12-24) it goes on unchanged as the comparison for the loop, island U.",
    "S": "2026-12-21 (Cale): can the group pool push past our best nets? H's round-8 main continued at the learning-rate floor with R's group pool. Its main exploiter starts from a strong net and keeps its weights from round to round until its win rate against the main stops improving or reaches 80%; only then does it reset, to the next strong net of the elite set. Snapshots join the pool at 70% and at the end of a run. H's rounds and E's rounds 1 to 4 are its history. Eight rounds, in nobody's pool, no shared exploiters.",
    "P": "2026-12-19 (Cale): the control of an exploiter-scheme A/B. A fork of E's round-25 reader main at the learning-rate floor, E's rounds as its pool, eight rounds, in nobody's pool, no shared exploiters. Keeps the current scheme: chunked random-start main exploiters with the variable rule. Compare Q.",
    "Q": "2026-12-19 (Cale): the other arm of the exploiter-scheme A/B, same start, pool and recipe as P, but a new exploiter every round started from the main it attacks (the scheme A to E used before 12-15). Eight rounds. Tests whether fast-reset exploiters lift the plateau.",
    "N": "2026-12-17 (Cale): the eight-gem island. The game client offers eight gems (Orange and Diamond besides the six base ones) and the other islands never saw those two. N continues E's round-23 main with six new encoder inputs for them (appended after the speed block, so E's weights load with zeros there) and games that draw all eight gems, about a quarter with Orange or Diamond. Its panel plays the six base gems so it compares with the others. E's rounds are its pool. Not in other islands' pools, no shared exploiters.",
    "M": "2026-12-15: the third of L's three mains split off as its own island (see J).",
}


def reader_flags(path):
    """Human description of an island's reader trainer options from its <folder>.reader-args file."""
    try:
        t = open(path, encoding="utf-8").read().split()
    except OSError:
        return {}
    has = lambda f: f in t
    val = lambda f: t[t.index(f) + 1] if f in t and t.index(f) + 1 < len(t) else None
    return dict(
        critic=("no separate oracle critic (baselines from the policy's own value head)" if has("--no-critic") else "separate oracle critic"),
        adapters=(f"character and gem adapters, rank {val('--adapter-rank') or 'default'}" if has("--char-adapters") else "none"),
        dormant=(f"dormant units logged every {val('--dormant-every')} iterations" if has("--dormant-every") else "off"),
        redo=(f"ReDo: dormant hidden units reset every {val('--redo-every')} iterations" if has("--redo-every") else "off"),
        raw=" ".join(t))


def island_docs():
    import registry
    from yomi import db as yomidb
    import charskill
    db = yomidb.connect(); root = yomidb.ROOT
    active = registry.active_islands()
    out = []
    for I, c in registry.ISLANDS.items():
        d = os.path.basename(c["dir"]); fo = os.path.join(root, "data", "full", d + ".reader-args")
        rounds, last_round, t_last = db.execute("SELECT COUNT(DISTINCT round), MAX(round), MAX(t_last) FROM stages WHERE island=? AND role='main' AND status='done'", (I,)).fetchone()
        cap = c.get("maxround")
        if I not in active:
            status = "retired" if I == "L" else "not trained any more"
        elif cap and last_round and last_round >= cap:
            status = f"finished ({cap} rounds)"
        else:
            status = "training"
        seed = c.get("seed")
        start = "none (continues the earlier population)" if not seed else os.path.relpath(seed, os.path.join(root, "data", "full")).replace("\\", "/")
        pool = "its own rounds only" if c.get("nobase") and c.get("isolated") else (("its own rounds, the base nets and the old islands' nets" if I in ("D", "E") else "its own rounds plus the base nets") if c.get("isolated") else "shared with the other old islands plus the base nets")
        inh = c.get("inherit")
        if inh:
            inh = inh if isinstance(inh, list) else [inh]
            pool += "; history inherited from " + ", ".join(os.path.basename(p) + f" r1-{n}" for p, n in inh)
        out.append(dict(island=I, status=status, story=STORY.get(I, ""), start=start, folder=d, rounds=rounds or 0, last_round=last_round,
                        last_activity=t_last, anchored=bool(c.get("anchor")), pool=pool, cap=cap, char_opps=charskill.beta(I, db) or None,
                        reader=reader_flags(fo), share_all=bool(c.get("share_all"))))
    shared = dict(exploiters="Main exploiters (every island): a net trained against the island's current main in chunks, snapshotted into the pool at 70% against it. It keeps its weights while it improves; when it stalls it restarts from a strong net of another island (2026-12-21; before, usually kept or restarted from a random net). Islands P, Q and R are the exceptions, for their comparisons: P and R keep the random starts, Q trains a new exploiter every round, started from its main. Shared exploiters: two nets that train against the latest mains of 2 to 4 islands at once.",
                  panel="Every island is scored on the same panel (Hard AI, sealed mains, other islands' mains); the sealed score, the mean against the sealed mains, is what counts.")
    return dict(islands=out, shared=shared)
