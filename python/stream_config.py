"""full_stream.py's command line: build_parser() has every flag, parse() applies --recipe first.

--recipe NAME takes a named set of defaults from python/registry.py RECIPES (e.g. league, the arms' main-stage
recipe); explicit flags override it. The parsed namespace has no "recipe" key, so a run's config row is the same
whether its flags came from a recipe or were spelled out.
"""
import argparse

import registry
from ppo_update import PRECISIONS


def build_parser():
    ap = argparse.ArgumentParser(epilog="--recipe NAME (" + ", ".join(registry.RECIPES) + "): start from a named set of defaults "
                                 "(python/registry.py RECIPES, e.g. league: the arms' main-stage recipe); explicit flags override it")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--games", type=int, default=1024, help="self-play games per iteration")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--layernorm", action="store_true",
                    help="LayerNorm between each hidden Linear and its ReLU (a fresh net; an --init net that has it is detected). "
                         "Not with --redo-every (ReDo's reset assumes the plain layout)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--sp-every", type=int, default=0, help="shrink and perturb the policy every N iterations (0: off)")
    ap.add_argument("--sp-shrink", type=float, default=0.8, help="shrink and perturb: weight kept")
    ap.add_argument("--sp-noise", type=float, default=0.2, help="shrink and perturb: share of a fresh initialization added")
    ap.add_argument("--redo-every", type=int, default=0, help="ReDo: every N iterations reset the policy's dormant hidden units (0: off)")
    ap.add_argument("--redo-init", choices=["random", "active"], default="random", help="ReDo: random = fresh init, zeroed Adam moments; active = bias set so a reset unit fires on half the positions, Adam second moments at their mean")
    ap.add_argument("--redo-tau", type=float, default=0.025, help="ReDo: dormancy score at or below which a unit is reset")
    ap.add_argument("--redo-max-frac", type=float, default=1.0, help="ReDo: reset at most this share of a layer's units at once, the lowest scores first (LayerNorm nets: the layer's statistics shift a little with every rewired unit)")
    ap.add_argument("--cap-loss", action="store_true", help="a game that ends with no winner (the move cap) is a loss for both seats, return -1 instead of 0 (2026-12-13)")
    ap.add_argument("--dormant-every", type=int, default=0, help="log dormant/dead ReLU units and weight norm every N iterations (0: off)")
    ap.add_argument("--gns", action="store_true", help="measure the gradient noise scale each update (ppo_update.GradNoise; gns_* in the log rows, an extra backward pass on the first epoch)")
    ap.add_argument("--precision", choices=PRECISIONS, default="tf32",
                    help="update math: fp32; tf32 (tensor-core matmuls, fp32 range); bf16 (autocast: matmuls in bfloat16, losses fp32); "
                         "bf16-critic (bf16 for the oracle critic only, which feeds baselines; the policy and magnet stay tf32)")
    ap.add_argument("--no-critic", action="store_true",
                    help="with --oracle-from: no separate oracle critic (baselines and GAE values come from the policy's own value head, "
                         "about 25%% faster); the hidden columns are still recorded for --belief-aux and hidden from the policy")
    ap.add_argument("--adapters-only", action="store_true",
                    help="train only the character adapters (everything else of the policy is frozen); needs --char-adapters or adapter weights in --init")
    ap.add_argument("--adapter-keys", choices=["all", "mine", "pair"], default="all",
                    help="mine: only the adapter slots keyed by my own character learn (opponent-character and gem slots stay at zero), "
                         "so the adapters can change play only for the character this run plays (with YOMI_FORCE_CHAR); "
                         "pair: my character's and the opponent's character's slots learn (a matchup adapter, with YOMI_FORCE_CHAR and YOMI_FORCE_OPP_CHAR), the gem slots stay at zero")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aug-frac", type=float, default=0.0, help="share of the net-vs-net games that start mid-game: the built-in AI plays both seats until a random turn, then the net takes over (hub only); no rows from the prefix, evals are never augmented")
    ap.add_argument("--aug-turns", type=int, default=12, help="the hand-over turn is uniform in 2 .. aug-turns + 1")
    ap.add_argument("--lr-sched", default="", help="START,END,OVER,N0: the rate falls linearly with the global iteration N0 + it from START to END over OVER iterations, then holds (the league's schedule across stages)")
    ap.add_argument("--lr-final", type=float, default=None, help="anneal the learning rate linearly per iteration from --lr to this value (as mini_selfplay.py)")
    ap.add_argument("--ema", type=float, default=0.99,
                    help="decay of an exponential moving average of the weights, updated once per iteration and saved "
                         "as ema.pt beside last.pt (and at every eval); 0 = off. Scored only, never played in training")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--resume", action="store_true", help="keep <out>/state.pt (weights, optimizers, random state) at every eval and continue from it when it is there; for runs outside the run database (python/mac_run.py)")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gae-lambda", type=float, default=1.0,
                    help="below 1: per-move credit by GAE over each player's decisions in a game, bootstrapped from the "
                         "value head at play time (1 = final result minus value, the original update)")
    ap.add_argument("--magnet-every", type=int, default=20, help="refresh the magnet to the current net (0 = never)")
    ap.add_argument("--magnet", default=None, help="fixed magnet checkpoint (implies --magnet-every 0)")
    ap.add_argument("--magnet-best", action="store_true",
                    help="magnet = best checkpoint so far by field score (starts as --init; implies --magnet-every 0)")
    ap.add_argument("--pool-frac", type=float, default=0.0, help="share of games against a past checkpoint")
    ap.add_argument("--feature-limit", type=int, default=0,
                    help="zero every input column from N on for the learner (e.g. 1413: no history, card counts, "
                         "properties or opponent summary), so it cannot track trends; opponents keep their inputs")
    ap.add_argument("--hard-frac", type=float, default=0.0, help="share of games against Hard AI")
    ap.add_argument("--hard-cost", type=float, default=4.0, help="relative cost of a Hard AI game, for sharing workers")
    ap.add_argument("--char-opps", type=float, default=0.0, help="beta: draw league opponents per opponent character by their skill with it (python/charskill.py); 0 = off")
    ap.add_argument("--own-chars", nargs="*", default=[], help="net=character number: against this pool net the learner always plays that character (--group-mix; the loop's single-character exploiters)")
    ap.add_argument("--opp-char", type=int, default=None, help="the opponent always plays this character (its number in the character list; the learner's is dealt as usual), in the --pool-frac games "
                    "and in the evals against the --field nets: a single-character exploiter (Cale, 2026-12-25). Not with leagues, group mixes, self-play or Hard AI games")
    ap.add_argument("--char-blocks", type=int, default=0, help="with --char-opps: draw only this many opponent characters per iteration (0: all of them; every character gets 2 seats x --char-opp-nets groups, which is about 92 worker groups instead of 16 and slowed play 2x to 7x)")
    ap.add_argument("--char-opp-nets", type=int, default=2, help="with --char-opps: opponent nets sharing each character's block of games")
    ap.add_argument("--league-frac", type=float, default=0.0,
                    help="share of games against a league (Hard AI + past checkpoints), opponents weighted by how hard "
                         "they are for the current net, (1 - win rate)^2; replaces --pool-frac/--hard-frac when > 0")
    ap.add_argument("--league-opps", type=int, default=6, help="league opponents sampled per iteration")
    ap.add_argument("--league-uniform", type=float, default=0.0,
                    help="mix this much of a uniform choice into the league weights, so opponents the net already beats "
                         "still get some games (a floor against forgetting); 0 = pure (1 - win rate)^2")
    ap.add_argument("--eval-scale", action="store_true",
                    help="scale each eval matchup's games by 2*(1 - last win rate), clipped to [0.25, 1]: more games "
                         "against opponents near or above 50%%, fewer against ones the net already beats")
    ap.add_argument("--pool", nargs="*", default=[], help="extra checkpoints to seed the opponent pool")
    ap.add_argument("--pool-fixed", action="store_true", help="do not add new checkpoints to the pool (exploiter runs)")
    ap.add_argument("--pool-only", action="store_true", help="the pool is just --pool (not --init); with --pool-frac 1 an exploiter")
    ap.add_argument("--field", nargs="*", default=None,
                    help="grading field besides Hard AI: agent names (aggro, block, ...) and NAME=checkpoint.pt entries; "
                         "best.pt is chosen by the mean win rate over Hard AI plus the field")
    ap.add_argument("--field-games", type=int, default=128, help="games per seat against each field opponent")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0,
                    help="stop once this many evals in a row have not beaten best.pt (0: always run --iters, "
                         "which is then a cap)")
    ap.add_argument("--min-iters", type=int, default=0, help="--patience never stops a run before this iteration")
    ap.add_argument("--stop-main", type=float, default=0, help="the alternating loop (2026-12-24, Cale; python/loop_rule.py): stop once the win rate against every exploiter in the pool (--group-mix's snap group) is at "
                                                                "least this over its latest games, or when it no longer gets closer; --iters is then a cap (0: off)")
    ap.add_argument("--stop-exploiter", type=float, default=0, help="the same for an exploiter: stop once its win rate against the first --field net is at least this over the last evals, or when it no longer rises (0: off)")
    ap.add_argument("--group-own", nargs="*", default=[], help="with --group-mix: folders whose nets count as recent like this island's own (island T: D's, whose history it continues)")
    ap.add_argument("--group-exploiters", action="store_true", help="with --group-mix: every exploiter net counts as snap, not only files named snapshot.pt (H's and E's old per-round exploiters are last.pt; island S)")
    ap.add_argument("--eval-games", type=int, default=512, help="games vs Hard AI per seat")
    ap.add_argument("--init", default=None)
    ap.add_argument("--init-seed", type=int, default=None, help="seed of the random initial weights of a net without --init (default: --seed). --seed also sets the games' seeds, which the hub holds below 2^31 (seed < 21)")
    ap.add_argument("--seed", type=int, default=0, help="move sampling, opponent choice and deals (each seed its own deal "
                    "sequence; at most 20)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pause", action="store_true", help="keep training while a game is running on this PC")
    ap.add_argument("--pause-procs", nargs="*", default=[], help="extra exe names that pause training (besides Steam games)")
    ap.add_argument("--group-mix", default="", help="2026-12-19 (Cale): the league by groups instead of one weighted list: shares of the games for hard, elite (the nets in --elite-list), snap (exploiter "
                                                   "snapshots), recent (every other pool net: the island's own mains and this stage's checkpoints) and self (net against itself), e.g. "
                                                   "hard=0.15,elite=0.4,snap=0.15,recent=0.15,self=0.15 (they should add up to 1); each group's share is split over its --group-picks nets, drawn by "
                                                   "(1 - win rate)^2 with --league-uniform mixed in; replaces --league-frac/--hard-frac")
    ap.add_argument("--group-picks", default="elite=4,snap=2,recent=3", help="with --group-mix: how many nets each group plays per iteration")
    ap.add_argument("--elite-list", default="", help="with --group-mix: python/elite.py's JSON file (its members are the elite group)")
    ap.add_argument("--league-weights", default="",
                    help="JSON {checkpoint or \"builtin\": weight}: fixed league opponent weights instead of the "
                         "(1 - win rate)^2 rule (opponents left out get ~0)")
    ap.add_argument("--belief-aux", type=float, default=0,
                    help="with --oracle-from: weight of an auxiliary loss, a head on the policy's hidden layer guessing "
                         "the opponent's hidden hand at openers (saved beside each checkpoint as .belief.bin)")
    ap.add_argument("--cf-aux", default="", help="heads on counterfactual rollout outcomes (python/cf_aux.py): 'main' or 'main,combo'")
    ap.add_argument("--cf-data", default="", help="--cf-aux: comma-separated data files (selfplay-serve --cf-data output, concatenated)")
    ap.add_argument("--cf-weight", type=float, default=0.5, help="--cf-aux: weight of the heads' loss")
    ap.add_argument("--cf-distill", type=float, default=0, help="--cf-aux: also pull the policy at the branched decisions toward softmax(score / tau) over the measured options, this weight (0 = off)")
    ap.add_argument("--widen-to", type=int, default=0,
                    help="widen a LayerNorm --init net to this many units per layer, computing the same function at the start "
                         "(nets.widen_ln: the new units are a LayerNorm group of their own with zero outgoing weights); --hidden is then ignored")
    ap.add_argument("--adapter-rank", default="16,4",
                    help="--char-adapters: rank per character key and per gem key, 'RC,RG' (an --init that has adapters keeps its own)")
    ap.add_argument("--adapter-first", type=int, default=1,
                    help="--char-adapters: first adapted hidden layer (adapters on layers FIRST..layers-1; default 1; an --init that has adapters keeps its own)")
    ap.add_argument("--char-adapters", action="store_true",
                    help="add character and gem adapters (python/char_adapter.py), zero-initialized, to the --init net")
    ap.add_argument("--adapter-gem-rank", type=int, default=None,
                    help="with --char-adapters: slots per gem key (0: no gem slots); overrides the RG of --adapter-rank 'RC,RG' (so --adapter-rank 256 --adapter-gem-rank 0 works too)")
    ap.add_argument("--act-head", action="store_true",
                    help="add the move-feature head (python/act_head.py), zero-initialized, to the --init net")
    ap.add_argument("--oracle-from", type=int, default=0,
                    help="oracle critic (needs YOMI_ORACLE=1): features from this column on are hidden information; "
                         "the policy never sees them, a separate critic network does and gives the GAE values")
    ap.add_argument("--hub", action="store_true",
                    help="play through selfplay-hub (python/hub.py): the networks run on the GPU inside the C# "
                         "process, the same games and seeds with far less waiting per decision")
    return ap


def parse(argv=None):
    """The run's namespace: --recipe's defaults (if given) under the explicit flags."""
    ap = build_parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--recipe", choices=list(registry.RECIPES))
    r, rest = pre.parse_known_args(argv)
    if r.recipe:
        ap.set_defaults(**registry.RECIPES[r.recipe])
    return ap.parse_args(rest)
