# The look-ahead planner with the nets playing the simulated games

Date: 2026-12-22
Jobs: 0411a-main-planner-by-nets

## Setup
Every legal move of a choice between combats is played on in 16 copies of the game with the unseen cards redrawn, through the next one or two combats, now by the nets of the two seats instead of the built-in AI (YOMI_MAIN_PLANNER=net:combats,repeats,z). The copies are scored with the ledger's prices; the net's own move is replaced only when another is better by two standard errors. Against D round 43, 2,048 games per arm, paired with the net's own choices. Control: the planner picks the move that looks worst.

## Result
| player | own choices | one combat ahead | two combats ahead | worst move (control) |
|---|---|---|---|---|
| D r47 | 0.548 | 0.685 (+0.136) | 0.740 (+0.192) | 0.195 (-0.362) |
| E r25 | 0.398 | 0.577 (+0.180) | 0.594 (+0.197) | |

Standard error of each gain 0.014. The control ran later against its own baseline of 0.557.

## Read
The hypothesis (+0.03 for each net with two combats, and two at least as good as one) held, with gains six times the bar. Two combats beat one by 0.056 for D and 0.017 for E (within noise for E). The control loses heavily, so the scores do measure the moves.

The gain was checked for hidden information, because an earlier version of the planner had leaked the random stream: the opponent's unseen hand and both decks are redrawn, the random state is replaced, and of 2,261 planned decisions in 60 games of the built-in AI all but 24 fell in the main phase, and none while the opponent had a face-down combat card on the table.

Limits: the simulated opponent is the real opponent's own net, which a player would not have, so this is an upper bound against an unknown opponent (job 0412a measures it with the player's own net on both seats). It is a measurement with search at play time, not a stronger net.
