# Replay fidelity check (`replaycheck <file> [--verbose] [--continue]`)

The client saves each finished match to `%APPDATA%\Yomi2\*.replay`. Copy a replay into
`data/replays/` (git-ignored) and run the check there; never read it in place while the game runs.

## File format

gzip'd UTF-8 text:
- 4 header lines: `gameMode:dateTicks:?:numSteps:...`, player 0 info, player 1 info, and a list of step
  indices. Player info ends with the display name; the built-in AI is `Yomibot (<difficulty>)`.
- Then per step: one line of client commands, followed by a full `YRulesGame.Serialize()` state. Each
  state's log holds only the events since the previous step, so it is read with
  `DeserializeFrom(reader, readUndoStates: true, initialLogEvents: previousLog)`.

The moves themselves are not stored, and player types are not serialized. The check sets
`PlayerType.AI` for a `Yomibot` seat and `Local` otherwise.

## Method

For each recorded step i, the check copies state i and tries candidate transitions until one
produces exactly the serialized state i+1:
1. If the seat to act is the AI: the AI move as the client does it (`Match.AIMoveLikeClient`, below).
2. Each candidate human move: the empty move, every legal move, `timeout`, both seats'
   `GetLegalFor`/`GetChoices` (openers are simultaneous), `autosort`, and hand reorders.
3. The opener "opponent chart" (below), then each candidate.
4. An AI sync without its move, then each candidate.

On a mismatch it prints the closest candidate and a line diff of the serialized state.
`--continue` resyncs on the recorded state and keeps going.

## What the client does that the rules DLL does not

Found in `Assembly-CSharp` (`GameUI`) while getting replays to match:
- **AI sync (`DoAIMove` + `DoUpdate`).** The AI runs on a copy. Before the move is submitted, the
  copy's `AI*` effects for that player **and its RNG state** are written back into the live game.
  `AIO`/`AIS` (opener) and `AIP` (plan) are added if missing. So in real games the AI does advance
  the live RNG.
- **Opener opponent chart (`DoAIMoveForOpenerOppChart`).** While a local P0 chooses an opener
  against an AI P1, the client asks P1's AI on a hypothetical copy (opener phase replaced by
  `SecondOpener`). It writes the resulting `AIO`/`AIS` + `AIP` into the live P1, without an RNG sync.

`Match.AIMoveLikeClient` and `Match.ApplyOpenerOppChartLikeClient` reproduce these.

## First result (2026-12-03, version 3203)

Replay: Cale's offline game, River/Purple (human) vs Lum/Diamond (Hard AI), 109 recorded states.

`replaycheck --continue`: **102 of 108 transitions match exactly** (65 AI moves, 37 human moves).
The first 19 transitions match, including 15 AI moves. 6 transitions do not match:

| Step | Phase / turn | What differs |
|---|---|---|
| 19→20 | Main (12), turn 4, AI | Headless AI plans a Z-pair powerup (`AIWZ1`, `c_powerup`); the client's AI chose `c_exchange`. Not RNG-sensitive (±200 RNG states give the same decision). |
| 27→28 | 24, turn 5, human | Two later serialized lines differ (a flag `1200000` vs `1200100` and a phase line). Likely a move string the candidate list lacks. |
| 40→41 | 25, turn 5, human | Recorded P1 also gains `AIOT2,AIPB1.C0.`: an opener-chart-like AI plan written in a phase the current trigger does not cover. |
| 58→59 | Main (12), turn 8, AI | Same move (`c_ability`), but headless also adds `AIWY1`. |
| 69→70 | 31, turn 8, human | One log line's numbers differ (`thr.dod.00007000010000` vs `thr.dod.00000000000000`). |
| 96→97 | Main (12), turn 12, AI | Both power up, but with different pairs (`AIWZ0,AIETd` vs `AIWT0,AIELd`). |

Three of the six are the AI's main-phase exchange/powerup evaluation (`AIW*` = worst hand pair),
in `YPhase_Main.AICreateMainPhaseExchangeAndPowerupPlan`. Candidate causes not yet ruled out:
state the client holds outside the serialized game, differences in the dumped card data, and
Mono-vs-CoreCLR floating point. The other three look like gaps in the candidate list or the
client-side AI triggers, not rules differences.
