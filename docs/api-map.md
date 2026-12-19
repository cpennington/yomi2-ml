# Yomi 2 rules engine: API map

Source: `YomiRulesAssembly.dll` (netstandard2.1, ~180 types, ~39k decompiled lines) plus the
match-driving parts of `Assembly-CSharp.dll`, from the Steam build (Unity 6000.3.10f1, Mono).
Decompiled with ilspycmd 8.2 into `decompiled/` (git-ignored). Everything below is a summary in
my own words; signatures are abbreviated. All types are in the global namespace unless noted.

Referenced assemblies of the rules DLL: `netstandard`, `UnityEngine.CoreModule`,
`LumenWorks.Framework.IO` (CSV), `SerializableDictionaryAssembly`, `GenericUtilAssembly`
(string/list helpers: `StartsWithRemainder`, `TryParseInt`, `Util.Shuffle`, ...), `PcgRandom`.

---

## 1. Game state

### `YRulesGame` (YRulesGame.cs, ~7.8k lines) — the whole match
The single mutable root object. Notable instance fields:

| Field | Meaning |
|---|---|
| `List<YPlayer> players` | always 2 |
| `List<YPhase> phaseStack` | state machine; **top (`Last()`) is the current phase** |
| `int activePlayerIdx` | whose turn (main phase owner) |
| `int turnNumber` | starts at 1 |
| `int comboContinuer`, `List<ComboHit> comboHits` | in-progress combo |
| `gemStormActiveTurns / ActivePlayerIdx / ActiveColor` | gem storm status |
| `Ruleset ruleset`, `TimerSetting timer`, `bool hasLimitedPauses` | match options |
| `PcgRandom randomGen` | **the only game RNG** (shuffles, random picks, random AI) |
| `int noiseSeed` | seed for AI noise (drawn from `randomGen` at init) |
| `List<YRulesGame> undoStates` | combo undo snapshots |
| `string curMove`, `int curMovePlayerIdx` | move being processed / AI output |
| `StringBuilder commandsToClient` | UI command stream produced by a move |
| `bool isHypothetical` | set on AI look-ahead copies; suppresses events/log |
| `List<LogEvent> log` | structured match log |
| `cachedLegalCards[2]`, `cachedMainPhaseLegalFor{Exchange,Ability,Powerup,Extra}[2]`, `cachedTargetCards[2]`, ... | per-player legality caches |
| `TutorialPart tutorialPart`, `TutorialState tutorialState` | tutorial only; null/default otherwise |

Statics (process-wide, set once): `characterInfos`, `GameVersionNum`, outspeed/blocks/dodges
lookup tables for the AI, `validCharactersForRandomSelect`, `OnLog`/`OnLogAI` callbacks
(`allowLog`, `allowAILog` flags).

Events (UI/achievement hooks, not needed headless): `External_OnDealDamage`, `External_OnPerfect`,
`External_OnLostToDeathstrike`, `External_OnQuestEvent`, `External_OnTrophyEvent`.

### `YPlayer` (YPlayer.cs)
`playerIdx`, `type` (`PlayerType` Local/AI/Remote), `ai_level` (`AIDifficulty`), `character`,
`gemColor`, `abilityCharacter`, `extraGemColor`, `life`, `superMeter`, `isKnockedDown`,
`hasTheEdgeForCombats`, `usedGemStorm`, `reshuffledDeckTimes`, damage-this-turn counters,
`timerRemainingMs`, `wins`.
- `List<List<CardInstance>> zones` with accessors `Hand`=0, `Table`=1, `Deck`=2, `Discard`=3,
  `Ongoing`=4, `DestroyedCards`=7, `ItemCards`=8, `RiverStanceCards`=9, `ShenanigansCards`=10
  (enum `CardZone`).
- `List<string> effects` / `combatEffects`: a lot of persistent state lives in **short string
  tags** (e.g. `"LR"` long range, `"PO.."` poison, `"JA"` jail, `"MC1"` Mistress Command,
  `"AIO.."` AI opener plan, `"op.."` opener, `"&.."` combo card). ~150 constants at the top of
  YPlayer.cs. Any feature encoder must parse these.
- `revealedHandCards` — cards of this hand known to the opponent (relevant for information sets).
- `ResetWithCharacter(...)` builds the deck from `CardData.amountInDeck`.

### Cards
- `CardData` — static definition: `rank` (`Rank` enum), `fromCharacter`/`fromGemColor`, `type`
  (`CardType`: Attack/Throw/Block/Dodge/...), `speed`, `damage`, `blockDamage`,
  `projectileLevel`, `maxPumps`, `pumpDamage`, `comboPoints`, `comboProperty`, `superMeterCost`,
  `isKdOnHit`, `isUnsafeOnBlock`, `isExchangeable`, `amountInDeck`, ...
- `CardInstance` — `data` + `suit` (int). Text id is `RankSuit()` = rank char + suit digit
  (e.g. `"A2"`); this is what moves refer to.
- `CardMod` / `cachedCardMods` — derived per-turn modifiers (damage/speed changes) for display.

## 2. Creating a match

One-time global init (order used by `Yomi2` bootstrap in Assembly-CSharp):
1. `CardData.InitCardDefinitions(TextAsset csv, LanguageLanguageDataDictionary langs)` — there is
   also an overload taking a **`MemoryStream`**, which avoids `TextAsset` entirely.
2. `YRulesGame.GlobalInit(CharacterInfo[] infos, int gameVersionNum, BuildType)` — stores the
   character table and calls `YAIParameters.Init()`, `YPhase.Init()` (phase id → type registry),
   `GlobalInit_AI()` (precomputes outspeed tables from `CardData.definitions`).

Per match:
```
var g = new YRulesGame();
g.InitGame(p0Char, p0Gem, p0AbilityChar, p0ExtraGem,
           p1Char, p1Gem, p1AbilityChar, p1ExtraGem,
           PlayerType p0Type, PlayerType p1Type, AIDifficulty p1AiLevel,
           bool resetPlayerWins, Ruleset ruleset,
           AIDifficulty p0AiLevel = Hard, int andForceFirstPlayerIdx = -1,
           TutorialPart = null, CombatRevealRule[] = null, ..., 
           int randomSeedNum = 0, TimerSetting timer = Off, bool hasLimitedPauses = false);
g.HandleMove("", 0, false, out _);   // kicks the phase stack into the first decision point
```
- "Decks" are not configurable: each character's deck is fixed by the CSV (`amountInDeck`), plus
  gem cards for the chosen gem. Ability character / extra gem are ruleset variants
  (`YCharacter.None` / `YGemColor.None` for normal play).
- Initial phase is `YPhase_GameStart` (or `YPhase_PreGameStart` if a player is Remote).
- `Rematch()` re-inits with the same setup.
- `Ruleset` enum: `Normal` plus event-hall variants (`ExtraGem`, `YomiCounter`, `DarkPact`, ...).
- `YCharacter`: 23 playable (Grave … River, plus DragonMidori form). `YGemColor`: Red, Green,
  Blue, Black, White, Purple, Orange, Diamond.

## 3. Turn / phase loop and move submission

`YPhase` (abstract, YPhase.cs) — ~75 subclasses `YPhase_*`, each with a 2-char `Id()`.
Core flow: `TurnStart(First)` → `Main` (draw/exchange/powerup/ability/gem storm/etc.) →
`Opener` → `SecondOpener` → `CombatReveal` → `ContinueCombo` / `Pumper_Or_Followup` →
`CombatEnd` → `TurnEnd` / `TurnEnd_PassPoint` → … → `GameOver`. Card-specific sub-phases
(`YPhase_Jail`, `YPhase_Future_Sight`, …) get pushed on top and popped when resolved.

Key virtuals on `YPhase`: `Run(game)`, `GetPlayerIndexToMove(game)`, `GetChoices(game, p)`,
`GetLegalFor(game, p)`, `GetTargetCardsFor(game, p)`, `GetMainPhaseLegalFor*(game, p)`,
`AIMove(game, p)`, `AIMoveCommand(game)` (`"play"` or `"click"`), `Clone()`, `isEqual()`,
`Serialize()`, static `CreateFrom(string, game)`.

**Move entry point:**
```
string YRulesGame.HandleMove(string move, int fromPlayerIdx, bool usingMouse,
                             out List<YRulesGame> restoredFromUndoStates,
                             bool testConsistency = false, int newTimerRemainingMs = -1)
```
- Sets `curMove`, then repeatedly runs `phaseStack.Last().Run(this)` until the top phase stops
  changing (cap 500 iterations) — i.e. it auto-advances through non-decision phases.
- Returns the `commandsToClient` string (`|newphase ..|desc ..|toMovePlayerIdx ..|...`), which is
  only UI telemetry; the authoritative state is the object itself.
- Calls `CheckGameOver()` after each phase run.
- `testConsistency: true` does a serialize→deserialize→serialize round-trip check every step.

**Move strings** (what a phase's `Run` parses from `curMove`):
- `"play XY"` / `"click XY"` — choose card with RankSuit `XY` (prefix from `AIMoveCommand`).
- `"c_<choice>"` — buttons from `GetChoices`: `c_done`, `c_confirm`, `c_cancel`, `c_undo`,
  `c_exchange`, `c_powerup`, `c_ability`, `c_gem_storm`, `c_super_1/2`, `c_gain_2_meter`,
  `c_toggle_top/bottom`, `c_rematch`, character-specific (`c_two_truths`, `c_cog_engine`, ...).
- System: `timeout`, `forfeit`, `forfeit_timeout`, `pause`/`resume`, `hand XY i` (reorder hand),
  `autosort 0|1`, optional prefixes `m0|`/`m1|`/`t <ms>|`.
- Whose turn: `GetPlayerIndexToMove()`; under Mistress Command the opponent controls the move
  (`IsControlledByOpponentMistressCommand(p)` → submit as `1-p`).

## 4. Legal-move generation

No single "list all legal moves" function. A full action set for player `p` is the union of:
- `phaseStack.Last().GetLegalFor(game, p)` — playable cards (→ `play/click XY`)
- `GetTargetCardsFor(game, p)` — target cards in fetch/select phases (→ `click XY`)
- `GetChoices(game, p)` — button choices (`c_*`)
- in Main phase: `GetMainPhaseLegalForExchange / ForAbility / ForPowerup / ForExtra`
`UpdateCachedLegalCards()` fills the `cached*` lists for both players. Opener validity:
`IsValidOpener(p, card, ...)`. The base `YPhase.AIMove` (random-legal fallback) shows exactly
this union: legal cards → target cards → choices minus cancel/undo.

## 5. Combat resolution entry points
- `YPhase_CombatReveal` (~1.9k lines) — opener comparison (speed, attack/throw/block/dodge
  triangle, gem modifiers), uses `GetAdjustedSpeedForMove`, `GetAdjustedDamageForMove`,
  `GetUnblockableReason`, `OnAttackBlocked`.
- `HitWithMove(card, attackerIdx, ...)` — applies one hit (damage, meter, KD, edge).
- `YPhase_ContinueCombo` / `YPhase_Pumper_Or_Followup` — combo extension; `ComboStarted`,
  `ComboCardPlayed`, `ComboFinished`; `SaveComboStateForUndo` / `RestoreFromLastUndoState`.
- `EndOfCombat()` (~1.1k lines), `EndOfTurn()`, `TakeDamage`, `GainLife`, `GainMeter`,
  `SpendMeter`, `Knockdown`, `GainTheEdge`, `DrawCard(s)`, `MoveCard`, `CheckRefillDeck`.
- `CheckGameOver(...)` / `DetermineWinner()` → `GetWinnerPlayerIdx()`.

## 6. Serialization and cloning
- `string Serialize(int logStartIdx = 0)` — compact line-based text: header digits (active
  player, gem storm, combo continuer, turn, **GameVersionNum**, tutorial progress, ruleset, timer),
  `noiseSeed,rngState`, each player, combo hits, phase stack (count + one line each), log events,
  undo states (recursive).
- `int DeserializeFrom(string)` / `(string[] lines, bool readUndoStates, ...)` / `(StreamReader, ...)`.
  Phases are rebuilt via `YPhase.CreateFrom` (needs `YPhase.Init()` → `GlobalInit`).
- **RNG state is serialized**, so a deserialized state continues deterministically.
- `Clone()` / copy ctor `new YRulesGame(other, includingUndo, doUpdateCachedLegalCards, isHypothetical)`
  / `SetFrom(other, ...)` — deep copy incl. phase stack and RNG state; log is skipped for
  hypothetical copies. `SameAs(other)` compares core state.
- Replays (Assembly-CSharp `ReplayHeader.WriteReplayToFile`): `*.replay` files in the save folder,
  GZip'd UTF-8 text, header + a list of `GameAndCommands` (full serialized state + command string
  per step). Readable with the same `DeserializeFrom(StreamReader, ...)` — a ready-made source of
  human-game trajectories.

## 7. RNG seeding
- `Pcg.PcgRandom : System.Random`, wrapping `Pcg32Single` (64-bit LCG state, XSH-RS output).
  `new PcgRandom()` seeds from `Guid.NewGuid().GetHashCode()`; `new PcgRandom(int seed)` is
  deterministic. State is the public field `randomGen._rng._state` (ulong).
- `InitGame(..., randomSeedNum)`: non-zero → `new PcgRandom(seed)`; 0 → keeps the existing
  (GUID-seeded) generator. Then `noiseSeed = randomGen.Next()`.
- Used for: deck shuffles (`Util.Shuffle(deck, randomGen)` in GameStart / reshuffle), random
  first player, random items, and the **base random-legal AI** (`YPhase.AIMove`).
- AI noise in `YPhase_Opener` uses `new System.Random(noiseSeed + turnNumber)` — still
  deterministic given the state (and .NET Core keeps the legacy seeded algorithm, so it should
  match Mono; verify).
- Caveat: `AIMove` draws from the shared `randomGen`, so calling the AI on the live game advances
  the game RNG. The real client runs the AI on a **clone** (`GameUI.DoAIMove`), but then (`DoUpdate`)
  copies the clone's `AI*` plan effects for that player **and its RNG state** back into the live game
  before submitting the move. So in real games the AI does advance the live RNG. `Match.AIMove` (copy,
  no sync) is still deterministic; `Match.AIMoveLikeClient` reproduces the client exactly (see
  `docs/replay-check.md`).
- Only other nondeterminism: `timeStarted = DateTime.Now` (cosmetic).

## 8. Built-in AI
- `string YRulesGame.AIMove(int playerIdx)` → `phaseStack.Last().AIMove(this, p)`; result is
  a move string in `curMove`, to feed to `HandleMove`. Returns `""` if that player has nothing
  to do.
- Phase overrides contain the real heuristics: `YPhase_Opener` (~2.7k lines: opponent-intent
  model, "yomi layers", outspeed tables), `YPhase_SecondOpener`, `YPhase_Main` (draw / exchange /
  powerup / ability / gem storm planning), `YPhase_ContinueCombo` (combo search), plus
  card-specific phases. Phases without an override fall back to uniform-random legal choice.
- Value functions on `YRulesGame`: `AIValueOfKeepingCard`, `AIValueOfDrawingCard`,
  `AIValueOfGainingSuperMeter`, `AIScoreForOpenerHit`, `AIPenaltyForLosingLife`,
  `AIPredictedTurnsToWin`, ... (useful baseline features / reward shaping).
- AI plans are cached as player effects (`AIO`, `AIP`, `AIE`, ...) between steps.
- `AIDifficulty`: Easy(0), EasyNoise(1), EasyNormal(2), Normal(3), NormalHard(4), Hard(5),
  Unfair(6), HardRef(7), PracticeDummy(8), AlectoCheat(9). Levels map via `ToAiLevelInt()` to
  `YAIParameters` (hard-coded param vectors for levels 1–8: noise, fear_factor,
  first/second/third-level yomi, base opponent attack/throw/block/dodge priors,
  turns_remaining_importance, draw_value_mult, powerup_threshold, char_specific).
  `Easy` has special-cased dumb branches; `AlectoCheat` explicitly peeks at hidden info.
  I have not yet audited whether `Hard` reads hidden information elsewhere.
- Reference harness already in the game: `RulesTest` (Assembly-CSharp) — `AIPlayGame` runs
  AI-vs-AI: `InitGame(... PlayerType.AI, PlayerType.AI ..., seed)`, `HandleMove("")`, then loop
  `p = GetPlayerIndexToMove(); if MC → 1-p; m = AIMove(p); if m=="" break; HandleMove(m, p)`.

## 9. Where definitions come from
- **Card stats: a CSV** (`MainConfig.cardDataFile`, a `TextAsset`) parsed by LumenWorks
  `CsvReader` in `CardData.InitCardDefinitions` into `CardData.definitions[YCharacter][Rank]` and
  `definitionsGemCards[YGemColor][Rank]`. Also takes the language dictionary (only for localized
  card names/texts).
- **Character table: `CharacterInfo[]`** — a `[Serializable]` plain class serialized inside the
  `MainConfig` ScriptableObject asset (max life, combo points, availability, portraits as `Sprite`,
  colors). Not in the CSV.
- **AI params**: hard-coded in `YAIParameters.Init()`.
- Tutorials: `TutorialData`/`TutorialAction`/`TutorialCondition` ScriptableObjects (ignore).
- So headless use needs two things dumped once from the game's assets: the card CSV TextAsset
  and the `CharacterInfo[]` values (from MainConfig, in `resources.assets`/`sharedassets*` or an
  Addressables bundle — location not yet confirmed). Easiest: a one-time BepInEx/console dump
  of `Yomi2.config.cardDataFile.bytes` and `Yomi2.config.characterInfos` to `dumps/`
  (git-ignored), or an asset extractor.

## 10. UnityEngine APIs used by the rules assembly
Complete list from the decompiled source:
- `Mathf.Min`, `Max`, `Pow`, `Sqrt`, `RoundToInt`, `FloorToInt`, `Atan` — pure managed wrappers
  over `System.Math`; work outside Unity.
- `Debug.LogError` / `Debug.LogWarning` — ~12 call sites, **error paths only** (bad deserialize,
  consistency check, phase sanity). Uses Unity native logger → would fault outside Unity.
- `TextAsset` — one overload of `InitCardDefinitions` (avoidable via the `MemoryStream` overload).
- `ScriptableObject` base class — `DictLanguageLanguageData`, `TutorialData`, `TutorialAction*`,
  `TutorialCondition*` (only constructed by Unity asset loading; unused headless).
- `PropertyAttribute`, `CreateAssetMenu`, `[Serializable]` — attributes only.
- `Sprite`, `Color` — fields on `CharacterInfo` (data only; can be null/default).
- `GenericUtilAssembly` (also references UnityEngine: Vector/Color/UI extension helpers, `Interp`),
  but the methods the rules call are string/collection/shuffle helpers.
No `MonoBehaviour`, `Time`, `Application`, `Resources`, `PlayerPrefs`, coroutines, threads or
file IO inside the rules assembly.

## 11. Assembly-CSharp: who owns the live game (BepInEx hook points)
- `Yomi2` (static) — bootstrap: `config` (`MainConfig` SO), `CardData.InitCardDefinitions(...)`,
  `YRulesGame.GlobalInit(config.characterInfos, versionNum, buildType)`; `gameMode`.
- `GameUI : MonoBehaviour` (singleton `GameUI.Instance`) — owns the live
  `public YRulesGame rulesGame`. Key methods:
  `PlayMove(string move, int playerIdx, bool fromLocalUserMove)` (wraps `HandleMove`, records
  replay steps), `DoAIMove()` (runs `AIMove` on a clone inside `Task.Run`), `InitGame`-calling
  setup at ~line 2537, `SaveReplay` / `LoadReplayFromFile`. Patch `PlayMove` (prefix/postfix) to
  log every (state, move) pair from live games.
- `MainConfig : ScriptableObject` — `cardDataFile`, `characterInfos`, `versionFile`.
- `AsyncManager`, `MatchmakingManager`, `YServerConnection`, `Career` — online/async/career
  modes; also construct/deserialize `YRulesGame`.
- `ReplayManager` / `ReplayHeader` / `GameAndCommands` — replay files (see §6).
- `RulesTest : MonoBehaviour` — developer AI-vs-AI and matchup harness (`AIPlayGame`,
  `PrintMatchups`); a template for our own runner.

---

## Assessment: can the rules run headless outside Unity?

**Yes, very likely, with little work.** The rules assembly is a clean, Unity-free state machine:
string moves in, mutable state + string commands out, deterministic given a seed, with its own
serializer and deep clone. Nothing in it needs the Unity player loop.

Plan for a .NET 8 host (referencing the game DLLs from `game-dlls/` at build time, not
committed):
1. Reference `YomiRulesAssembly`, `PcgRandom`, `GenericUtilAssembly`,
   `LumenWorks.Framework.IO`, `SerializableDictionaryAssembly`, and `UnityEngine.CoreModule`
   (only so types resolve). `Mathf` will just work.
2. Data: load the dumped card CSV with `InitCardDefinitions(MemoryStream, langDict)` and build
   `CharacterInfo[]` from dumped JSON (`new CharacterInfo{...}` — plain class, sprites null).
   The language parameter (`LanguageLanguageDataDictionary`) is a plain `[Serializable]`
   `SerializableDictionary`, not a ScriptableObject: pass an **empty instance** (null would NRE;
   empty just skips localized card names).
3. Stub/guard: `Debug.Log*` (error paths only; can't run outside Unity's native runtime) —
   options: never hit them, catch exceptions, or Harmony-patch `UnityEngine.Debug` methods to
   console writes. Avoid `TextAsset` and all `ScriptableObject` construction.
4. Set `YRulesGame.OnLog`/`allowLog=false` for speed; always call `AIMove` on a clone.
5. First milestone: port `RulesTest.AIPlayGame`'s loop, play Hard-vs-Hard with a fixed seed,
   and check serialize round-trips (`testConsistency: true`).

Risks: version coupling (`GameVersionNum` is in serialized states; every game patch changes the
DLL and possibly CSV); `CharacterInfo`/CSV dump location still to be confirmed; any hidden
`ScriptableObject` access in less-used code paths (tutorial) should be avoided by never passing
tutorial data. Plain `netstandard2.1` + Mono-vs-CoreCLR differences look negligible (no
reflection-heavy or platform code), but determinism vs the real client should be verified once
on a recorded replay.
