# Legal actions, observations, and the built-in AI's use of hidden information

The code is in `src/Yomi.Headless/Actions.cs` and `Observation.cs`. All counts below are from runs on
2026-12-02, game version 3203, with random character/gem matchups and seeds 1..N.

## Legal actions (`Actions.Legal(game)`)

Each decision is the top phase of the phase stack. The function returns
`Decision(Actor, Target, Phase, Moves)`, where `Moves` is the union of:

| Source | Move string |
|---|---|
| `phase.GetLegalFor(g, target)` | `"<verb> <RankSuit>"`. The verb comes from `phase.AIMoveCommand` (`play` or `click`) |
| `phase.GetTargetCardsFor(g, target)` with `amount > 0` | `"click <RankSuit>"`. Targets are always clicked |
| `phase.GetChoices(g, target)` | the choice itself (`c_done`, `c_exchange`, `c_gem_storm`, `c_undo`, ...) |

Details the engine does not make obvious:
- **Mistress Command.** When the player to move is controlled by the opponent, `Actor = 1 - Target`.
  The actor submits the target's moves with an `opp_` prefix. In opener phases the actor may also
  commit its own opener without the prefix.
- **UI-only choices are dropped.** `c_opendiscard` and `c_done_item` only tell the client how to lay
  out buttons; the rules ignore them as moves.
- **Targets with `amount == 0` are already chosen** (Future Sight, Bare Your Soul). They are excluded.
- **Target lists hold one card per rank.** Clicking another copy of the same rank is equivalent.
- **Some phases accept only `click`.** Growth Surge and the Healing Touch fetch keep the default `play`
  verb but only accept clicks, which is why target cards always use `click`.
- **Main-phase lists are not actions.** The `GetMainPhaseLegalFor*` lists are UI previews of what a
  sub-phase will allow. Choosing `c_exchange` / `c_ability` / `c_powerup` opens that sub-phase,
  where the cards become legal moves.
- **`timeout` is always accepted, but it is not listed.**

Checks (CLI commands of `Yomi.Headless`):
- `coverage --games 1000`: every one of 117,374 Hard-AI moves was in the legal set for the right
  actor (counting same-rank target clicks as equivalent).
- `randomtest --games 1000`: uniform-random players over `Actions.Legal`. All 1,000 games finished,
  with 0 exceptions and 0 no-op moves over 139,112 moves (a no-op is a move after which `Serialize()`
  is unchanged). Wins were P0 490 / P1 509. Run time 8.1 s.

## Observation (`Observation.For(game, me)`)

The observation is a JSON-ready dictionary:
- **Turn and phase:** turn, phase stack ids, who must act, game over / winner.
- **Shared state:** gem storm and combo counters.
- **Per-player views:**
  - **Own view:** own hand, table and combat effects.
  - **Public zones:** discard, ongoing, destroyed, items, River stance and effects, for both players.
  - **Counts:** life, meter, edge, knockdown, and hand / deck counts.
  - **Opponent:** their known hand cards (`opp.revealedHandCards`), table and Shenanigans counts.
- **Legal moves:** the list, if `me` must act.

Cards are written as `"RankSuit:Owner-Rank"`, e.g. `"A1:Grave-Normal_A"`.

Hidden from `me`:
- the opponent's hand, except cards revealed to `me`;
- both decks' order (counts only);
- the opponent's table while `IsOppTableFaceDown()`;
- the opponent's Shenanigans cards;
- River's hand while a stance has set it aside, but for the cards shown before; the hand and deck Dragon Midori keeps in effects (since 2026-12-31; `leakcheck` tests this and the nets' input);
- every `AI*` effect, which are the built-in AI's private plans (e.g. `AIO` = planned opener).

While the opponent's table is face down, their combat effects are hidden as well. This is a
conservative choice: some of those tags (e.g. `op..`) name the opener.

Open item: player effect tags are passed through except `AI*`. A full audit of the ~150 tags in
`YPlayer` for private information has not been done yet.

## Does the Hard AI read hidden information?

**Short answer: no systematic cheating, but a small, rare dependence on hidden state.**

**Static read of the AI code**
- `AlectoCheat` is the only difficulty that explicitly peeks.
- The Hard paths read the opponent's hand or deck in only two ways. One is as the union of hand
  and deck, which reveals nothing beyond public information. The other is under Mistress Command,
  when the AI controls the opponent and legitimately sees their hand.
- The opener AI does not read the opponent's face-down table card.

**Empirical test (`hiddeninfo --games 100`, Hard vs Hard, 11,213 decisions)**

At each AI decision the test made two altered copies of the game, then asked the AI again:
- **Opponent re-deal:** the opponent's unseen cards were re-dealt between hand and deck, keeping
  revealed cards fixed. The move changed **5 times (0.04%)**. All 5 were Bigby decisions (main
  phase and Injunction) against an opponent with a Jail effect.
- **Own-deck reshuffle:** the AI's own deck was reshuffled. The move changed **19 times (0.17%)**,
  all in opener phases. Most were Zane (whose Shenanigans draw from the deck top), plus single
  cases for Valerie, Rook, Menelker, DeGrey, Vendetta and Persephone. The likely cause is the AI
  simulating combat on the real state, so draws during the simulation see the true deck order.

So the built-in AI is a fair baseline for practical purposes. It is not perfectly
information-set consistent. If exact fairness matters, the simplest fix is to determinize
before calling it: re-deal the hidden cards as in the test, then call `AIMove`.
