using System.Text.Json;

namespace Yomi.Headless;

/// <summary>One-time global setup of the game's rules engine outside Unity.</summary>
public static class Engine
{
    static bool initialized;

    /// <param name="dataDir">Folder with cards.csv, characterInfos.json, version.txt (from Yomi.AssetDump).</param>
    public static void Init(string dataDir)
    {
        if (initialized) return;
        YRulesGame.allowLog = false;
        YRulesGame.allowAILog = false;
        // The source engine (src/YomiRules) can skip building display commands for the game client; the DLL has no
        // such switch. YOMI_CLIENT_OUTPUT=1 keeps them.
        if (Environment.GetEnvironmentVariable("YOMI_CLIENT_OUTPUT") == null)
            typeof(YRulesGame).GetField("clientOutput")?.SetValue(null, false);

        byte[] csvBytes = File.ReadAllBytes(Path.Combine(dataDir, "cards.csv"));
        // Empty language table: skips localized card names, which the rules never read.
        CardData.InitCardDefinitions(new MemoryStream(csvBytes), new LanguageLanguageDataDictionary());

        var infos = LoadCharacterInfos(Path.Combine(dataDir, "characterInfos.json"));
        int version = int.Parse(File.ReadAllText(Path.Combine(dataDir, "version.txt")).Trim());
        YRulesGame.GlobalInit(infos, version, BuildType.Retail);
        // 2026-12-17: YOMI_GEMS8=1 draws random gems from the client's list of eight (Orange and Diamond too); training and the panel use the six base gems unless it is set
        if (Environment.GetEnvironmentVariable("YOMI_GEMS8") == "1") YRulesGame.SetValidGemsForRandomSelect(YGemColorEx.All8WithExpansion);
        initialized = true;
    }

    static CharacterInfo[] LoadCharacterInfos(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.EnumerateArray().Select(e => new CharacterInfo
        {
            yCharacter = (YCharacter)e.GetProperty("yCharacter").GetInt32(),
            name = e.GetProperty("name").GetString(),
            namePhraseId = e.GetProperty("namePhraseId").GetString(),
            epithetPhraseId = e.GetProperty("epithetPhraseId").GetString(),
            category = (CharacterCategory)e.GetProperty("category").GetInt32(),
            availability = (Availability)e.GetProperty("availability").GetInt32(),
            isExpansion = e.GetProperty("isExpansion").GetBoolean(),
            characterSelectOrder = e.GetProperty("characterSelectOrder").GetInt32(),
            innateNamePhraseId = e.GetProperty("innateNamePhraseId").GetString(),
            innateDescPhraseId = e.GetProperty("innateDescPhraseId").GetString(),
            difficultyStars = e.GetProperty("difficultyStars").GetInt32(),
            hasExtraCard = e.GetProperty("hasExtraCard").GetBoolean(),
            hasExtraStrategyCard = e.GetProperty("hasExtraStrategyCard").GetBoolean(),
            maxLifePoints = e.GetProperty("maxLifePoints").GetInt32(),
            comboPoints = e.GetProperty("comboPoints").GetInt32(),
            normalBlocksCanFullPunish = e.GetProperty("normalBlocksCanFullPunish").GetBoolean(),
            super1HasMovie = e.GetProperty("super1HasMovie").GetBoolean(),
            super1MovieMustFlipX = e.GetProperty("super1MovieMustFlipX").GetBoolean(),
            super2HasMovie = e.GetProperty("super2HasMovie").GetBoolean(),
            super2MovieMustFlipX = e.GetProperty("super2MovieMustFlipX").GetBoolean(),
        }).ToArray();
    }
}

public sealed record MatchSetup(YCharacter C0, YGemColor G0, YCharacter C1, YGemColor G1,
                                AIDifficulty Ai0, AIDifficulty Ai1, int Seed);

public sealed record MatchResult(int Winner, int Turns, int Moves, int Life0, int Life1, string FinalState,
                                 List<(int player, string move)> MoveLog);

public static class Match
{
    public static YRulesGame Create(MatchSetup s)
    {
        if (s.Seed == 0) throw new ArgumentException("seed must be non-zero (0 means GUID-seeded in the engine)");
        var g = new YRulesGame();
        g.InitGame(s.C0, s.G0, YCharacter.None, YGemColor.None,
                   s.C1, s.G1, YCharacter.None, YGemColor.None,
                   PlayerType.AI, PlayerType.AI, s.Ai1, resetPlayerWins: true, Ruleset.Normal,
                   s.Ai0, andForceFirstPlayerIdx: -1, tutorialPart: null, generalCombatRevealRules: null,
                   isContinuedFromPreviousTutorialPart: false, p0autoSort: true, p1autoSort: true,
                   comboPracticeRefillMeter: true, comboPracticeRefillLife: true,
                   comboPracticeDummyBehavior: DummyBehavior.AlwaysLose, randomSeedNum: s.Seed);
        g.HandleMove("", 0, false, out _);
        return g;
    }

    /// <summary>Player who must act now, accounting for Mistress Command; -1 if none.</summary>
    public static int Actor(YRulesGame g)
    {
        if (g.IsInPhase(YPhase_GameOver.Id_())) return -1;
        int p = g.GetPlayerIndexToMove();
        if (p < 0) return -1;
        return g.IsControlledByOpponentMistressCommand(p) ? 1 - p : p;
    }

    /// <summary>Built-in AI move computed on a copy, leaving <paramref name="g"/> untouched.</summary>
    public static string AIMove(YRulesGame g, int p)
    {
        var copy = new YRulesGame(g, includingPreviousComboGameStates: false, doUpdateCachedLegalCards: false);
        return copy.AIMove(p);
    }

    /// <summary>
    /// The client's "opener opponent chart" (GameUI.DoAIMoveForOpenerOppChart): while a local P0 picks an
    /// opener against an AI P1, the client asks the AI on a hypothetical copy (opener phase replaced by
    /// SecondOpener) what P1 would play, and writes that plan (AIO/AIS + AIP effects) into the live game.
    /// The live RNG is not touched. Returns false if the client would not run it in this state.
    /// </summary>
    public static bool ApplyOpenerOppChartLikeClient(YRulesGame live)
    {
        if (!(live.IsInPhase(YPhase_Opener.Id_()) && live.activePlayerIdx == 0 && live.players[0].type == PlayerType.Local
              && live.players[1].type == PlayerType.AI && !live.players[1].HasEffectStartingWith("AIO"))) return false;
        var h = new YRulesGame(live, includingPreviousComboGameStates: false, doUpdateCachedLegalCards: false);
        h.isHypothetical = true;
        h.curMove = "";
        h.phaseStack.RemoveAt(h.phaseStack.Count - 1);
        h.phaseStack.Add(new YPhase_SecondOpener());
        h.phaseStack[^1].AIMove(h, 1);
        string plan = h.players[1].GetEffectStartingWith("AIO");
        if (plan == "") plan = h.players[1].GetEffectStartingWith("AIS");
        if (plan == "") return true;
        live.AddEffect(1, plan);
        string p = h.players[1].GetEffectStartingWith("AIP");
        if (p != "") live.AddEffect(1, p);
        return true;
    }

    /// <summary>
    /// Built-in AI move exactly as the game client applies it (GameUI.DoAIMove + DoUpdate): the AI runs on a
    /// copy, then the copy's "AI*" plan effects for that player and its RNG state are synced back into the
    /// live game before the move is submitted. Use this for fidelity with real games and replays.
    /// </summary>
    public static string AIMoveLikeClient(YRulesGame live, int p)
    {
        var copy = new YRulesGame(live, includingPreviousComboGameStates: false, doUpdateCachedLegalCards: false);
        string move = copy.AIMove(p);
        var src = copy.players[p];
        var dst = live.players[p];
        foreach (string e in src.effects)
            if (e.StartsWith("AI") && !dst.effects.Contains(e)) dst.effects.Add(e);
        for (int i = 0; i < dst.effects.Count; i++)
            if (dst.effects[i].StartsWith("AI") && !src.effects.Contains(dst.effects[i])) dst.effects.RemoveAt(i--);
        live.randomGen._rng._state = copy.randomGen._rng._state;
        string opener = src.GetEffectStartingWith("AIO");
        if (opener == "") opener = src.GetEffectStartingWith("AIS");
        string plan = src.GetEffectStartingWith("AIP");
        if (opener != "" && !dst.HasEffectStartingWith("AIO")) live.AddEffectIfNotPresent(p, opener);
        if (plan != "" && !dst.HasEffectStartingWith("AIP")) live.AddEffect(p, plan);
        return move;
    }

    public static MatchResult PlayAI(MatchSetup s, int maxMoves = 5000, Action<YRulesGame, int, string> onStep = null)
    {
        var g = Create(s);
        var log = new List<(int, string)>();
        for (int i = 0; i < maxMoves; i++)
        {
            int p = Actor(g);
            if (p < 0) break;
            string m = AIMove(g, p);
            if (m == "") break;
            onStep?.Invoke(g, p, m);
            log.Add((p, m));
            g.HandleMove(m, p, false, out _);
        }
        return new MatchResult(g.GetWinnerPlayerIdx(), g.turnNumber, log.Count,
                               g.players[0].life, g.players[1].life, g.Serialize(), log);
    }
}
