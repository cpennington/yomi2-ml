using System;
using HarmonyLib;

namespace Yomi.NetBot;

/// <summary>
/// What both builds share (the BepInEx plugin and the drop-in winhttp.dll payload): the loaded bot, its settings, a
/// log, and the Harmony patches. The client asks the AI for a move with YRulesGame.AIMove(p) on a copy of the game
/// (GameUI.DoAIMove); the prefix answers it with the network's move. Anything else (online, replays, tutorial, career
/// unless enabled, AI levels not replaced, past the turn budget, any error) runs the game's own AI.
/// </summary>
public static class BotHost
{
    public static NetBot Bot;
    public static bool Enabled = true, AllowCareer, UnfairLifeBonus = true, LogMoves = true;
    public static string ReplaceLevel = "Hard";
    public static float Temperature = 1f;
    /// <summary>The planner mode: null = off. Settings: Planner, PlannerSeconds, PlannerThreads (0 = half the processor's threads, at most 8).</summary>
    public static NetPlanner Planner;
    public static void SetPlanner(bool on, double seconds, int threads) =>
        Planner = on ? new NetPlanner { Seconds = Math.Max(0.5, Math.Min(60, seconds)), Threads = threads > 0 ? Math.Min(threads, Environment.ProcessorCount) : NetPlanner.DefaultThreads } : null;
    public static Action<string> Info = _ => { }, Warn = _ => { }, Error = _ => { };
    internal static readonly object Gate = new();
    internal static readonly Random Rng = new();

    static object harmony;   // object: BotHost must load before the drop-in can resolve 0Harmony
    static bool latePatched;

    /// <summary>Patch the rules engine (YRulesGame.AIMove, YPlayer.GetMaxLife) now. GameUI.PlayMove is patched on the
    /// first move the bot makes: preparing it runs game UI static constructors, which must not run before Unity is up
    /// (the drop-in starts as soon as Assembly-CSharp loads).</summary>
    public static void Patch(string id) { var h = new Harmony(id); h.PatchAll(typeof(BotHost).Assembly); harmony = h; }

    internal static void PatchLate()
    {
        if (latePatched || harmony == null) return;
        latePatched = true;
        try
        {
            ((Harmony)harmony).Patch(AccessTools.Method(typeof(GameUI), nameof(GameUI.PlayMove)),
                          prefix: new HarmonyMethod(typeof(PlayMovePatch), nameof(PlayMovePatch.Prefix)));
        }
        catch (Exception e) { Error("could not patch GameUI.PlayMove (per-turn rules see only the bot's own moves): " + e.Message); }
    }

    internal static bool ModeAllowed()
    {
        var mode = Yomi2.gameMode;
        if (mode.IsOnline()) return false;   // never online
        return mode == GameMode.SingleMatchVsCpu || (AllowCareer && mode == GameMode.Career);
    }

    internal static bool Applies(YRulesGame g, int p)
    {
        if (Bot == null || !Enabled || !ModeAllowed()) return false;
        if (g.tutorialPart != null || g.isHypothetical) return false;
        if (p < 0 || p > 1) return false;
        var pl = g.players[p];
        if (pl.type != PlayerType.AI || g.players[1 - p].type != PlayerType.Local) return false;
        return Replaces(pl.ai_level);
    }

    /// <summary>ReplaceLevel: comma-separated levels (Easy, Normal, Hard, Unfair), or Any.</summary>
    internal static bool Replaces(AIDifficulty level)
    {
        foreach (var part in ReplaceLevel.Split(','))
        {
            string lvl = part.Trim();
            if (lvl.Equals("Any", StringComparison.OrdinalIgnoreCase) || level.ToString().Equals(lvl, StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }
}

[HarmonyPatch(typeof(YRulesGame), nameof(YRulesGame.AIMove))]
static class AIMovePatch
{
    static bool loggedEncoder;
    static void Info(string m) => BotHost.Info(m);
    static bool Prefix(YRulesGame __instance, int forPlayerIdx, ref string __result)
    {
        try
        {
            if (!BotHost.Applies(__instance, forPlayerIdx)) return true;
            BotHost.PatchLate();
            NetBot.Pick pick;
            lock (BotHost.Gate)
            {
                BotHost.Bot.Temperature = BotHost.Temperature;
                pick = BotHost.Bot.Choose(__instance, forPlayerIdx, BotHost.Rng);
            }
            if (pick == null) return true;
            if (!loggedEncoder)
            {
                loggedEncoder = true;
                Info($"encoder: {BotHost.Bot.Encoder.Features} features; game's own gem list: {string.Join(",", YRulesGame.validGemsForRandomSelect)}; " +
                     $"this match: {__instance.players[0].character}/{__instance.players[0].gemColor} vs {__instance.players[1].character}/{__instance.players[1].gemColor}");
            }
            if (pick.Rescue)
            {
                if (BotHost.LogMoves) BotHost.Info($"turn {__instance.turnNumber}: {pick.TurnMoves} moves this turn, the built-in AI finishes it");
                return true;
            }
            if (BotHost.LogMoves)
                BotHost.Info($"turn {__instance.turnNumber} p{forPlayerIdx} {__instance.phaseStack[__instance.phaseStack.Count - 1].Id()}: " +
                             $"{pick.Move} (p={pick.Prob:F2}, of {pick.Legal}; value {pick.Value:+0.00;-0.00})");
            string move = pick.Move;
            var planner = BotHost.Planner;
            if (planner != null)
                try   // outside the lock (the UI thread takes it when a move is played); the client asks for AI moves on a worker thread, on a copy of the game
                {
                    var plan = planner.Plan(BotHost.Bot, __instance, pick, Environment.TickCount);
                    if (plan != null)
                    {
                        move = plan.Move;
                        if (BotHost.LogMoves)
                            BotHost.Info($"planner: {(plan.Changed ? "plays " + plan.Move + " instead" : "same move")} ({plan.Repeats} repeats, {plan.Moves} moves looked ahead, {plan.Ms / 1000:F1} s)");
                        if (plan.Failed > 0) BotHost.Warn($"planner: {plan.Failed} copies failed, last: {plan.Error}");
                    }
                }
                catch (Exception e) { BotHost.Error($"planner error, the network's own move is played: {e}"); move = pick.Move; }
            __instance.curMove = move;
            __instance.curMovePlayerIdx = forPlayerIdx;
            __result = move;
            return false;
        }
        catch (Exception e)
        {
            BotHost.Error($"bot error, the built-in AI moves instead: {e}");
            return true;
        }
    }
}

/// <summary>Every move played in the live match (both players), for the per-turn rules (dead ends, toggles, budget).</summary>
static class PlayMovePatch   // applied by BotHost.PatchLate
{
    internal static void Prefix(GameUI __instance, string move, int playerIdx)
    {
        try
        {
            if (BotHost.Bot == null) return;
            var g = __instance.rulesGame;
            if (g == null || g.phaseStack.Count == 0 || string.IsNullOrEmpty(move)) return;
            lock (BotHost.Gate) BotHost.Bot.Observe(g.phaseStack[g.phaseStack.Count - 1].Id(), move, playerIdx, g.turnNumber);
        }
        catch { }
    }
}

/// <summary>Unfair's 20% extra CPU life (YPlayer.GetMaxLife), removed when UnfairLifeBonus is off and the network plays.</summary>
[HarmonyPatch(typeof(YPlayer), nameof(YPlayer.GetMaxLife))]
static class MaxLifePatch
{
    static void Postfix(YPlayer __instance, ref int __result)
    {
        try
        {
            if (BotHost.Bot == null || !BotHost.Enabled || BotHost.UnfairLifeBonus) return;
            if (__instance.type != PlayerType.AI || __instance.ai_level != AIDifficulty.Unfair || __instance.maxLifeOverride > 0) return;
            if (!BotHost.ModeAllowed() || !BotHost.Replaces(AIDifficulty.Unfair)) return;
            __result = YPlayer.GetMaxLifeNormal(__instance.character);
        }
        catch { }
    }
}
