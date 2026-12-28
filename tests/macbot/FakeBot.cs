// Stand-ins for the bot in the Mac loader test. The real Entry.cs is linked in; these give it something to start, and
// patch the stand-in game the way BotHost patches the real one.
using HarmonyLib;

namespace Yomi.NetBot
{
    public class NetBot
    {
        public string Summary;
        public NetBot(Func<string, Stream> open) { using var s = open("net.bin"); Summary = s.Length + " bytes"; }
    }

    public class NetPlanner { public double Seconds; public int Threads; }

    public static class BotHost
    {
        public static NetBot Bot;
        public static bool Enabled = true, AllowCareer, UnfairLifeBonus = true, LogMoves = true;
        public static string ReplaceLevel = "Hard";
        public static float Temperature = 1f;
        public static NetPlanner Planner;
        public static void SetPlanner(bool on, double seconds, int threads) { }
        public static Action<string> Info = _ => { }, Warn = _ => { }, Error = _ => { };
        public static void Patch(string id) => new Harmony(id).PatchAll(typeof(BotHost).Assembly);
    }

    [HarmonyPatch(typeof(YRulesGame), nameof(YRulesGame.AIMove))]
    static class AIMovePatch
    {
        static bool Prefix(YRulesGame __instance, int player, ref string __result) { __result = "network"; return false; }
    }

    [HarmonyPatch(typeof(YRulesGame), nameof(YRulesGame.MaxLife))]
    static class MaxLifePatch
    {
        static void Postfix(ref int __result) => __result -= 20;
    }
}
