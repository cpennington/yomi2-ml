using System;
using System.IO;
using BepInEx;

namespace Yomi.NetBot;

/// <summary>
/// BepInEx plugin: the trained network plays the CPU seat in place of the built-in AI, in offline single matches vs
/// the CPU only (see BotHost for the patches and guards). The drop-in build (src/Yomi.DropIn) runs the same patches
/// without BepInEx.
/// </summary>
[BepInPlugin("local.yomi2.netbot", "Yomi 2 NetBot", "0.2.0")]
public sealed class Plugin : BaseUnityPlugin
{
    void Awake()
    {
        BotHost.Info = Logger.LogInfo; BotHost.Warn = Logger.LogWarning; BotHost.Error = Logger.LogError;
        var enabled = Config.Bind("General", "Enabled", true, "Let the network play the CPU seat.");
        var level = Config.Bind("General", "ReplaceLevel", "Hard", "CPU difficulties the network replaces, comma separated (Easy, Normal, Hard, Unfair), or Any. Example: Hard, Unfair");
        var bonus = Config.Bind("General", "UnfairLifeBonus", true, "Keep Unfair's 20% extra life for the CPU (off: the network plays at normal life).");
        var career = Config.Bind("General", "AllowCareer", false, "Also play in Career mode (off: single matches vs CPU only).");
        var temp = Config.Bind("General", "Temperature", 1f, "Softmax temperature. 1 = as trained (mixed play); lower = more predictable.");
        var log = Config.Bind("General", "LogMoves", true, "Write each network move to the BepInEx log.");
        var plan = Config.Bind("Planner", "Planner", false, "Planner mode: at choices between combats the bot plays every option out in its head and thinks for a few seconds. Experimental: no gain against Hard.");
        var secs = Config.Bind("Planner", "PlannerSeconds", 4f, "Longest think per choice, in seconds.");
        var threads = Config.Bind("Planner", "PlannerThreads", 0, "Processor threads the planner uses. 0 = half of them, at most 8.");
        void Sync()
        {
            BotHost.Enabled = enabled.Value; BotHost.ReplaceLevel = level.Value; BotHost.UnfairLifeBonus = bonus.Value;
            BotHost.AllowCareer = career.Value; BotHost.Temperature = temp.Value; BotHost.LogMoves = log.Value;
            BotHost.SetPlanner(plan.Value, secs.Value, threads.Value);
        }
        Sync();
        Config.SettingChanged += (_, _) => Sync();
        string dir = Path.GetDirectoryName(Info.Location);
        try
        {
            BotHost.Bot = new NetBot(dir);
            Logger.LogInfo($"NetBot loaded from {dir}: {BotHost.Bot.Summary}");
        }
        catch (Exception e)
        {
            Logger.LogError($"NetBot failed to load ({e.Message}); the built-in AI plays.");
            return;
        }
        BotHost.Patch("local.yomi2.netbot");
    }
}
