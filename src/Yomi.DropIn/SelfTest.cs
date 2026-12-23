#if SELFTEST
using System.Diagnostics;
using Yomi.Headless;
using Yomi.NetBot;

namespace Yomi.DropIn;

/// <summary>
/// Only in the build of python/build_dropin.py --selftest, never in the file that is handed out: one game against the built-in AI with the planner mode on, inside the game's own Mono runtime
/// (native/dropin/testhost.c), to see that the planner runs there and how long a choice takes. YOMI_SELFTEST_DIR: cards.csv, version.txt and characters.txt (name=value, blank line between).
/// </summary>
static class SelfTest
{
    public static void Run(NetBot.NetBot bot, Action<string> log)
    {
        string dir = Environment.GetEnvironmentVariable("YOMI_SELFTEST_DIR");
        YRulesGame.allowLog = false; YRulesGame.allowAILog = false;
        CardData.InitCardDefinitions(new MemoryStream(File.ReadAllBytes(Path.Combine(dir, "cards.csv"))), new LanguageLanguageDataDictionary());
        var infos = new List<CharacterInfo>();
        foreach (var block in File.ReadAllText(Path.Combine(dir, "characters.txt")).Replace("\r", "").Split(new[] { "\n\n" }, StringSplitOptions.RemoveEmptyEntries))
        {
            var ci = new CharacterInfo();
            foreach (var line in block.Split('\n'))
            {
                int eq = line.IndexOf('='); if (eq < 0) continue;
                var f = typeof(CharacterInfo).GetField(line.Substring(0, eq)); string v = line.Substring(eq + 1);
                if (f == null) continue;
                f.SetValue(ci, f.FieldType.IsEnum ? Enum.ToObject(f.FieldType, int.Parse(v)) : Convert.ChangeType(v, f.FieldType));
            }
            infos.Add(ci);
        }
        YRulesGame.GlobalInit(infos.ToArray(), int.Parse(File.ReadAllText(Path.Combine(dir, "version.txt")).Trim()), BuildType.Retail);
        var planner = BotHost.Planner ?? new NetPlanner();
        var g = new YRulesGame(); var cs = YRulesGame.validCharactersForRandomSelect; var gs = YRulesGame.validGemsForRandomSelect;
        g.InitGame(cs[3], gs[1], YCharacter.None, YGemColor.None, cs[8], gs[2], YCharacter.None, YGemColor.None, PlayerType.AI, PlayerType.AI, AIDifficulty.Hard, resetPlayerWins: true, Ruleset.Normal,
                   AIDifficulty.Hard, andForceFirstPlayerIdx: -1, tutorialPart: null, generalCombatRevealRules: null, isContinuedFromPreviousTutorialPart: false, p0autoSort: true, p1autoSort: true,
                   comboPracticeRefillMeter: true, comboPracticeRefillLife: true, comboPracticeDummyBehavior: DummyBehavior.AlwaysLose, randomSeedNum: 7);
        g.HandleMove("", 0, false, out _);
        var rng = new Random(5); var all = Stopwatch.StartNew(); double worst = 0, sum = 0; int plans = 0, reps = 0, failed = 0; long moves = 0; string err = null;
        for (int k = 0; k < 2000 && all.Elapsed.TotalSeconds < 40; k++)
        {
            var d = Actions.Legal(g);
            if (d == null || d.Moves.Count == 0) break;
            string m = null;
            if (d.Actor == 1)
            {
                var pick = bot.Choose(g, 1, rng);
                if (!pick.Rescue)
                {
                    m = pick.Move;
                    var p = planner.Plan(bot, g, pick, rng.Next());
                    if (p != null) { m = p.Move; plans++; reps += p.Repeats; moves += p.Moves; sum += p.Ms; worst = Math.Max(worst, p.Ms); failed += p.Failed; err ??= p.Error; }
                }
            }
            if (m == null) { m = new YRulesGame(g, false, false).AIMove(d.Actor); if (!d.Moves.Contains(m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[0]; }
            bot.Observe(d.Phase, m, d.Actor, g.turnNumber);
            g.HandleMove(m, d.Actor, false, out _);
        }
        bot.Reset();
        log($"self test: turn {g.turnNumber} after {all.Elapsed.TotalSeconds:F0} s, life {g.players[0].life} to {g.players[1].life}; {plans} choices planned with {planner.Threads} threads, {reps / (double)Math.Max(1, plans):F1} repeats, " +
            $"{sum / Math.Max(1, plans) / 1000:F2} s a choice, longest {worst / 1000:F2} s; {moves / Math.Max(0.001, sum / 1000):F0} moves/s; failed copies {failed} {err}");
    }
}
#endif
