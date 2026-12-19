using System.Diagnostics;

namespace Yomi.Headless;

/// <summary>copybench: what a game copy (as the AI makes them) costs, part by part, on real mid-game positions.</summary>
public static class CopyBench
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        int reps = int.Parse(opts.GetValueOrDefault("reps", "20000"));
        var games = new List<YRulesGame>();
        for (int s = 1; games.Count < 50; s++)
        {
            var g = Match.Create(setup(s)); var rng = new Random(s);
            for (int i = 0; i < 40 + s % 40; i++)
            {
                var d = Actions.Legal(g); if (d == null || d.Moves.Count == 0) break;
                g.HandleMove(d.Moves[rng.Next(d.Moves.Count)], d.Actor, false, out _);
            }
            if (Actions.Legal(g) != null) games.Add(g);
        }
        void T(string name, Action<YRulesGame> f)
        {
            foreach (var g in games) f(g);
            var sw = Stopwatch.StartNew(); long a0 = GC.GetTotalAllocatedBytes();
            for (int r = 0; r < reps; r++) f(games[r % games.Count]);
            Console.WriteLine($"  {name,-34} {sw.Elapsed.TotalMilliseconds * 1000 / reps,7:F2} us  {(GC.GetTotalAllocatedBytes() - a0) / reps,7} bytes");
        }
        T("copy (AI: no legal cache, no log)", g => _ = new YRulesGame(g, false, false, isHypothetical: true));
#if RULES_SRC   // reused copies exist only in the source engine (src/YomiRules)
        var spare = new YRulesGame(games[0], false, false, isHypothetical: true);
        T("pooled CopyAsNewFrom (AI rent)", g => spare.CopyAsNewFrom(g, false, true));
        T("SetFrom into reused (planner child)", g => spare.SetFrom(g, false, false, true));
        T("  players only", g => { spare.players[0].SetFrom(g.players[0]); spare.players[1].SetFrom(g.players[1]); });
        T("  phase stack clones", g => { spare.phaseStack.Clear(); foreach (var p in g.phaseStack) spare.phaseStack.Add(p.Clone()); });
        T("  tutorial state", g => spare.tutorialState.SetFrom(g.tutorialState));
#endif
        T("copy (no legal cache)", g => _ = new YRulesGame(g, false, false));
        T("copy (default: with legal cache)", g => _ = new YRulesGame(g));
        T("new YRulesGame()", g => _ = new YRulesGame());
        T("new Pcg.PcgRandom()", g => _ = new Pcg.PcgRandom());
        T("new Pcg.PcgRandom(1)", g => _ = new Pcg.PcgRandom(1));
        T("new YRulesGame.TutorialState()", g => _ = new YRulesGame.TutorialState());
        T("new YPlayer(0, timer, false)", g => _ = new YPlayer(0, g.timer, false));
        T("YPlayer.Clone", g => _ = g.players[0].Clone());
        T("phase stack clone", g => { foreach (var p in g.phaseStack) _ = p.Clone(); });
        T("UpdateCachedLegalCards", g => g.UpdateCachedLegalCards());
        return 0;
    }
}
