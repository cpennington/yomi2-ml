using System.Diagnostics;

namespace Yomi.Headless;

/// <summary>
/// enginebench: where a move's time goes in the rules DLL, on one thread. Plays random games (seeded) and times
/// Actions.Legal, HandleMove, and (separately, on the side) a full game copy, and counts the undo copies the engine
/// makes during combos. --digest also prints a hash of every state, to compare engine settings move by move.
///   enginebench --games 300 [--digest]
/// </summary>
public static class EngineBench
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "300"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        string digestOut = opts.GetValueOrDefault("digestout");   // one "seed hash" line per game
        // --moveout FILE: one "seed move actor phase 'move' hash" line per move (the game's hash so far), to find the
        // first move where two builds part (the launcher's -Role check runs it on a game whose digests differ)
        string moveOut = opts.GetValueOrDefault("moveout");
        var perMove = moveOut != null ? new List<string>() : null;
        bool digest = opts.ContainsKey("digest") || digestOut != null || moveOut != null;
        var perGame = new List<string>();
        bool undo = opts.ContainsKey("undo");
        bool ai = opts.ContainsKey("ai");   // seat 1 is the built-in AI (as the "builtin" agent plays it)
        bool fastAI = opts.ContainsKey("fastai");   // ... through our port (FastAI) instead of the engine's AIMove
        var sampler = opts.ContainsKey("sample") ? new Sampler() : null;   // where the time goes, by method
        var aiPhase = new Dictionary<string, (long n, double s)>(); var tAI = new Stopwatch(); var tAICopy = new Stopwatch();
        var tLegal = new Stopwatch(); var tHandle = new Stopwatch(); var tClone = new Stopwatch(); var tAll = Stopwatch.StartNew();
        long moves = 0, undoAdds = 0, clones = 0; ulong hash = 14695981039346656037UL;
        var perPhase = new Dictionary<string, (long n, double s)>();
        long gc0 = GC.CollectionCount(0); var pause0 = GC.GetTotalPauseDuration(); long alloc0 = GC.GetTotalAllocatedBytes();
        for (int gi = 0; gi < games; gi++)
        {
            var rng = new Random(seed0 + gi);
            var g = Match.Create(setup(seed0 + gi)); ulong gh = 14695981039346656037UL;
            for (int i = 0; i < 3000; i++)
            {
                tLegal.Start(); var d = Actions.Legal(g); tLegal.Stop();
                if (d == null || d.Moves.Count == 0) break;
                var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList();
                if (pool.Count == 0 || undo) pool = d.Moves;   // --undo: cancel and undo moves too
                string mv = pool[rng.Next(pool.Count)];
                if (ai && d.Actor == 1)
                {
                    long a0 = tAI.ElapsedTicks;
                    tAI.Start(); tAICopy.Start();
                    var copy = fastAI ? null : new YRulesGame(g, includingPreviousComboGameStates: false, doUpdateCachedLegalCards: false);
                    tAICopy.Stop();
                    mv = fastAI ? FastAI.OpenerAI.AIMoveOnCopy(g, 1) : copy.AIMove(1); tAI.Stop();
                    var e2 = aiPhase.GetValueOrDefault(d.Phase);
                    aiPhase[d.Phase] = (e2.n + 1, e2.s + (tAI.ElapsedTicks - a0) / (double)Stopwatch.Frequency);
                    if (mv == "") break;
                }
                if (i % 16 == 0) { tClone.Start(); _ = new YRulesGame(g); tClone.Stop(); clones++; }
                int u = g.undoStates.Count;
                long t0 = tHandle.ElapsedTicks;
                tHandle.Start(); g.HandleMove(mv, d.Actor, false, out _); tHandle.Stop();
                var e = perPhase.GetValueOrDefault(d.Phase);
                perPhase[d.Phase] = (e.n + 1, e.s + (tHandle.ElapsedTicks - t0) / (double)Stopwatch.Frequency);
                if (g.undoStates.Count > u) undoAdds += g.undoStates.Count - u;
                moves++;
                if (digest)
                    foreach (char c in StateText(g)) { hash ^= c; hash *= 1099511628211UL; gh ^= c; gh *= 1099511628211UL; }
                perMove?.Add($"{seed0 + gi} {i} {d.Actor} {d.Phase} '{mv}' {gh:X16}");
            }
            if (digest) perGame.Add($"{seed0 + gi} {gh:X16}");
        }
        double s = tAll.Elapsed.TotalSeconds;
        double cloneEach = tClone.Elapsed.TotalSeconds / Math.Max(1, clones);
        Console.WriteLine($"{games} games, {moves} moves in {s:F2}s ({moves / s:F0} moves/s)");
        Console.WriteLine($"  Legal {tLegal.Elapsed.TotalSeconds:F2}s, HandleMove {tHandle.Elapsed.TotalSeconds:F2}s ({tHandle.Elapsed.TotalMilliseconds * 1000 / moves:F1} us/move)");
        Console.WriteLine($"  full copy {cloneEach * 1e6:F1} us; undo copies made {undoAdds} (~{undoAdds * cloneEach:F2}s of HandleMove)");
        Console.WriteLine($"  GC: {GC.CollectionCount(0) - gc0} gen0, pause {(GC.GetTotalPauseDuration() - pause0).TotalSeconds:F2}s, allocated {(GC.GetTotalAllocatedBytes() - alloc0) / 1e6 / moves:F3} MB/move");
        foreach (var (ph, (n, t)) in perPhase.OrderByDescending(kv => kv.Value.s).Take(8))
            Console.WriteLine($"  phase {ph,-6} {n,8} moves {t,6:F2}s {t * 1e6 / n,8:F1} us/move");
        if (ai)
        {
            Console.WriteLine($"  AI: {tAI.Elapsed.TotalSeconds:F2}s total, copies {tAICopy.Elapsed.TotalSeconds:F2}s");
            foreach (var (ph, (n, t)) in aiPhase.OrderByDescending(kv => kv.Value.s).Take(8))
                Console.WriteLine($"  AI phase {ph,-6} {n,8} moves {t,6:F2}s {t * 1e3 / n,8:F2} ms/move");
        }
        if (digest) Console.WriteLine($"digest {hash:X16}");
        if (digestOut != null) File.WriteAllLines(digestOut, perGame);
        if (moveOut != null) File.WriteAllLines(moveOut, perMove);
        // Source engine built with -p:RulesSrc=true -p:RulesProf=true: its timers inside HandleMove.
        if (sampler != null) { sampler.Dispose(); foreach (string line in sampler.Report(int.Parse(opts.GetValueOrDefault("top", "40")))) Console.WriteLine(line); }
        var prof = typeof(YRulesGame).Assembly.GetType("Prof");
        if (prof != null)
            foreach (string line in (IEnumerable<string>)prof.GetMethod("Report").Invoke(null, new object[] { moves }))
                Console.WriteLine(line);
        return 0;
    }

    // Game state without the client-only parts (undo copies are compared through their effect on later states).
    static string StateText(YRulesGame g)
    {
        var u = g.undoStates; g.undoStates = new List<YRulesGame>();
        try { return g.Serialize(); } finally { g.undoStates = u; }
    }
}
