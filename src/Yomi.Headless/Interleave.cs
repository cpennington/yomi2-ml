namespace Yomi.Headless;

/// <summary>
/// Can one process advance many games in lockstep on one thread? Batched network calls need many games in
/// flight per process (one thread: the engine's static caches race across threads). This plays the same seeds
/// sequentially and interleaved (K games, one decision from each in turn) and compares every game's full move
/// sequence and result.
///
///   interleave --games 400 --k 64 [--agent0 random --agent1 builtin] [--schedule balanced]
/// </summary>
public static class Interleave
{
    sealed class Slot
    {
        public YRulesGame G; public Random Rng; public int Seed; public long Hash = 17; public int Moves; public bool Done; public string Error;
    }

    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "400"));
        int k = int.Parse(opts.GetValueOrDefault("k", "64"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        var agents = new[] { Batch.AgentFor(opts.GetValueOrDefault("agent0", "random")), Batch.AgentFor(opts.GetValueOrDefault("agent1", "random")) };
        const int maxMoves = 20000;

        Slot New(int seed)
        {
            var s = setup(seed);
            return new Slot { G = Match.Create(s), Rng = new Random(s.Seed ^ 0x5EED), Seed = seed };
        }
        void Step(Slot x)
        {
            try
            {
                var d = Actions.Legal(x.G);
                if (d == null || d.Moves.Count == 0 || x.Moves >= maxMoves) { x.Done = true; return; }
                string m = agents[d.Actor].Choose(x.G, d, x.Rng);
                if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[x.Rng.Next(d.Moves.Count)];
                if (m == "") { x.Done = true; return; }
                x.G.HandleMove(m, d.Actor, false, out _);
                x.Hash = x.Hash * 1_000_003 + m.GetHashCode(StringComparison.Ordinal) + d.Actor;
                x.Moves++;
            }
            catch (Exception ex) { x.Error = ex.GetType().Name; x.Done = true; }
        }
        string Digest(Slot x) => $"{x.Seed} {x.Moves} {x.Hash:X} {(x.Error ?? (Actions.Legal(x.G) == null ? x.G.GetWinnerPlayerIdx().ToString() : "-"))}";

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var seq = new Dictionary<int, string>();
        for (int i = 0; i < games; i++)
        {
            var x = New(seed0 + i);
            while (!x.Done) Step(x);
            seq[x.Seed] = Digest(x);
        }
        double tSeq = sw.Elapsed.TotalSeconds; sw.Restart();

        var inter = new Dictionary<int, string>();
        int next = 0;
        var live = new List<Slot>();
        long steps = 0;
        while (next < games || live.Count > 0)
        {
            while (live.Count < k && next < games) live.Add(New(seed0 + next++));
            foreach (var x in live) { Step(x); steps++; }
            foreach (var x in live.Where(x => x.Done)) inter[x.Seed] = Digest(x);
            live.RemoveAll(x => x.Done);
        }
        double tInt = sw.Elapsed.TotalSeconds;
        int diff = seq.Count(kv => inter[kv.Key] != kv.Value);
        Console.WriteLine($"{games} games, {k} in flight: {diff} differ between sequential and interleaved " +
                          $"(sequential {tSeq:F1}s, interleaved {tInt:F1}s, {steps / tInt:F0} decisions/s interleaved)");
        foreach (var kv in seq.Where(kv => inter[kv.Key] != kv.Value).Take(5)) Console.WriteLine($"  seq {kv.Value}  |  int {inter[kv.Key]}");
        return diff == 0 ? 0 : 2;
    }
}
