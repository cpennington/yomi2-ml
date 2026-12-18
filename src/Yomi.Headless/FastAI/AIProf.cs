using System.Diagnostics;
using System.Text;

namespace Yomi.Headless.FastAI;

/// <summary>
/// aiprof: where the Hard AI's time goes and how much of its work repeats. Plays games with the ported Hard AI
/// (both seats, or seat 1 against random moves with --random) and reports the AI timers and GC totals. With --count
/// it also keys every search call by the exact game state (YRulesGame.Serialize, without the log) plus the call's
/// arguments, and counts calls whose key was already seen in the same top-level decision or the same game, with the
/// time those repeated calls took. Counting is slow (it serializes the state at every call), so time with it off.
///   aiprof --games 40 [--seed 1] [--random] [--count]
/// </summary>
public static class AIProf
{
    public static bool On;
    static readonly string[] names = { "decision", "payoff playout", "best plan", "planner node", "combo move" };
    static readonly long[] calls = new long[5], repDec = new long[5], repGame = new long[5], repDecNoRng = new long[5];
    static readonly long[] ticks = new long[5], ticksRepDec = new long[5], ticksRepGame = new long[5];
    static readonly HashSet<(int, int, int)>[] dec = Enumerable.Range(0, 5).Select(_ => new HashSet<(int, int, int)>()).ToArray();
    static readonly HashSet<(int, int, int)>[] gam = Enumerable.Range(0, 5).Select(_ => new HashSet<(int, int, int)>()).ToArray();
    static readonly HashSet<(int, int, int)>[] decNoRng = Enumerable.Range(0, 5).Select(_ => new HashSet<(int, int, int)>()).ToArray();
    static int dump = int.Parse(Environment.GetEnvironmentVariable("AIPROF_DUMP") ?? "0");
    static int dumpSite = int.Parse(Environment.GetEnvironmentVariable("AIPROF_DUMP_SITE") ?? "3");

    static (int, int, int) Key(string s)
    {
        uint h = 2166136261;
        foreach (char c in s) h = (h ^ c) * 16777619;
        return (s.GetHashCode(), (int)h, s.Length);
    }

    /// <summary>Start of a counted call: returns a token for <see cref="End"/>, or default when counting is off.</summary>
    public static Tok Begin(int site, YRulesGame g, string extra)
    {
        if (!On) return default;
        string st = g.Serialize(g.log.Count);
        var k = Key(st + "#" + extra);
        int nl1 = st.IndexOf('\n'), nl2 = st.IndexOf('\n', nl1 + 1);
        var kn = Key(st.Substring(0, nl1) + st.Substring(nl2) + "#" + extra);
        calls[site]++;
        if (dump > 0 && site == dumpSite) { dump--; Console.WriteLine($"--- site {site} extra {extra}\n{st}"); }
        bool rd = !dec[site].Add(k), rg = !gam[site].Add(k);
        if (!decNoRng[site].Add(kn)) repDecNoRng[site]++;
        if (rd) repDec[site]++;
        if (rg) repGame[site]++;
        return new Tok { site = site, rd = rd, rg = rg, t0 = Stopwatch.GetTimestamp(), on = true };
    }

    public static void End(Tok t)
    {
        if (!t.on) return;
        long d = Stopwatch.GetTimestamp() - t.t0;
        ticks[t.site] += d;
        if (t.rd) ticksRepDec[t.site] += d;
        if (t.rg) ticksRepGame[t.site] += d;
    }

    public struct Tok { public int site; public bool rd, rg, on; public long t0; }

    public static string Codes(List<AICardPlay> plan)
    {
        var sb = new StringBuilder();
        foreach (var m in plan) sb.Append(ComboAI.Code(m)).Append(',');
        return sb.ToString();
    }

    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        AITimer.On = true;
        On = opts.ContainsKey("count");
        int games = int.Parse(opts.GetValueOrDefault("games", "40"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        bool random = opts.ContainsKey("random");
        long n = 0, moves = 0;
        var tAI = new Stopwatch(); var tAll = Stopwatch.StartNew();
        long gc0 = GC.CollectionCount(0), gc1 = GC.CollectionCount(1), gc2 = GC.CollectionCount(2);
        long alloc0 = GC.GetTotalAllocatedBytes(); var pause0 = GC.GetTotalPauseDuration();
        double cpu0 = Process.GetCurrentProcess().TotalProcessorTime.TotalSeconds;
        for (int gi = 0; gi < games; gi++)
        {
            foreach (var s in gam) s.Clear();
            var rng = new Random(seed0 + gi);
            var g = Match.Create(setup(seed0 + gi));
            for (int i = 0; i < 3000; i++)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                string mv;
                if (d.Actor == 1 || !random)
                {
                    foreach (var s in dec) s.Clear();
                    foreach (var s in decNoRng) s.Clear();
                    var tok = Begin(0, g, d.Actor.ToString());
                    tAI.Start(); mv = OpenerAI.AIMoveOnCopy(g, d.Actor); tAI.Stop();
                    End(tok);
                    n++;
                    if (mv == "") break;
                    if (!Batch.IsLegal(d, mv)) mv = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                }
                else
                {
                    var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList();
                    if (pool.Count == 0) pool = d.Moves;
                    mv = pool[rng.Next(pool.Count)];
                }
                moves++;
                g.HandleMove(mv, d.Actor, false, out _);
            }
        }
        double wall = tAll.Elapsed.TotalSeconds, ai = tAI.Elapsed.TotalSeconds, f = Stopwatch.Frequency;
        double cpu = Process.GetCurrentProcess().TotalProcessorTime.TotalSeconds - cpu0;
        Console.WriteLine($"{games} games, {moves} moves, {n} AI decisions; wall {wall:F2}s (process CPU {cpu:F2}s), AI {ai:F2}s ({ai / Math.Max(1, n) * 1e3:F3} ms per decision)");
        Console.WriteLine($"  GC: gen0 {GC.CollectionCount(0) - gc0}, gen1 {GC.CollectionCount(1) - gc1}, gen2 {GC.CollectionCount(2) - gc2}; pause {(GC.GetTotalPauseDuration() - pause0).TotalSeconds:F2}s; allocated {(GC.GetTotalAllocatedBytes() - alloc0) / 1e9:F2} GB");
        Console.WriteLine($"  AI: AIMove_ (opener decisions) {OpenerAI.PTotal.Elapsed.TotalSeconds:F2}s; payoff playouts {OpenerAI.PCalc.Elapsed.TotalSeconds:F2}s ({OpenerAI.NCalc} calls): copy {OpenerAI.PCopy.Elapsed.TotalSeconds:F2}, reveal run {OpenerAI.PRun0.Elapsed.TotalSeconds:F2}, sim loop {OpenerAI.PSim.Elapsed.TotalSeconds:F2}, best combo plan {OpenerAI.PPlan.Elapsed.TotalSeconds:F2}");
        Console.WriteLine($"  combo planner: {ComboAI.NNodes} nodes, {ComboAI.NChildren} children; preanalyse {ComboAI.PPre.Elapsed.TotalSeconds:F2}, legal {ComboAI.PLegal.Elapsed.TotalSeconds:F2}, keep values {ComboAI.PKeep.Elapsed.TotalSeconds:F2}, valid {ComboAI.PValid.Elapsed.TotalSeconds:F2}, key {ComboAI.PKey.Elapsed.TotalSeconds:F2}, dup check {ComboAI.PDup.Elapsed.TotalSeconds:F2}, score {ComboAI.PScore.Elapsed.TotalSeconds:F2}, make plan {ComboAI.PMake.Elapsed.TotalSeconds:F2}, pumper combos {ComboAI.PPump.Elapsed.TotalSeconds:F2}, copy {ComboAI.PCopy.Elapsed.TotalSeconds:F2}, run {ComboAI.PRun.Elapsed.TotalSeconds:F2}");
        if (On)
        {
            Console.WriteLine("  repeats (same exact state and arguments seen earlier):");
            for (int s = 0; s < 5; s++)
            {
                double c = Math.Max(1, calls[s]);
                Console.WriteLine($"    {names[s],-15} {calls[s],9} calls; in same decision {repDec[s] / c:P1} (ignoring RNG {repDecNoRng[s] / c:P1}), in same game {repGame[s] / c:P1}; time {ticks[s] / f:F2}s, of it repeats in decision {ticksRepDec[s] / f:F2}s, in game {ticksRepGame[s] / f:F2}s");
            }
        }
        return 0;
    }
}
