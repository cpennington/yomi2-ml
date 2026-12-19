using System.Diagnostics;

namespace Yomi.Headless.FastAI;

/// <summary>
/// aicheck: the ported built-in AI against the DLL's, decision by decision. Plays games (seat 0 random or Hard AI,
/// seat 1 Hard AI), and at every Hard AI decision asks both on separate copies of the same state; any difference in
/// the chosen move is reported. Also times both (opener phases separately).
///   aicheck --games 300 [--seed 1] [--both]   (--both: Hard AI on both seats)
/// </summary>
public static class AICheck
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        AITimer.On = true;
        int games = int.Parse(opts.GetValueOrDefault("games", "300"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        bool both = opts.ContainsKey("both");
        long n = 0, nOpen = 0, diff = 0;
        var tDll = new Stopwatch(); var tOurs = new Stopwatch();
        for (int gi = 0; gi < games; gi++)
        {
            var rng = new Random(seed0 + gi);
            var g = Match.Create(setup(seed0 + gi));
            for (int i = 0; i < 3000; i++)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                string mv;
                if (d.Actor == 1 || both)
                {
                    bool open = d.Phase == "25" || d.Phase == "26";
                    long a = Stopwatch.GetTimestamp();
                    tDll.Start(); mv = Match.AIMove(g, d.Actor); tDll.Stop();   // copy + AI, as the workers do
                    long b = Stopwatch.GetTimestamp();
                    tOurs.Start(); string m2 = OpenerAI.AIMoveOnCopy(g, d.Actor); tOurs.Stop();
                    long c = Stopwatch.GetTimestamp();
                    if (open) { nOpen++; dllOpenTicks += b - a; oursOpenTicks += c - b; }
                    n++;
                    if (mv != m2)
                    {
                        if (diff++ < 20) Console.WriteLine($"game {gi} move {i} phase {d.Phase} actor {d.Actor}: dll '{mv}' ours '{m2}'");
                    }
                    if (mv == "") break;
                    if (!Batch.IsLegal(d, mv)) mv = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                }
                else
                {
                    var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList();
                    if (pool.Count == 0) pool = d.Moves;
                    mv = pool[rng.Next(pool.Count)];
                }
                g.HandleMove(mv, d.Actor, false, out _);
            }
        }
        double f = Stopwatch.Frequency;
        Console.WriteLine($"{games} games, {n} AI decisions ({nOpen} openers), {diff} differ");
        Console.WriteLine($"  all AI moves: dll {tDll.Elapsed.TotalSeconds:F2}s, ours {tOurs.Elapsed.TotalSeconds:F2}s");
        Console.WriteLine($"  openers: dll {dllOpenTicks / f:F2}s ({dllOpenTicks / f / Math.Max(1, nOpen) * 1e3:F3} ms each), ours {oursOpenTicks / f:F2}s ({oursOpenTicks / f / Math.Max(1, nOpen) * 1e3:F3} ms each)");
        Console.WriteLine($"  inside ours: AIMove_ {OpenerAI.PTotal.Elapsed.TotalSeconds:F2}s, playouts {OpenerAI.PCalc.Elapsed.TotalSeconds:F2}s ({OpenerAI.NCalc} calls): copy {OpenerAI.PCopy.Elapsed.TotalSeconds:F2}, reveal run {OpenerAI.PRun0.Elapsed.TotalSeconds:F2}, sim loop {OpenerAI.PSim.Elapsed.TotalSeconds:F2}, best combo plan {OpenerAI.PPlan.Elapsed.TotalSeconds:F2}");
        Console.WriteLine($"  combo planner: {ComboAI.NNodes} nodes, {ComboAI.NChildren} children; preanalyse {ComboAI.PPre.Elapsed.TotalSeconds:F2}, legal {ComboAI.PLegal.Elapsed.TotalSeconds:F2}, keep values {ComboAI.PKeep.Elapsed.TotalSeconds:F2}, valid {ComboAI.PValid.Elapsed.TotalSeconds:F2}, key {ComboAI.PKey.Elapsed.TotalSeconds:F2}, dup check {ComboAI.PDup.Elapsed.TotalSeconds:F2}, score {ComboAI.PScore.Elapsed.TotalSeconds:F2}, make plan {ComboAI.PMake.Elapsed.TotalSeconds:F2}, pumper combos {ComboAI.PPump.Elapsed.TotalSeconds:F2}, copy {ComboAI.PCopy.Elapsed.TotalSeconds:F2}, run {ComboAI.PRun.Elapsed.TotalSeconds:F2}");
        return diff == 0 ? 0 : 1;
    }

    static long dllOpenTicks, oursOpenTicks;
}
