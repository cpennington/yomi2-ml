using System.Diagnostics;

namespace Yomi.Headless;

/// <summary>
/// loopbench: a selfplay-serve worker's per-decision work on one thread, without the pipe: legal moves, encoding
/// (+ the sparse copy), the legal-action mask, turning the chosen action id back into a move, and HandleMove, plus
/// the built-in AI's moves. Net seats pick a random legal action id. --seat1 builtin|net, seat 0 is net.
///   loopbench --games 200 [--seat1 builtin]
/// </summary>
public static class LoopBench
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "200"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        bool ai1 = opts.GetValueOrDefault("seat1", "net") == "builtin";
        var enc = new FullEncoder(Path.Combine(repoRoot, "data", "full", "vocab.json"));
        var feat = new float[enc.Features]; var mask = new byte[enc.Actions];
        var idx = new List<ushort>(); var val = new List<float>();
        var t = new Dictionary<string, Stopwatch>();
        Stopwatch T(string k) { if (!t.TryGetValue(k, out var s)) t[k] = s = new Stopwatch(); return s; }
        long dec = 0, aiMoves = 0, alloc0 = GC.GetTotalAllocatedBytes(); var all = Stopwatch.StartNew();
        for (int gi = 0; gi < games; gi++)
        {
            var rng = new Random(seed0 + gi);
            var g = Match.Create(setup(seed0 + gi));
            for (int i = 0; i < 5000; i++)
            {
                T("legal").Start(); var d = Actions.Legal(g); T("legal").Stop();
                if (d == null || d.Moves.Count == 0) break;
                string mv;
                if (ai1 && d.Actor == 1)
                {
                    T("ai").Start(); mv = BuiltinAgent.Instance.Choose(g, d, rng); T("ai").Stop(); aiMoves++;
                    if (mv == "") break;
                    if (!Batch.IsLegal(d, mv)) mv = d.Moves[rng.Next(d.Moves.Count)];
                }
                else
                {
                    dec++;
                    T("encode").Start(); enc.Encode(g, d.Actor, d, feat); T("encode").Stop();
                    T("sparse").Start(); idx.Clear(); val.Clear();
                    Sparse.Append(feat, idx, val);
                    T("sparse").Stop();
                    T("mask").Start(); Array.Clear(mask); foreach (var m in d.Moves) { int a = enc.ActionOf(m); if (a >= 0) mask[a] = 1; } T("mask").Stop();
                    var legal = new List<int>(); for (int a = 0; a < mask.Length; a++) if (mask[a] != 0) legal.Add(a);
                    int pick = legal.Count > 0 ? legal[rng.Next(legal.Count)] : -1;
                    T("lookup").Start(); mv = d.Moves.FirstOrDefault(x => enc.ActionOf(x) == pick) ?? d.Moves[rng.Next(d.Moves.Count)]; T("lookup").Stop();
                    if (mv.EndsWith("c_cancel") || mv.EndsWith("c_undo")) { var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList(); if (pool.Count > 0) mv = pool[rng.Next(pool.Count)]; }
                }
                T("handle").Start(); g.HandleMove(mv, d.Actor, false, out _); T("handle").Stop();
            }
        }
        double tot = all.Elapsed.TotalSeconds;
        Console.WriteLine($"{games} games, {dec} net decisions, {aiMoves} AI moves in {tot:F2}s; allocated {(GC.GetTotalAllocatedBytes() - alloc0) / 1e6 / (dec + aiMoves):F3} MB per move");
        foreach (var (k, s) in t.OrderByDescending(kv => kv.Value.Elapsed))
            Console.WriteLine($"  {k,-7} {s.Elapsed.TotalSeconds,6:F2}s  {s.Elapsed.TotalMilliseconds * 1000 / Math.Max(1, dec):F2} us per net decision");
        return 0;
    }
}
