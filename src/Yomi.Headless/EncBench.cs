using System.Diagnostics;

namespace Yomi.Headless;

/// <summary>
/// encbench: FullEncoder against its reference copy (FullEncoderRef) on real positions, every feature compared
/// bit for bit, and both timed. Seat 0 plays random moves, seat 1 the built-in AI, so games have realistic logs.
///   encbench --games 200 [--seed 1]
/// </summary>
public static class EncBench
{
    static long optN, optBad;
    static readonly double[] optSum = new double[FullEncoder.OptionKinds];
    /// <summary>The option inputs against a second calculation: counts by rank and binomials, C(n-k, h) / C(n, h) for "holds none".</summary>
    static void CheckOptions(YPlayer opp, bool hid)
    {
        var x = new float[FullEncoder.OptionBlock]; FullEncoder.Options(opp, hid, x, 0);
        var unseen = opp.Hand.Concat(opp.Deck).Concat(opp.ShenanigansCards).Concat(hid ? opp.Table : []).Select(c => c.data).ToList();
        var left = unseen.GroupBy(d => d.rank).ToDictionary(q => q.Key, q => q.Count());
        foreach (var c in opp.revealedHandCards) if (left.TryGetValue(c.data.rank, out int m) && m > 0) left[c.data.rank] = m - 1;
        int n = left.Values.Sum(), h = Math.Clamp(opp.Hand.Count - opp.revealedHandCards.Count + (hid ? opp.Table.Count : 0), 0, n);
        static double LogC(int a, int b) { double s = 0; for (int i = 1; i <= b; i++) s += Math.Log(a - b + i) - Math.Log(i); return s; }
        optN++;
        for (int kind = 0; kind < FullEncoder.OptionKinds; kind++)
        {
            int k = left.Where(q => FullEncoder.IsOption(unseen.First(d => d.rank == q.Key), kind)).Sum(q => q.Value);
            double p = opp.revealedHandCards.Any(c => FullEncoder.IsOption(c.data, kind)) ? 1 : n - k < h ? 1 : 1 - Math.Exp(LogC(n - k, h) - LogC(n, h));
            optSum[kind] += p;
            double l = p >= 1 ? 1 : p <= 1e-12 ? -1 : Math.Clamp(Math.Log(p / (1 - p)), -6, 6) / 6;
            if (Math.Abs(x[kind] - p) > 1e-5 || Math.Abs(x[FullEncoder.OptionKinds + kind] - l) > 1e-4)
                if (optBad++ < 10) Console.WriteLine($"option input {kind}: {x[kind]} {x[FullEncoder.OptionKinds + kind]}, check {p} {l} (n {n} h {h} k {k})");
        }
    }

    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "200"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        string vocab = Path.Combine(repoRoot, "data", "full", "vocab.json");
        var enc = new FullEncoder(vocab); var refEnc = new FullEncoderRef(vocab);
        var a = new float[enc.Features]; var b = new float[refEnc.Features];
        // the reference has neither YOMI_SPEED_INPUTS nor YOMI_ORACLE columns: with either on, only the speed block is
        // compared (FullEncoder.Breakpoints against FullEncoderRef.BreakpointsRef)
        bool speedOnly = a.Length != b.Length;
        if (speedOnly && !FullEncoder.SpeedInputs) throw new InvalidOperationException("feature counts differ");
        var si = new List<ushort>(); var sv = new List<float>();
        var sa = new float[FullEncoder.SpeedBlock]; var sb = new float[FullEncoder.SpeedBlock];
        var tNew = new Stopwatch(); var tRef = new Stopwatch();
        long n = 0, bad = 0; int firstBadShown = 0;
        for (int gi = 0; gi < games; gi++)
        {
            var rng = new Random(seed0 + gi);
            var g = Match.Create(setup(seed0 + gi));
            for (int i = 0; i < 3000; i++)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                for (int view = 0; view < 2; view++)
                {
                    if (FullEncoder.OptionInputs) CheckOptions(g.players[1 - view], g.IsOppTableFaceDown());
                    if (speedOnly)
                    {
                        var self = g.players[view]; var opp = g.players[1 - view]; bool hid = g.IsOppTableFaceDown();
                        Array.Clear(sa); Array.Clear(sb);
                        tRef.Start(); FullEncoderRef.BreakpointsRef(self, opp, hid, sb, 0); tRef.Stop();
                        tNew.Start(); FullEncoder.Breakpoints(self, opp, hid, sa, 0); tNew.Stop();
                        n++;
                        for (int j = 0; j < sa.Length; j++)
                            if (BitConverter.SingleToInt32Bits(sa[j]) != BitConverter.SingleToInt32Bits(sb[j]))
                            {
                                bad++;
                                if (firstBadShown++ < 10) Console.WriteLine($"game {gi} move {i} view {view} speed feature {j}: new {sa[j]} ref {sb[j]}");
                                break;
                            }
                        continue;
                    }
                    tRef.Start(); refEnc.Encode(g, view, d, b); tRef.Stop();
                    tNew.Start(); enc.Encode(g, view, d, a); tNew.Stop();
                    n++;
                    // the worker's sparse copy (Sparse.Append) against a plain scan
                    si.Clear(); sv.Clear(); Sparse.Append(a, si, sv);
                    int q = 0; bool sparseOk = true;
                    for (int j = 0; j < a.Length && sparseOk; j++)
                        if (a[j] != 0) sparseOk = q < si.Count && si[q] == j && BitConverter.SingleToInt32Bits(sv[q++]) == BitConverter.SingleToInt32Bits(a[j]);
                    if (!sparseOk || q != si.Count) { bad++; if (firstBadShown++ < 10) Console.WriteLine($"game {gi} move {i} view {view}: sparse copy differs"); }
                    for (int j = 0; j < a.Length; j++)
                        if (BitConverter.SingleToInt32Bits(a[j]) != BitConverter.SingleToInt32Bits(b[j]))
                        {
                            bad++;
                            if (firstBadShown++ < 10) Console.WriteLine($"game {gi} move {i} view {view} feature {j}: new {a[j]} ref {b[j]}");
                            break;
                        }
                }
                string mv;
                if (d.Actor == 1) { mv = BuiltinAgent.Instance.Choose(g, d, rng); if (mv == "") break; if (!Batch.IsLegal(d, mv)) mv = d.Moves[rng.Next(d.Moves.Count)]; }
                else
                {
                    var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList();
                    mv = (pool.Count > 0 ? pool : d.Moves)[rng.Next((pool.Count > 0 ? pool : d.Moves).Count)];
                }
                g.HandleMove(mv, d.Actor, false, out _);
            }
        }
        Console.WriteLine($"{n} encodings, {bad} differ; ref {tRef.Elapsed.TotalMilliseconds * 1000 / n:F2} us, new {tNew.Elapsed.TotalMilliseconds * 1000 / n:F2} us each");
        if (FullEncoder.OptionInputs) Console.WriteLine($"{optN} option inputs, {optBad} differ; mean chance {string.Join(" ", optSum.Select(s => (s / Math.Max(1, optN)).ToString("F3")))} (block, dodge, throw, reversal)");
        return bad + optBad == 0 ? 0 : 1;
    }
}
