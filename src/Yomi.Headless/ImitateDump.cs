namespace Yomi.Headless;

/// <summary>
/// Plays builtin-vs-builtin games (Hard AI by default) and records every decision with two or more legal
/// actions as training data for imitation (the warm start before self-play).
///
///   imitate-dump --games N --seed S [--schedule balanced --schedule-base 1] [--agent builtin] --out data/full/imit/shard00
///
/// Writes raw little-endian files next to --out:
///   .feat  float16[rows, features]     .mask  uint8[rows, actions]
///   (--sparse: instead of .feat, .spc int32[rows] nonzero count, .spi uint16[nnz] column, .spv float16[nnz] value)
///   .meta  int32[rows, 3]: game, actor, action      .res  int32[games, 8]: game, seed, winner, turns, c0, c1, g0, g1
/// </summary>
public static class ImitateDump
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "100"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        string out_ = opts["out"];
        string agentName = opts.GetValueOrDefault("agent", "builtin");
        var enc = new FullEncoder(opts.GetValueOrDefault("vocab", Path.Combine(repoRoot, "data", "full", "vocab.json")));
        var agent = Batch.AgentFor(agentName);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(out_))!);
        bool sparse = opts.ContainsKey("sparse");
        using var feat = new BinaryWriter(new BufferedStream(File.Create(out_ + (sparse ? ".spv" : ".feat")), 1 << 20));
        using var spi = sparse ? new BinaryWriter(new BufferedStream(File.Create(out_ + ".spi"), 1 << 20)) : null;
        using var spc = sparse ? new BinaryWriter(new BufferedStream(File.Create(out_ + ".spc"), 1 << 16)) : null;
        using var mask = new BinaryWriter(new BufferedStream(File.Create(out_ + ".mask"), 1 << 20));
        using var meta = new BinaryWriter(new BufferedStream(File.Create(out_ + ".meta"), 1 << 16));
        using var res = new BinaryWriter(File.Create(out_ + ".res"));
        var x = new float[enc.Features]; var mk = new byte[enc.Actions];
        long rows = 0; int errors = 0, unmapped = 0;
        var t0 = DateTime.UtcNow;
        for (int gi = 0; gi < games; gi++)
        {
            var s = setup(seed0 + gi);
            var g = Match.Create(s); var rng = new Random(s.Seed ^ 0x5EED);
            int moves = 0, winner = -1;
            try
            {
                while (moves < 5000)
                {
                    var d = Actions.Legal(g);
                    if (d == null || d.Moves.Count == 0) break;
                    string m = agent.Choose(g, d, rng);
                    if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                    if (m == "") break;
                    Array.Clear(mk); int legal = 0;
                    foreach (var mv in d.Moves) { int a = enc.ActionOf(mv); if (a >= 0 && mk[a] == 0) { mk[a] = 1; legal++; } }
                    int act = enc.ActionOf(m);
                    if (legal >= 2 && act >= 0 && mk[act] == 1)
                    {
                        enc.Encode(g, d.Actor, d, x);
                        if (sparse)
                        {
                            int nz = 0;
                            for (int j = 0; j < x.Length; j++)
                                if (x[j] != 0) { spi!.Write((ushort)j); feat.Write((Half)x[j]); nz++; }
                            spc!.Write(nz);
                        }
                        else foreach (var v in x) feat.Write((Half)v);
                        mask.Write(mk);
                        meta.Write(gi); meta.Write(d.Actor); meta.Write(act);
                        rows++;
                    }
                    else if (legal >= 2) unmapped++;
                    g.HandleMove(m, d.Actor, false, out _);
                    moves++;
                }
                if (Actions.Legal(g) == null) winner = g.GetWinnerPlayerIdx();
            }
            catch { errors++; }
            foreach (var v in new[] { gi, s.Seed, winner, g.turnNumber, (int)s.C0, (int)s.C1, (int)s.G0, (int)s.G1 }) res.Write(v);
        }
        Console.Error.WriteLine($"imitate-dump: {games} games, {rows} rows, {unmapped} unmapped, {errors} errors, {(DateTime.UtcNow - t0).TotalSeconds:F0}s");
        return 0;
    }
}
