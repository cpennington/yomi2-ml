// Plays a trained net against itself on chosen characters and gems and writes each game as a client-format .replay file,
// which Yomi.ReplayExport turns into the JSON the replay viewer imports (2026-12-19, for hand-checking matchups).
//   Yomi.ReplaySim <netbot dir> <out dir> <games> <seed> <Char0> <Gem0> <Char1> <Gem1> [more "Char0 Gem0 Char1 Gem1" groups]
// Each game is named <Char0>-<Gem0>-vs-<Char1>-<Gem1>-<n>.replay and the result line goes to stdout:
//   file<TAB>winner seat (-1 none)<TAB>turns<TAB>life0<TAB>life1
// The seats alternate which side moves first only through the seed; the characters stay in the seats given.
using System.IO.Compression;
using System.Text;
using Yomi.Headless;
using Yomi.NetBot;

string root = AppContext.BaseDirectory;
while (!File.Exists(Path.Combine(root, "yomi2.sln"))) root = Path.GetDirectoryName(root)!;
if (args.Length < 8 || (args.Length - 4) % 4 != 0)
{
    Console.Error.WriteLine("usage: Yomi.ReplaySim <netbot dir> <out dir> <games> <seed> <Char0> <Gem0> <Char1> <Gem1> [...]");
    return 2;
}
string dir = args[0], outDir = args[1];
int games = int.Parse(args[2]), seed0 = int.Parse(args[3]);
Directory.CreateDirectory(outDir);
Engine.Init(Path.Combine(root, "dumps"));
YRulesGame.allowLog = true;

for (int a = 4; a + 3 < args.Length; a += 4)
{
    var c0 = Enum.Parse<YCharacter>(args[a], true); var g0 = Enum.Parse<YGemColor>(args[a + 1], true);
    var c1 = Enum.Parse<YCharacter>(args[a + 2], true); var g1 = Enum.Parse<YGemColor>(args[a + 3], true);
    for (int n = 1; n <= games; n++)
    {
        int seed = seed0 + n;
        var rng = new Random(seed);
        var g = Match.Create(new MatchSetup(c0, g0, c1, g1, AIDifficulty.Hard, AIDifficulty.Hard, seed));
        var bots = new[] { new NetBot(dir), new NetBot(dir) };
        var states = new List<string>();
        int logged = 0;
        void Snap() { states.Add(g.Serialize(logged)); logged = g.log.Count; }
        Snap();
        for (int mv = 0; mv < 5000; mv++)
        {
            var d = Actions.Legal(g);
            if (d == null || d.Moves.Count == 0) break;
            var pick = bots[d.Actor].Choose(g, d.Actor, rng);
            string m;
            if (pick.Rescue)
            {
                m = BuiltinAgent.Instance.Choose(g, d, rng);
                if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
            }
            else m = pick.Move;
            foreach (var b in bots) b.Observe(d.Phase, m, d.Actor, g.turnNumber);
            g.HandleMove(m, d.Actor, false, out _);
            Snap();
        }
        string file = $"{c0}-{g0}-vs-{c1}-{g1}-{n}.replay";
        string path = Path.Combine(outDir, file);
        using (var fs = File.Create(path))
        using (var gz = new GZipStream(fs, CompressionLevel.Optimal))
        using (var w = new StreamWriter(gz, new UTF8Encoding(false)))
        {
            w.Write($"SimulatedNetGame:{DateTime.UtcNow.Ticks}:0:{states.Count}\n");
            w.Write($"0:Net {c0}:Local\n1:Net {c1}:Local\n");
            w.Write(string.Join(",", Enumerable.Range(0, states.Count)) + "\n");
            foreach (var s in states) { w.Write("\n"); w.Write(s); if (!s.EndsWith("\n")) w.Write("\n"); }
        }
        Console.WriteLine($"{file}\t{g.GetWinnerPlayerIdx()}\t{g.turnNumber}\t{g.players[0].life}\t{g.players[1].life}");
    }
}
return 0;
