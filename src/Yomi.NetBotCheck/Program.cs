using System.Diagnostics;
using Yomi.Headless;
using Yomi.NetBot;

// Checks the game-client plugin's bot (src/Yomi.NetBot/NetBot.cs) outside the game, on the same engine:
//   1. its CPU forward pass against torch's outputs (fixture.bin from python/export_netbot.py);
//   2. games against Hard AI from both seats (random characters and gems), to compare with the training evals.
//   Yomi.NetBotCheck.exe data\netbot\YomiNetBot [games] [threads] [net seat level, e.g. Unfair]
string dir = args.Length > 0 ? args[0] : "data/netbot/YomiNetBot";
int games = args.Length > 1 ? int.Parse(args[1]) : 512;
int threads = args.Length > 2 ? int.Parse(args[2]) : 4;
// Optional 4th argument: the net seat's AI level (Unfair gives it 20% more life, as in the client).
var netLevel = args.Length > 3 ? Enum.Parse<AIDifficulty>(args[3], true) : AIDifficulty.Hard;
string root = AppContext.BaseDirectory;
while (!File.Exists(Path.Combine(root, "yomi2.sln"))) root = Path.GetDirectoryName(root)!;
Engine.Init(Path.Combine(root, "dumps"));

var probe = new NetBot(dir);
// The export's character and gem orders must be the ones the engine (and so training) uses.
{
    var lines = File.ReadAllLines(Path.Combine(dir, "vocab.txt"));
    string cs = string.Join(",", lines.Where(l => l.StartsWith("C ")).Select(l => l[2..]));
    string gs = string.Join(",", lines.Where(l => l.StartsWith("G ")).Select(l => l[2..]));
    bool ok = cs == string.Join(",", YRulesGame.validCharactersForRandomSelect) && gs == string.Join(",", YRulesGame.validGemsForRandomSelect);
    Console.WriteLine(ok ? "character and gem orders match the engine" : $"MISMATCH: export chars {cs} gems {gs}");
}
Console.WriteLine(probe.Summary);
string fx = Path.Combine(dir, "fixture.bin");
if (File.Exists(fx))
{
    using var r = new BinaryReader(File.OpenRead(fx));
    int n = r.ReadInt32(), nf = r.ReadInt32(), na = r.ReadInt32();
    float[] Read(int k) { var a = new float[k]; Buffer.BlockCopy(r.ReadBytes(4 * k), 0, a, 0, 4 * k); return a; }
    var x = Read(n * nf); var lg = Read(n * na); var v = Read(n);
    double err = 0;
    var sw = Stopwatch.StartNew();
    for (int i = 0; i < n; i++)
    {
        var xi = x[(i * nf)..((i + 1) * nf)];
        var o = probe.Forward(xi, out float vi);
        for (int a = 0; a < na; a++) err = Math.Max(err, Math.Abs(o[a] - lg[i * na + a]));
        err = Math.Max(err, Math.Abs(vi - v[i]));
    }
    Console.WriteLine($"forward vs torch: max abs diff {err:E2} over {n} rows ({sw.Elapsed.TotalMilliseconds / n:F2} ms per row)");
}

var chars = YRulesGame.validCharactersForRandomSelect; var gems = YRulesGame.validGemsForRandomSelect.ToList();
// Optional 5th argument "clientgems": set the engine's gem list as the game client does with the expansion (8 gems),
// to check the bot does not take its one-hot layout from it. Matches still use the 6 training gems.
if (args.Length > 4 && args[4] == "clientgems") { YRulesGame.SetValidGemsForRandomSelect(YGemColorEx.AllAvailable(true)); Console.WriteLine("engine gem list set as in the client: " + string.Join(",", YRulesGame.validGemsForRandomSelect)); }
// Optional "planner=<seconds>,<threads>[,<repeats>]": the planner mode, as in the game; every planned move is checked to be legal and the live game to be left untouched.
{   // the leaf that prices cards by kind: a hand with one more card of a new kind against one more of a kind already held
    var t = Match.Create(new MatchSetup(YRulesGame.validCharactersForRandomSelect[0], YRulesGame.validGemsForRandomSelect[0], YRulesGame.validCharactersForRandomSelect[1], YRulesGame.validGemsForRandomSelect[1], AIDifficulty.Hard, AIDifficulty.Hard, 11));
    var me = t.players[0]; var all = me.Hand.Concat(me.Deck).ToList(); CardInstance Of(int k, int nth) => all.Where(c => StatePrices.Kind(c.data) == k).Skip(nth).FirstOrDefault();
    double With(params CardInstance[] h) { me.Hand.Clear(); me.Hand.AddRange(h.Where(c => c != null)); return StatePrices.Types.Score(t, 0, false); }
    var (b1, b2, dodge) = (Of(0, 0), Of(0, 1), Of(2, 0));
    if (b2 == null || dodge == null) throw new Exception("leaf check: the deck has no two blocks and a dodge");
    double none = With(), one = With(b1), two = With(b1, b2), mix = With(b1, dodge);
    if (Math.Abs(one - none - 2.4) > 1e-9 || Math.Abs(two - one - 1.0) > 1e-9 || Math.Abs(mix - one - 4.2) > 1e-9) throw new Exception($"leaf check: {one - none} {two - one} {mix - one}");
    Console.WriteLine("leaf prices by kind of card: ok");
}
NetPlanner planner = null;
if (args.FirstOrDefault(a => a.StartsWith("planner=")) is { } pa)
{
    var q = pa[8..].Split(','); planner = new NetPlanner { Seconds = double.Parse(q[0], System.Globalization.CultureInfo.InvariantCulture), Threads = int.Parse(q[1]) };
    if (q.Length > 2) planner.Repeats = int.Parse(q[2]);
}
var plans = new List<NetPlanner.Result>(); int illegal = 0, touched = 0;
int wins = 0, done = 0, draws = 0; long decisions = 0; double netMs = 0; int stuck = 0;
var lockObj = new object();
Parallel.For(0, games, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
{
    var rng = new Random(1000 + i);
    int netSeat = i % 2;
    var s = new MatchSetup(chars[rng.Next(chars.Count)], gems[rng.Next(gems.Count)], chars[rng.Next(chars.Count)], gems[rng.Next(gems.Count)],
                           netSeat == 0 ? netLevel : AIDifficulty.Hard, netSeat == 1 ? netLevel : AIDifficulty.Hard, 1 + i);
    var g = Match.Create(s);
    var bot = new NetBot(dir);   // own prune state per game (weights are re-read; fine for a check)
    long dec = 0; double ms = 0; bool bad = false;
    for (int mv = 0; mv < 5000; mv++)
    {
        var d = Actions.Legal(g);
        if (d == null || d.Moves.Count == 0) break;
        string m;
        if (d.Actor == netSeat)
        {
            var t = Stopwatch.GetTimestamp();
            var pick = bot.Choose(g, netSeat, rng);
            ms += Stopwatch.GetElapsedTime(t).TotalMilliseconds; dec++;
            if (pick.Rescue)
            {
                bad = true;   // past the turn budget: the built-in AI finishes the turn, as in training and in the client
                m = BuiltinAgent.Instance.Choose(g, d, rng);
                if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
            }
            else m = pick.Move;
            if (planner != null)
            {
                string before = g.Serialize(); ulong rs = g.randomGen._rng._state;
                var plan = planner.Plan(bot, g, pick, rng.Next());
                if (plan != null)
                {
                    m = plan.Move;
                    lock (lockObj) { plans.Add(plan); if (!d.Moves.Contains(m)) illegal++; if (g.Serialize() != before || g.randomGen._rng._state != rs) touched++; }
                }
            }
        }
        else
        {
            m = BuiltinAgent.Instance.Choose(g, d, rng);
            if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
        }
        bot.Observe(d.Phase, m, d.Actor, g.turnNumber);
        g.HandleMove(m, d.Actor, false, out _);
    }
    int w = g.GetWinnerPlayerIdx();
    lock (lockObj)
    {
        done++; decisions += dec; netMs += ms;
        if (bad) stuck++;
        if (w == netSeat) wins++; else if (w < 0) draws++;
        if (done % 64 == 0) Console.WriteLine($"{done} games: net wins {wins} ({(double)wins / done:F3}), no result {draws}, rescued {stuck}, {netMs / Math.Max(1, decisions):F2} ms per net decision");
    }
});
double p = (double)wins / games;
Console.WriteLine($"net vs Hard AI: {wins}/{games} = {p:F3} +- {Math.Sqrt(p * (1 - p) / games):F3}; no result {draws}; rescued {stuck}; {decisions / (double)games:F0} net decisions per game, {netMs / decisions:F2} ms each");
if (planner != null && plans.Count > 0)
{
    var ms = plans.Select(x => x.Ms).OrderBy(x => x).ToList();
    Console.WriteLine($"planner: {plans.Count} choices ({plans.Count / (double)games:F1} per game), {plans.Count(x => x.Changed) / (double)plans.Count:P1} changed, {plans.Average(x => x.Repeats):F1} repeats, " +
                      $"{plans.Average(x => x.Moves):F0} moves looked ahead; seconds per choice median {ms[ms.Count / 2] / 1000:F2}, 90% {ms[ms.Count * 9 / 10] / 1000:F2}, longest {ms[^1] / 1000:F2}; " +
                      $"{plans.Sum(x => x.Moves) / plans.Sum(x => x.Ms / 1000):F0} moves/s; copies failed {plans.Sum(x => x.Failed)} {plans.FirstOrDefault(x => x.Error != null)?.Error}; illegal {illegal}; live game changed {touched}");
}
