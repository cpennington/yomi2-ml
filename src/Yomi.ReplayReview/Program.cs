// What the net would have done in a recorded game, and why (docs/replay-review.md).
//
//   Yomi.ReplayReview <file.replay> --net data/netbot/T-r8 --player <0|1|name> [--out review.json] [--repeats 48] [--threads 3]
//   Yomi.ReplayReview <file.replay>... --net data/netbot/T-r8 --odds <file.jsonl>   only the odds, for both players of every game (OddsOnly.cs)
//   Yomi.ReplayReview --net data/netbot/T-r14 --endgame <file.jsonl> [--games 60] [--lives 40,25,12]   how many legal sequences the last turns have (EndgameCount.cs)
//   Yomi.ReplayReview --net data/netbot/T-r14 --combat <file.jsonl> [--also data/netbot/U-r7,data/netbot/T-r8@1.5] [--games 60] [--hands 12] [--seed 0] [--odds-only] [--train] [--weigh 1000]   the table of every pair of opening cards of one combat (OpenerGame.cs)
//   Yomi.ReplayReview <file.replay>... --moves [--diff]      only check how many steps the move search explains
//
// The output is derived from the game and from a player's match: keep it out of the repository.
using System.Text.Json;
using Yomi.Headless;
using Yomi.NetBot;
using Yomi.ReplayReview;

string Opt(string name, string or) { int i = Array.IndexOf(args, name); return i >= 0 && i + 1 < args.Length ? args[i + 1] : or; }
Review.LevelSeed = int.Parse(Opt("--seed", "0"));
bool diff = args.Contains("--diff");
string root = AppContext.BaseDirectory;
while (!File.Exists(Path.Combine(root, "yomi2.sln"))) root = Path.GetDirectoryName(root)!;
OpenerGame.Clock.Pause = Path.Combine(root, "data", "full", "PAUSE");
string netDir = Opt("--net", null);
var bot = netDir != null ? new NetBot(netDir) : null;   // before the encoder's static switches are read
Engine.Init(Path.Combine(root, "dumps"));

if (args.Contains("--endgame"))   // how large the last turns of a game are (EndgameCount.cs)
{
    using var o = new StreamWriter(Opt("--endgame", null));
    new EndgameCount(bot, int.Parse(Opt("--states", "200000")), double.Parse(Opt("--seconds", "60"), System.Globalization.CultureInfo.InvariantCulture))
        .Run(o, int.Parse(Opt("--games", "60")), Opt("--lives", "40,25,12").Split(',').Select(int.Parse).ToArray(), int.Parse(Opt("--threads", "3")), double.Parse(Opt("--minutes", "20"), System.Globalization.CultureInfo.InvariantCulture));
    return;
}

if (args.Contains("--combat"))   // one combat as a game of its own (OpenerGame.cs); @1.5 is a net at that temperature
{
    var inv = System.Globalization.CultureInfo.InvariantCulture; var nets = new List<(string, NetBot)> { (Path.GetFileName(netDir.TrimEnd('/', '\\')), bot) };
    foreach (string x in Opt("--also", "").Split(',', StringSplitOptions.RemoveEmptyEntries))
    {
        var at = x.Split('@'); var b = new NetBot(at[0]); if (at.Length > 1) b.Temperature = float.Parse(at[1], inv);
        nets.Add((Path.GetFileName(at[0].TrimEnd('/', '\\')) + (at.Length > 1 ? "@" + at[1] : ""), b));
    }
    using var o = new StreamWriter(Opt("--combat", null));
    new OpenerGame(nets, int.Parse(Opt("--hands", "12")), Review.LevelSeed, args.Contains("--odds-only"), args.Contains("--train"), int.Parse(Opt("--weigh", "0"))).Run(o, int.Parse(Opt("--games", "60")), int.Parse(Opt("--threads", "3")), double.Parse(Opt("--minutes", "20"), inv));
    return;
}

using var oddsOut = args.Contains("--odds") ? new StreamWriter(Opt("--odds", null)) : null;   // the odds alone, for both players
foreach (var f in args.Where(a => a.EndsWith(".replay")))
{
    var steps = ReplayCheck.Load(f, out var header); int exact = 0, near = 0; var miss = new List<string>(); var moves = new List<Made>();
    for (int i = 0; i + 1 < steps.Count; i++)
    {
        var m = Matcher.Find(steps[i], steps[i + 1], i + 1, diff, out bool loose);
        if (m == null)
        {
            miss.Add($"{i}:{steps[i].phaseStack[^1].Id()}");
            if (diff) Console.WriteLine($"--- step {i}, {Matcher.States} states, closest {Matcher.Closest}");
            continue;
        }
        if (loose) near++; else exact++;
        moves.AddRange(m);
    }
    Console.WriteLine($"{exact} steps explained exactly, {near} nearly, {miss.Count} not ({string.Join(" ", miss)}) of {steps.Count - 1}   {Path.GetFileName(f)}");
    if (bot == null) continue;
    if (oddsOut != null)
    {
        int wrote = OddsOnly.Write(oddsOut, Path.GetFileNameWithoutExtension(f), new[] { header[1].Split(':')[1], header[2].Split(':')[1] }, moves, bot, steps[0].players.Any(p => p.gemColor.ToString() is "Orange" or "Diamond"));
        Console.WriteLine($"  {wrote} choices"); oddsOut.Flush(); continue;
    }

    string who = Opt("--player", "0"); int player = who is "0" or "1" ? int.Parse(who) : header[1].Contains(":" + who + ":") ? 0 : header[2].Contains(":" + who + ":") ? 1 : throw new ArgumentException($"no player {who} in {f}");
    var review = new Review(bot, int.Parse(Opt("--repeats", "48")), int.Parse(Opt("--threads", "3"))); var clock = System.Diagnostics.Stopwatch.StartNew();
    var list = Review.Choices(moves, player).Select(x => review.Look(x.made, x.first, x.answer)).Where(x => x != null).ToList();
    var gems = steps[0].players.Select(p => p.gemColor.ToString()).ToArray();
    var doc = new { format = "yomi-review/1", net = Path.GetFileName(netDir.TrimEnd('/', '\\')), player, steps = steps.Count - 1, explained = exact + near, unknownGem = gems.Any(x => x is "Orange" or "Diamond"), repeats = int.Parse(Opt("--repeats", "48")), decisions = list };
    string path = Opt("--out", null) ?? Path.ChangeExtension(f, ".review.json");
    File.WriteAllText(path, JsonSerializer.Serialize(doc, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase, DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull }));
    Console.WriteLine($"{list.Count} decisions of player {player} ({list.Count(x => x.Combat)} combat cards) in {clock.Elapsed.TotalSeconds:F0} s; the net's favorite {list.Count(x => x.ChosenRank == 0)}, under 5% {list.Count(x => x.ChosenProb < 0.05)}: {path}");
    if (diff) foreach (var (why, n) in Review.Lost.OrderByDescending(x => x.Value)) Console.WriteLine($"  {n} copies: {why}");
}
