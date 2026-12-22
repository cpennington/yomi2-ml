using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.Compression;
using System.Text.Json;

namespace Yomi.Headless;

/// <summary>A move-choosing policy for one seat.</summary>
public interface IAgent { string Choose(YRulesGame g, Actions.Decision d, Random rng); }

public sealed class BuiltinAgent : IAgent
{
    public static readonly BuiltinAgent Instance = new();
    // The ported AI (FastAI, same moves as the DLL's, checked by aicheck) unless YOMI_DLL_AI is set.
    static readonly bool dll = Environment.GetEnvironmentVariable("YOMI_DLL_AI") != null;
    public string Choose(YRulesGame g, Actions.Decision d, Random rng) =>
        dll ? Match.AIMove(g, d.Actor) : FastAI.OpenerAI.AIMoveOnCopy(g, d.Actor);
}

public sealed class RandomAgent : IAgent
{
    public static readonly RandomAgent Instance = new();
    public string Choose(YRulesGame g, Actions.Decision d, Random rng) => d.Moves[rng.Next(d.Moves.Count)];
}

/// <summary>
/// Plays many games in parallel and writes one JSON line per game to gzip shards
/// (data/&lt;run&gt;/part-NN.jsonl.gz). A game line holds the setup, seed, result and every decision
/// (actor, legal moves, chosen move). Because the engine is deterministic, (setup, seed, moves) fully
/// reproduces every state; --record obs|state additionally stores the actor's observation or the full
/// serialized engine state at each decision.
/// </summary>
public static class Batch
{
    public sealed record Options(int Games, int Seed0, int Threads, string OutDir, string Record,
                                 string Agent0, string Agent1, Func<int, MatchSetup> SetupFor, int MaxMoves = 5000);

    public static (int games, long decisions, double seconds) Run(Options o)
    {
        Directory.CreateDirectory(o.OutDir);
        var sw = Stopwatch.StartNew();
        long decisions = 0;
        int done = 0;
        var parts = new ConcurrentBag<(GZipStream gz, Utf8JsonWriter w)>();
        var local = new ThreadLocal<(GZipStream gz, Utf8JsonWriter w)>(() =>
        {
            var fs = new FileStream(Path.Combine(o.OutDir, $"part-{Environment.CurrentManagedThreadId:D3}-{Guid.NewGuid().ToString("N")[..6]}.jsonl.gz"), FileMode.CreateNew);
            var gz = new GZipStream(fs, CompressionLevel.Fastest);
            var w = new Utf8JsonWriter(gz);
            parts.Add((gz, w));
            return (gz, w);
        }, trackAllValues: false);

        Parallel.For(0, o.Games, new ParallelOptions { MaxDegreeOfParallelism = o.Threads }, i =>
        {
            int seed = o.Seed0 + i;
            var setup = o.SetupFor(seed);
            var (gz, w) = local.Value;
            long n = PlayAndWrite(setup, o, w);
            w.Flush();
            gz.WriteByte((byte)'\n');
            w.Reset(gz);
            Interlocked.Add(ref decisions, n);
            int d = Interlocked.Increment(ref done);
            if (d % 1000 == 0) Console.Error.WriteLine($"  {d} games, {d / sw.Elapsed.TotalSeconds:F0} games/s");
        });
        foreach (var (gz, w) in parts) { w.Flush(); w.Dispose(); gz.Dispose(); }
        sw.Stop();
        if (MainAgent.Planned > 0) Console.Error.WriteLine($"main planner: {MainAgent.Planned} decisions, {(double)MainAgent.Differ / MainAgent.Planned:P1} changed, {MainAgent.Steps / MainAgent.Planned} moves on copies each");
        return (o.Games, decisions, sw.Elapsed.TotalSeconds);
    }

    public static IAgent AgentFor(string name) => name.ToLowerInvariant() switch
    {
        "random" => RandomAgent.Instance,
        "builtin" or "hard" or "ai" => BuiltinAgent.Instance,
        var x when x == "combo" || x.StartsWith("combo:") => ComboAgent.Parse(x, BuiltinAgent.Instance),
        var x when x == "main" || x.StartsWith("main:") => MainAgent.Parse(x, BuiltinAgent.Instance),
        var x when ScriptedAgent.Styles.Contains(x) => new ScriptedAgent(x),
        _ => throw new ArgumentException($"unknown agent '{name}' (builtin|random|{string.Join("|", ScriptedAgent.Styles)})"),
    };

    /// <summary>Is <paramref name="m"/> in the legal set? Target lists hold one card per rank, so another copy of
    /// the same rank counts as legal for "click" moves.</summary>
    public static bool IsLegal(Actions.Decision d, string m)
    {
        if (d.Moves.Contains(m) || m == "timeout") return true;
        static string Rank(string mv) => mv.Length >= 2 && char.IsDigit(mv[^1]) ? mv[..^1] : mv;
        return m.Contains("click ") && d.Moves.Any(x => x.Contains("click ") && Rank(x) == Rank(m));
    }

    static long PlayAndWrite(MatchSetup s, Options o, Utf8JsonWriter w)
    {
        var agents = new[] { AgentFor(o.Agent0), AgentFor(o.Agent1) };
        var rng = new Random(s.Seed ^ 0x5EED);
        var g = Match.Create(s);
        long n = 0;
        w.WriteStartObject();
        w.WriteNumber("seed", s.Seed);
        w.WriteNumber("version", YRulesGame.GameVersionNum);
        w.WriteStartArray("players");
        for (int p = 0; p < 2; p++)
        {
            w.WriteStartObject();
            w.WriteString("character", p == 0 ? s.C0.ToString() : s.C1.ToString());
            w.WriteString("gem", p == 0 ? s.G0.ToString() : s.G1.ToString());
            w.WriteString("agent", p == 0 ? o.Agent0 : o.Agent1);
            w.WriteEndObject();
        }
        w.WriteEndArray();
        w.WriteStartArray("decisions");
        string error = null;
        try
        {
            for (int i = 0; i < o.MaxMoves; i++)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                string m = agents[d.Actor].Choose(g, d, rng);
                // The built-in AI occasionally returns a move that is not legal (seen once: Menelker in
                // ContinueCombo replaying a card that is no longer in hand), which the engine ignores, so
                // the game would loop forever. Substitute a legal move and record the AI's original choice.
                string illegal = null;
                if (!IsLegal(d, m)) { illegal = m; m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)]; }
                if (m == "") break;
                w.WriteStartObject();
                if (illegal != null) w.WriteString("illegal", illegal);
                w.WriteNumber("p", d.Actor);
                w.WriteString("ph", d.Phase);
                w.WriteNumber("t", g.turnNumber);
                w.WriteStartArray("legal");
                foreach (var x in d.Moves) w.WriteStringValue(x);
                w.WriteEndArray();
                w.WriteString("move", m);
                if (o.Record == "obs")
                {
                    w.WritePropertyName("obs");
                    JsonSerializer.Serialize(w, Observation.For(g, d.Actor));
                }
                else if (o.Record == "state") w.WriteString("state", g.Serialize());
                w.WriteEndObject();
                g.HandleMove(m, d.Actor, false, out _);
                n++;
            }
        }
        catch (Exception ex) { error = ex.GetType().Name + ": " + ex.Message; }
        w.WriteEndArray();
        int winner = Actions.Legal(g) == null ? g.GetWinnerPlayerIdx() : -1;
        w.WriteNumber("winner", winner);
        w.WriteNumber("turns", g.turnNumber);
        w.WriteNumber("life0", g.players[0].life);
        w.WriteNumber("life1", g.players[1].life);
        if (error != null) w.WriteString("error", error);
        w.WriteEndObject();
        return n;
    }
}
