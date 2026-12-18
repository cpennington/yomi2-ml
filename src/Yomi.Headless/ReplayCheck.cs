using System.IO.Compression;
using System.Text;

namespace Yomi.Headless;

/// <summary>
/// Fidelity check against a replay recorded by the real game client.
/// A .replay file is gzip'd UTF-8: 4 header lines, then per step one line of client commands followed
/// by the full serialized game state (log events after the previous step only). Replays do not store the
/// moves, so for each step we try every candidate move on the headless engine starting from the recorded
/// state and require one of them to reproduce the next recorded state exactly.
/// </summary>
public static class ReplayCheck
{
    public static List<YRulesGame> Load(string path, out string[] header)
    {
        using var fs = File.OpenRead(path);
        using var gz = new GZipStream(fs, CompressionMode.Decompress);
        using var sr = new StreamReader(gz, Encoding.UTF8, false, 1024);
        header = new[] { sr.ReadLine(), sr.ReadLine(), sr.ReadLine(), sr.ReadLine() };
        var steps = new List<YRulesGame>();
        var prevLog = new List<LogEvent>();
        while (sr.ReadLine() != null)   // commands line
        {
            var g = new YRulesGame();
            if (g.DeserializeFrom(sr, readUndoStates: true, prevLog) <= 0) break;
            // Player types are not serialized; the client's built-in AI plays as "Yomibot".
            for (int p = 0; p < 2; p++)
                g.players[p].type = header[1 + p].Contains(":Yomibot") ? PlayerType.AI : PlayerType.Local;
            prevLog = new List<LogEvent>(g.log);
            steps.Add(g);
        }
        return steps;
    }

    // Each candidate transforms a copy of the recorded state; returns a label.
    static IEnumerable<Func<YRulesGame, string>> Transitions(YRulesGame rec)
    {
        int actor = Match.Actor(rec);
        if (actor >= 0 && rec.players[actor].type == PlayerType.AI)
        {
            // What the client does for an AI seat: run the AI on a copy, sync its plan effects and RNG, play.
            yield return g =>
            {
                string m = Match.AIMoveLikeClient(g, actor);
                g.HandleMove(m, actor, false, out _);
                return $"P{actor} AI '{m}'";
            };
        }
        foreach (var (m, p) in Candidates(rec))
            yield return g => { g.HandleMove(m, p, false, out _); return $"P{p} '{m}'"; };
        // The client's opener "opponent chart" AI task may have written P1's plan before the human move.
        if (Match.ApplyOpenerOppChartLikeClient(new YRulesGame(rec, includingPreviousComboGameStates: true)))
            foreach (var (m, p) in Candidates(rec))
                yield return g => { Match.ApplyOpenerOppChartLikeClient(g); g.HandleMove(m, p, false, out _); return $"opener-chart, then P{p} '{m}'"; };
        // An AI move computed earlier but not yet played (or returned "") still synced effects/RNG.
        for (int p = 0; p < 2; p++)
        {
            if (rec.players[p].type != PlayerType.AI) continue;
            int ai = p;
            foreach (var (m, mp) in Candidates(rec))
                yield return g => { Match.AIMoveLikeClient(g, ai); g.HandleMove(m, mp, false, out _); return $"P{ai} AI sync, then P{mp} '{m}'"; };
        }
    }

    static IEnumerable<(string move, int player)> Candidates(YRulesGame g)
    {
        yield return ("", 0);
        var d = Actions.Legal(g);
        if (d != null)
        {
            foreach (var m in d.Moves) yield return (m, d.Actor);
            yield return ("timeout", d.Actor);
        }
        // Simultaneous decisions (openers) and moves by the other seat, then cosmetic hand moves.
        for (int p = 0; p < 2; p++)
        {
            var phase = g.phaseStack.Count > 0 ? g.phaseStack[^1] : null;
            if (phase == null) continue;
            string verb = phase.AIMoveCommand(g);
            foreach (var c in phase.GetLegalFor(g, p)) yield return ($"{verb} {c.RankSuit()}", p);
            foreach (var ch in phase.GetChoices(g, p)) yield return (ch, p);
            yield return ("autosort 0", p);
            yield return ("autosort 1", p);
            var hand = g.players[p].Hand;
            for (int i = 0; i < hand.Count; i++)
                for (int j = 0; j < hand.Count; j++)
                    if (i != j) yield return ($"hand {hand[i].RankSuit()} {j}", p);
        }
    }

    public static int Run(string path, bool verbose, bool keepGoing = false)
    {
        int mismatches = 0;
        var steps = Load(path, out var header);
        Console.WriteLine($"{Path.GetFileName(path)}: {steps.Count} recorded states, header [{string.Join(" | ", header)}]");
        var moveStats = new Dictionary<string, int>();
        int matched = 0;
        for (int i = 0; i + 1 < steps.Count; i++)
        {
            string want = steps[i + 1].Serialize();
            string found = null; string closest = null; int closestDiff = int.MaxValue;
            foreach (var t in Transitions(steps[i]))
            {
                var g = new YRulesGame(steps[i], includingPreviousComboGameStates: true);
                string label;
                try { label = t(g); } catch { continue; }
                string got = g.Serialize();
                if (got == want) { found = label; break; }
                int diff = DiffCount(got, want);
                if (diff < closestDiff) { closestDiff = diff; closest = got + "\u0000" + label; }
            }
            if (found != null)
            {
                matched++;
                string kind = found.Contains(" AI '") ? "built-in AI" : found.Contains("AI sync") ? "AI sync + move" : found.Contains("'hand ") ? "hand reorder" : found.EndsWith("''") ? "(empty)" : "human " + found.Split('\'')[1].Split(' ')[0];
                moveStats[kind] = moveStats.GetValueOrDefault(kind) + 1;
                if (verbose) Console.WriteLine($"  step {i,3} -> {i + 1,3}: {found}  [{steps[i].phaseStack[^1].Id()}]");
                continue;
            }
            mismatches++;
            Console.WriteLine($"MISMATCH at step {i} -> {i + 1} (phase {steps[i].phaseStack[^1].Id()}, turn {steps[i].turnNumber}). Closest candidate {closest?.Split('\u0000')[1]}:");
            if (closest != null) PrintDiff(closest.Split('\u0000')[0], want);
            if (!keepGoing)
            {
                Console.WriteLine($"{matched} of {steps.Count - 1} transitions matched before the first mismatch.");
                return 2;
            }
            // Otherwise resynchronize on the recorded state and keep checking later transitions.
        }
        Console.WriteLine($"{matched} of {steps.Count - 1} transitions reproduced exactly, {mismatches} mismatched. " +
                          $"Moves: {string.Join(", ", moveStats.OrderByDescending(k => k.Value).Select(k => $"{k.Key} {k.Value}"))}");
        return mismatches == 0 ? 0 : 2;
    }

    static int DiffCount(string a, string b)
    {
        var la = a.Split('\n'); var lb = b.Split('\n');
        int n = Math.Abs(la.Length - lb.Length);
        for (int i = 0; i < Math.Min(la.Length, lb.Length); i++) if (la[i] != lb[i]) n++;
        return n;
    }

    static void PrintDiff(string got, string want)
    {
        var la = got.Split('\n'); var lb = want.Split('\n');
        string[] names = ["header", "noiseSeed,rngState", "player0", "player1", "comboHits"];
        for (int i = 0; i < Math.Max(la.Length, lb.Length); i++)
        {
            string x = i < la.Length ? la[i] : "<none>", y = i < lb.Length ? lb[i] : "<none>";
            if (x == y) continue;
            string name = i < names.Length ? names[i] : $"line {i}";
            Console.WriteLine($"  [{name}]\n    headless: {x}\n    recorded: {y}");
        }
    }
}
