using System.Text;
using System.Text.RegularExpressions;
using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>A move found between two recorded states: the state it was made in, by whom, and the recorded step it leads up to.</summary>
sealed record Made(YRulesGame Before, int Player, string Move, int Step);

/// <summary>
/// The moves of a replay. A .replay holds the full state after each step but not the moves, and one step can hold several (both openers, both confirmations). For every step a search over
/// the legal moves of both players, shortest first, looks for the sequence that turns state i into state i+1. The clocks, the order of the hand and the empty log do not count; the rest
/// (hands, decks, random stream) has to be the same, so a match is the move that was made, or one with exactly the same result.
/// </summary>
static class Matcher
{
    const int MaxDepth = 4, MaxStates = 6000;
    static readonly Regex Clock = new(@"-\d{8}\|Z0([^|]*)", RegexOptions.Compiled);

    /// <summary>The state as text without the clocks and with each hand in rank order (a card is two characters).</summary>
    internal static string Key(YRulesGame g) => Clockless(g.Serialize());

    internal static string Clockless(string state)
    {
        return Clock.Replace(state, m => "|Z0" + string.Concat(Pairs(m.Groups[1].Value).OrderBy(x => x, StringComparer.Ordinal)));   // also in the earlier states a combo keeps for undo
    }

    static readonly Regex Rest = new(@"\|E[^|]*\|C.*$", RegexOptions.Compiled);
    /// <summary>Only what the players have: both players' lines up to their effects, without the counters of the turn. The client sometimes saves a state in the middle of a move, with another phase on
    /// top or a combat not yet written down; there the exact comparison fails though the move is clear.</summary>
    static string Loose(string key) { var l = key.Split('\n'); return l.Length < 4 ? key : Rest.Replace(l[2].TrimEnd('\r'), "") + "\n" + Rest.Replace(l[3].TrimEnd('\r'), ""); }

    static IEnumerable<string> Pairs(string s) { for (int i = 0; i + 1 < s.Length; i += 2) yield return s.Substring(i, 2); }

    /// <summary>What anyone could do now: the mover's legal moves, the other seat's (openers and confirmations are simultaneous), the empty move and a timeout.</summary>
    static IEnumerable<(int player, string move)> Moves(YRulesGame g)
    {
        var seen = new HashSet<(int, string)>();
        var d = Actions.Legal(g);
        if (d != null) foreach (var m in d.Moves) if (seen.Add((d.Actor, m))) yield return (d.Actor, m);
        if (g.phaseStack.Count == 0) yield break;
        var phase = g.phaseStack[^1]; string verb = phase.AIMoveCommand(g);
        for (int p = 0; p < 2; p++)
        {
            foreach (var c in phase.GetLegalFor(g, p)) if (seen.Add((p, $"{verb} {c.RankSuit()}"))) yield return (p, $"{verb} {c.RankSuit()}");
            foreach (var ch in phase.GetChoices(g, p)) if (seen.Add((p, ch))) yield return (p, ch);
        }
        yield return (0, "");
        if (d != null) yield return (d.Actor, "timeout");
    }

    /// <summary>For --diff, after a miss: the moves that came closest and the lines that still differ.</summary>
    internal static string Closest;
    internal static int States;

    static string Difference(string got, string want)
    {
        var a = got.Split('\n'); var b = want.Split('\n'); var sb = new StringBuilder();
        for (int i = 0; i < Math.Max(a.Length, b.Length); i++)
        {
            string x = i < a.Length ? a[i] : "(none)", y = i < b.Length ? b[i] : "(none)";
            if (x != y) sb.Append($"\n    {i} got {x}\n    {i} rec {y}");
        }
        return sb.ToString();
    }

    /// <summary>The moves from state a to state b (loose: compared on what the players have only), or null.</summary>
    internal static List<Made> Find(YRulesGame a, YRulesGame b, int step, bool diff, out bool loose)
    {
        loose = false;
        var m = Find(a, b, step, diff); if (m != null) return m;
        loose = true; if (Loose(Key(a)) == Loose(Key(b))) return new();
        return Find(a, b, step, false, Loose);
    }

    static List<Made> Find(YRulesGame a, YRulesGame b, int step, bool diff, Func<string, string> view = null)
    {
        view ??= x => x;
        Closest = null; int best = int.MaxValue;
        string want = view(Key(b)); if (view(Key(a)) == want) return new();
        var level = new List<(YRulesGame g, List<Made> path)> { (a, new()) }; var seen = new HashSet<string> { Key(a) }; int states = 0;
        for (int depth = 0; depth < MaxDepth && level.Count > 0; depth++)
        {
            var next = new List<(YRulesGame, List<Made>)>();
            foreach (var (g, path) in level)
                foreach (var (p, m) in Moves(g).ToList())
                {
                    if (++states > MaxStates) return null;
                    var c = new YRulesGame(g, includingPreviousComboGameStates: true);
                    try { c.HandleMove(m, p, false, out _); } catch { continue; }
                    string k = Key(c);
                    if (!seen.Add(k)) continue;
                    var to = new List<Made>(path) { new(g, p, m, step) };
                    if (view(k) == want) return to;
                    if (diff)
                    {
                        string x = Difference(k, want); States = states;
                        if (x.Count(z => z == '\n') < best) { best = x.Count(z => z == '\n'); Closest = string.Join("; ", to.Select(z => $"P{z.Player} '{z.Move}'")) + x; }
                    }
                    next.Add((c, to));
                }
            level = next;
        }
        return null;
    }
}
