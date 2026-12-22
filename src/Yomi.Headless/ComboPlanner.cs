using System.Globalization;

namespace Yomi.Headless;

/// <summary>
/// Exact combo planner (rules-review idea 3): after a won combat the combo is a one-player choice, so every line of play is listed on copies of the game and the best final state is picked.
/// Combo decisions are phases 31 (continue the combo) and 32 (pump or follow-up). A line ends at the first decision that is neither, usually the next turn's first one, so turn-start draws
/// such as Setsuki's 4 cards are in the state that is scored. Score in life points: life difference, plus a price per card and per meter for each side, a knockdown and the edge
/// (docs/results/2026-12-20-ledger.md); a won or lost game counts +-1000. The copies have the cards the player cannot see redrawn (OpenerSearch.Determinize), so nothing hidden is used.
/// All other decisions go to the inner agent. Agent names: "combo" (the ledger's prices), "combo:damage" (life only), "combo:hand,meter,knockdown,edge" (own prices).
/// </summary>
public sealed class ComboAgent(IAgent inner, double hand, double meter, double knockdown, double edge) : IAgent
{
    const int MaxNodes = 3000;
    /// <summary>Totals over all planners of the process, for the measurement: decisions planned, moves tried, lines cut off by MaxNodes, choices that differ from the inner agent's.</summary>
    public static long Planned, Nodes, Cut, Differ;

    public static ComboAgent Parse(string name, IAgent inner)
    {
        string a = name.Contains(':') ? name[(name.IndexOf(':') + 1)..] : "2.0,2.5,9.9,4.5";
        var p = a == "damage" ? new double[4] : a.Split(',').Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        if (p.Length != 4) throw new ArgumentException($"combo planner prices '{a}': need hand,meter,knockdown,edge");
        return new ComboAgent(inner, p[0], p[1], p[2], p[3]);
    }

    public static bool IsCombo(Actions.Decision d) => d.Phase is "31" or "32";

    public string Choose(YRulesGame g, Actions.Decision d, Random rng) => Plan(g, d, inner.Choose(g, d, rng));

    /// <summary>The planned move for a combo decision; <paramref name="base_"/> (another player's choice) for every other decision and on ties.</summary>
    public string Plan(YRulesGame g, Actions.Decision d, string base_)
    {
        if (!IsCombo(d) || d.Actor != d.Target || d.Moves.Count < 2) return base_;
        var root = OpenerSearch.Determinize(g, d.Actor, new Random(unchecked(g.turnNumber * 7919 + g.players[0].life * 131 + g.players[1].life)));
        int left = MaxNodes; string best = null; double bv = double.NegativeInfinity;
        foreach (var m in Options(d))
        {
            double v = After(root, d, m, ref left);
            if (v > bv + 1e-9 || (m == base_ && v > bv - 1e-9)) { bv = v; best = m; }   // ties go to the inner agent's move
        }
        Interlocked.Increment(ref Planned); Interlocked.Add(ref Nodes, MaxNodes - left);
        if (left <= 0) Interlocked.Increment(ref Cut);
        if (best == null) return base_;
        if (best != base_) Interlocked.Increment(ref Differ);
        return best;
    }

    static IEnumerable<string> Options(Actions.Decision d) => d.Moves.Where(m => m is not ("c_undo" or "c_cancel"));

    double After(YRulesGame g, Actions.Decision d, string move, ref int left)
    {
        if (left-- <= 0) return double.NegativeInfinity;
        int me = d.Actor;
        var c = new YRulesGame(g, false, false);
        try { c.HandleMove(move, me, false, out _); } catch { return double.NegativeInfinity; }
        var e = Actions.Legal(c);
        if (e == null || e.Moves.Count == 0 || e.Actor != me || !IsCombo(e)) return Score(c, me, e == null);
        double best = double.NegativeInfinity;
        foreach (var m in Options(e)) best = Math.Max(best, After(c, e, m, ref left));
        return best;
    }

    /// <summary>The state in life points for <paramref name="me"/>; a finished game counts plus or minus <paramref name="win"/>.</summary>
    internal double Score(YRulesGame c, int me, bool over, double win = 1000)
    {
        if (over) { try { return c.GetWinnerPlayerIdx() == me ? win : -win; } catch { } }
        return Side(c.players[me]) - Side(c.players[1 - me]) + (c.players[1 - me].isKnockedDown ? knockdown : 0) - (c.players[me].isKnockedDown ? knockdown : 0);
    }

    double Side(YPlayer p) => p.life + hand * p.Hand.Count + meter * p.superMeter + edge * p.hasTheEdgeForCombats;
}
