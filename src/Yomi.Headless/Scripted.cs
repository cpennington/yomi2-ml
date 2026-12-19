namespace Yomi.Headless;

/// <summary>
/// Simple hand-written play styles for fuzzing the engine and as weak, predictable baselines.
/// Each style only changes how card moves are chosen; any other decision is uniform random over the
/// legal moves, skipping c_undo / c_cancel when something else is available.
///
/// Styles:
///   aggro   openers: highest-damage attack, else throw. Combos: highest-damage card.
///   block   openers: a block or dodge if any, else random.
///   throw   openers: a throw if any, else highest-damage attack.
///   greedy  every card choice: highest damage (ties: fastest). Openers included.
///   speed   openers: fastest attack. Combos: highest damage.
/// </summary>
public sealed class ScriptedAgent : IAgent
{
    public static readonly string[] Styles = ["aggro", "block", "throw", "greedy", "speed"];
    readonly string style;
    public ScriptedAgent(string style)
    {
        if (!Styles.Contains(style)) throw new ArgumentException($"unknown style '{style}'");
        this.style = style;
    }

    public string Choose(YRulesGame g, Actions.Decision d, Random rng)
    {
        var phase = g.phaseStack[^1];
        bool opener = phase.IsOpenerPhase();
        var cards = new List<(string move, CardData c)>();
        foreach (var m in d.Moves)
        {
            var c = CardOf(g, d.Target, m);
            if (c != null) cards.Add((m, c));
        }
        string pick = null;
        if (cards.Count > 0)
        {
            static int Dmg(CardData c) => c.type is CardType.Attack or CardType.Throw ? c.damage : -1;
            var attacks = cards.Where(x => x.c.type == CardType.Attack).ToList();
            var throws = cards.Where(x => x.c.type == CardType.Throw).ToList();
            var defs = cards.Where(x => x.c.type is CardType.LowBlock or CardType.HighBlock or CardType.FullBlock or CardType.Dodge).ToList();
            (string, CardData)? Best(IEnumerable<(string move, CardData c)> xs) =>
                xs.OrderByDescending(x => Dmg(x.c)).ThenByDescending(x => x.c.speed).Select(x => ((string, CardData)?)x).FirstOrDefault();
            (string, CardData)? Fastest(IEnumerable<(string move, CardData c)> xs) =>
                xs.OrderByDescending(x => x.c.speed).ThenByDescending(x => Dmg(x.c)).Select(x => ((string, CardData)?)x).FirstOrDefault();

            pick = style switch
            {
                "greedy" => Best(cards)?.Item1,
                "aggro" when opener => (Best(attacks) ?? Best(throws))?.Item1,
                "aggro" => Best(cards)?.Item1,
                "block" when opener => defs.Count > 0 ? defs[rng.Next(defs.Count)].move : null,
                "throw" when opener => (throws.Count > 0 ? throws[0] : Best(attacks))?.Item1,
                "speed" when opener => Fastest(attacks)?.Item1,
                "speed" => Best(cards)?.Item1,
                _ => null,
            };
        }
        if (pick != null) return pick;
        var pool = d.Moves.Where(m => !m.EndsWith("c_undo") && !m.EndsWith("c_cancel")).ToList();
        if (pool.Count == 0) pool = d.Moves;
        return pool[rng.Next(pool.Count)];
    }

    /// <summary>The card a "play XY" / "click XY" move names, looked up in the target's zones, then the other player's.</summary>
    public static CardData CardOf(YRulesGame g, int target, string move)
    {
        int sp = move.LastIndexOf(' ');
        if (sp < 0 || sp + 2 > move.Length) return null;
        string verb = move[..sp];
        if (!verb.EndsWith("play") && !verb.EndsWith("click")) return null;
        string rs = move[(sp + 1)..];
        if (!int.TryParse(rs[1..], out int suit)) return null;
        Rank rank;
        try { rank = RankEx.FromCharacter(rs[0]); } catch { return null; }
        foreach (int p in new[] { target, 1 - target })
        {
            var pl = g.players[p];
            var zone = pl.FindCardZone(rank, suit, out int idx);
            if (zone != CardZone.None) return pl.zones[(int)zone][idx].data;
        }
        return null;
    }
}
