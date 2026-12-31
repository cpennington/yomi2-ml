// Hidden hands weighed by how their owner has played (OpenerGame.cs, --combat --weigh; read by python/daily_puzzle.py).
using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>
/// What the hidden cards of one player can be. The cards the other player cannot place (the hidden hand and the deck) are shuffled "candidates" times. Every past choice of the owner is then looked at
/// again with the shuffled cards in the places the real ones had at that time, and the shuffle weighs as much as the net was likely to make the move the owner made. Public facts stay as they were:
/// a past choice counts only if every one of today's unplaced cards was hidden then too, so no shuffle changes a card that was seen, and only if its move names none of them. The owner in these games is
/// the same net, so the odds are its own; a small part of even odds is mixed in, so that one odd move cannot rule a hand out.
/// </summary>
sealed class HandWeights
{
    internal sealed record Past(YRulesGame State, int Actor, string Phase, string Move);
    internal static readonly string[] Kinds = ["attack", "reversal", "throw", "dodge", "block"];
    const double Even = 0.03;

    readonly YRulesGame g; readonly int owner, hidden; readonly Random rng;
    readonly List<CardInstance> known = new(), slots = new();   // the hand cards the other player knows; the unplaced cards, those in the hand first
    readonly CardInstance[][] shuffles; readonly double[] weight;   // [candidate][slot]; weights add up to 1
    public int Used { get; }        // past choices looked at
    public double Effective => 1 / weight.Sum(w => w * w);   // how many evenly weighed candidates these are worth

    static string Id(CardInstance c) => c.PlayerIdxRankSuit(false);

    public HandWeights(NetBot.NetBot net, YRulesGame g, int owner, List<Past> past, int candidates, Random rng)
    {
        this.g = g; this.owner = owner; this.rng = rng; var p = g.players[owner];
        var seen = p.revealedHandCards.Select(Id).ToList();
        foreach (var c in p.Hand) if (seen.Remove(Id(c))) known.Add(c); else slots.Add(c);
        hidden = slots.Count; slots.AddRange(p.Deck);
        shuffles = Enumerable.Range(0, candidates).Select(_ => Shuffled(slots)).ToArray();
        var log = new double[candidates]; var place = slots.Select((c, i) => (c, i)).ToDictionary(x => Id(x.c), x => x.i);
        foreach (var x in past.Where(x => x.Actor == owner && Counts(x, place)))
        {
            Used++; int action = net.Encoder.ActionOf(x.Move);
            for (int k = 0; k < candidates; k++)
            {
                OpenerGame.Clock.Hold();
                var c = x.State.Clone(); var q = c.players[owner];
                foreach (var zone in new[] { q.Hand, q.Deck }) for (int i = 0; i < zone.Count; i++) if (place.TryGetValue(Id(zone[i]), out int at)) zone[i] = shuffles[k][at];
                c.UpdateCachedLegalCards(); var d = Actions.Legal(c); double odds = 0; int n = 1;
                if (d != null && d.Actor == owner && d.Phase == x.Phase && d.Moves.Count > 0)
                {
                    var all = net.Odds(c, d); n = Math.Max(1, all.Count); odds = all.Where(o => net.Encoder.ActionOf(o.Move) == action).Sum(o => o.Prob);
                }
                log[k] += Math.Log((1 - Even) * odds + Even / n);
            }
        }
        double top = log.Max(); weight = log.Select(l => Math.Exp(l - top)).ToArray(); double sum = weight.Sum(); for (int k = 0; k < candidates; k++) weight[k] /= sum;
    }

    bool Counts(Past x, Dictionary<string, int> place)
    {
        var q = x.State.players[owner]; if (!q.Hand.Any(c => place.ContainsKey(Id(c)))) return false;
        if (q.revealedHandCards.Any(c => place.ContainsKey(Id(c)))) return false;
        if (q.Hand.Concat(q.Deck).Count(c => place.ContainsKey(Id(c))) != place.Count) return false;
        int cards = x.Move.IndexOf(' '); return cards < 0 || !slots.Any(c => x.Move.IndexOf(c.RankSuit(), cards, StringComparison.Ordinal) >= 0);
    }

    CardInstance[] Shuffled(IEnumerable<CardInstance> from)
    {
        var a = from.ToArray(); for (int i = a.Length - 1; i > 0; i--) { int j = rng.Next(i + 1); (a[i], a[j]) = (a[j], a[i]); }
        return a;
    }

    /// <summary>n copies of the game with the owner's hidden cards drawn by weight (evenly spaced draws, so a likely hand comes up about as often as it should), in random order.</summary>
    public YRulesGame[] Deals(int n)
    {
        var pick = new int[n]; double at = rng.NextDouble() / n, sum = weight[0]; int k = 0;
        for (int i = 0; i < n; i++) { while (sum < at + (double)i / n && k < weight.Length - 1) sum += weight[++k]; pick[i] = k; }
        for (int i = n - 1; i > 0; i--) { int j = rng.Next(i + 1); (pick[i], pick[j]) = (pick[j], pick[i]); }
        return pick.Select(x =>
        {
            var c = g.Clone(); var p = c.players[owner];
            p.Hand.Clear(); p.Hand.AddRange(known); p.Hand.AddRange(shuffles[x].Take(hidden)); p.Deck.Clear(); p.Deck.AddRange(Shuffled(shuffles[x].Skip(hidden)));
            c.UpdateCachedLegalCards(); return c;
        }).ToArray();
    }

    /// <summary>The number of the kind in Kinds, or -1. A reversal is an attack or throw above speed 10.</summary>
    internal static int Kind(CardData d) => d.type switch
    {
        CardType.Attack => d.speed > 10 ? 1 : 0, CardType.Throw => d.speed > 10 ? 1 : 2, CardType.Dodge => 3,
        CardType.LowBlock or CardType.HighBlock or CardType.FullBlock => 4, _ => -1,
    };

    /// <summary>The hand card an opening move plays, or null.</summary>
    internal static CardInstance CardOf(string move, List<CardInstance> hand) => move.StartsWith("play ") ? hand.FirstOrDefault(c => move.IndexOf(c.RankSuit(), 5, StringComparison.Ordinal) == 5) : null;

    /// <summary>The chance that at least one hidden hand card is of the kind: by counting the unplaced cards, and by weight.</summary>
    (double Count, double Read) Holds(int kind)
    {
        int n = slots.Count, other = slots.Count(c => Kind(c.data) != kind); double none = 1;
        for (int i = 0; i < hidden; i++) none *= Math.Max(0, other - i) / (double)(n - i);
        return (1 - none, shuffles.Select((s, k) => s.Take(hidden).Any(c => Kind(c.data) == kind) ? weight[k] : 0).Sum());
    }

    /// <summary>The position as both players see it, with cards as the replay site's keys. Seats: 0 the mover, 1 the other player.</summary>
    internal static object Board(YRulesGame g, int mover, HandWeights[] weights, YRulesGame[,] deals, List<string>[][] moves)
    {
        var kinds = new SortedDictionary<string, string>(StringComparer.Ordinal);
        string Key(CardInstance c) { if (c == null) return null; string k = CardNames.Key(c.data); int n = Kind(c.data); kinds[k] = n < 0 ? "ability" : Kinds[n]; return k; }
        string[] Keys(IEnumerable<CardInstance> cs) => cs.Select(Key).ToArray();
        var seats = new[] { mover, 1 - mover }.Select((o, s) =>
        {
            var p = g.players[o]; var w = weights[s]; int n = moves[s].Length;
            var hands = Enumerable.Range(0, n).Select(h => (s == 0 ? deals[h, 0] : deals[0, h]).players[o].Hand).ToArray();
            return new
            {
                character = CardNames.Section(p.character), gem = p.gemColor.ToString(), p.life, meter = p.superMeter, kd = p.isKnockedDown, edge = p.hasTheEdgeForCombats > 0, p.effects,
                known = Keys(w.known), discard = Keys(p.Discard), ongoing = Keys(p.Ongoing.Concat(p.ItemCards)), w.hidden, unplaced = Keys(w.slots),
                hold = Enumerable.Range(0, Kinds.Length).Select(w.Holds).Select(x => new[] { Math.Round(x.Count, 4), Math.Round(x.Read, 4) }), used = w.Used, effective = Math.Round(w.Effective, 1),
                hands = hands.Select(Keys), cards = moves[s].Select((ms, h) => ms.Select(m => Key(CardOf(m, hands[h])))),
            };
        }).ToArray();
        var history = g.log.Where(e => e.type == LogEventType.Combat && e.cards is { Count: >= 2 }).Select(e => new { cards = new[] { Key(e.cards[mover]), Key(e.cards[1 - mover]) }, winner = e.playerIdx == mover ? 0 : e.playerIdx == 1 - mover ? 1 : -1 }).ToArray();
        return new { seats, history, storm = g.gemStormActiveTurns > 0 ? g.gemStormActiveColor.ToString() : null, kinds };
    }
}
