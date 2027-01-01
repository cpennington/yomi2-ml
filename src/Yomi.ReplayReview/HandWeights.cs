// Hidden hands weighed by how their owner has played (OpenerGame.cs, --combat --weigh; read by python/daily_puzzle.py).
using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>
/// What the hidden cards of one player can be. The cards the other player cannot place (the hidden hand and the deck) are shuffled "candidates" times. Every past choice of the owner is then looked at
/// again with the shuffled cards in the places the real ones had at that time, and the shuffle weighs as much as the net was likely to make the move the owner made. Public facts stay as they were:
/// a past choice counts only if every one of today's unplaced cards was hidden then too, so no shuffle changes a card that was seen, and only if its move names none of them. The owner in these games is
/// the same net, so the odds are its own; a small part of even odds is mixed in, so that one odd move cannot rule a hand out.
/// Some characters keep hidden cards elsewhere. River in a stance plays five public cards from Hand while the normal hand waits in RiverStanceCards (its known cards in the tag BK): that hand is then the
/// hidden one. Dragon Midori keeps the human hand and deck in the tags HH (known: HK) and HD, which are redrawn evenly. A card Bigby's injunction put at the bottom of the deck stays there.
/// </summary>
sealed class HandWeights
{
    internal sealed record Past(YRulesGame State, int Actor, string Phase, string Move);
    internal static readonly string[] Kinds = ["attack", "reversal", "throw", "dodge", "block"];
    const double Even = 0.03;

    readonly YRulesGame g; readonly int owner, hidden; readonly Random rng;
    readonly List<CardInstance> known = new(), slots = new();   // the hand cards the other player knows; the unplaced cards, those in the hand first
    readonly List<CardInstance> bottom = new();   // cards at the bottom of the deck that both players know, the lowest first
    readonly bool stance; readonly Dictionary<string, CardInstance> human = new();   // the hidden hand is the one a stance sets aside; Midori's human cards by RankSuit
    readonly int under;   // cards at the bottom of the human deck that both players know
    readonly CardInstance[][] shuffles; readonly double[] weight;   // [candidate][slot]; weights add up to 1
    public int Used { get; }        // past choices looked at
    public double Effective => 1 / weight.Sum(w => w * w);   // how many evenly weighed candidates these are worth

    static string Id(CardInstance c) => c.PlayerIdxRankSuit(false);
    internal static bool Stance(YPlayer p) => p.effects.Contains("FS") || p.effects.Contains("HS");
    static bool StanceCard(CardInstance c) => c.data.rank.ToString().StartsWith("River_");
    /// <summary>The cards a tag lists (RankSuit is two characters long).</summary>
    static List<string> Listed(YPlayer p, string tag) => p.effects.Where(e => e.StartsWith(tag, StringComparison.Ordinal)).SelectMany(e => e[tag.Length..].Chunk(2).Select(x => new string(x))).ToList();
    static void List(YPlayer p, string tag, IEnumerable<string> cards) { int i = p.effects.FindIndex(e => e.StartsWith(tag, StringComparison.Ordinal)); if (i >= 0) p.effects[i] = tag + string.Concat(cards); }

    public double Power { get; } = 1;   // below 1 the weights were evened out

    /// <summary>least: if the candidates are worth fewer even ones than this, every weight is raised to one power below 1, the highest that leaves that many (0 would be counting cards).</summary>
    public HandWeights(NetBot.NetBot net, YRulesGame g, int owner, List<Past> past, int candidates, Random rng, double least = 0)
    {
        this.g = g; this.owner = owner; this.rng = rng; var p = g.players[owner];
        stance = Stance(p); var seen = stance ? Listed(p, "BK") : p.revealedHandCards.Select(Id).ToList();
        foreach (var c in stance ? p.RiverStanceCards.Where(c => !StanceCard(c)) : p.Hand) if (seen.Remove(stance ? c.RankSuit() : Id(c))) known.Add(c); else slots.Add(c);
        bottom.AddRange(p.Deck.Take(Under(past, p, p.Deck.Select(c => c.RankSuit()).ToList())));
        if (p.character == YCharacter.DragonMidori)
        {
            var before = past.Select(x => x.State.players[owner]).Where(q => q.character != p.character).ToList(); foreach (var q in before) foreach (var c in q.Hand.Concat(q.Deck).Concat(q.Discard)) human[c.RankSuit()] = c;
            if (before.Count > 0) under = Under(past, before[^1], Listed(p, "HD"));
        }
        hidden = slots.Count; slots.AddRange(p.Deck.Skip(bottom.Count));
        shuffles = Enumerable.Range(0, candidates).Select(_ => Shuffled(slots)).ToArray();
        var log = new double[candidates]; var place = slots.Select((c, i) => (c, i)).ToDictionary(x => Id(x.c), x => x.i);
        foreach (var x in past.Where(x => x.Actor == owner && Counts(x, place)))
        {
            Used++; int action = net.Encoder.ActionOf(x.Move);
            for (int k = 0; k < candidates; k++)
            {
                OpenerGame.Clock.Hold();
                var c = x.State.Clone(); var q = c.players[owner];
                foreach (var zone in new[] { q.Hand, q.Deck, q.RiverStanceCards }) for (int i = 0; i < zone.Count; i++) if (place.TryGetValue(Id(zone[i]), out int at)) zone[i] = shuffles[k][at];
                c.UpdateCachedLegalCards(); var d = Actions.Legal(c); double odds = 0; int n = 1;
                if (d != null && d.Actor == owner && d.Phase == x.Phase && d.Moves.Count > 0)
                {
                    var all = net.Odds(c, d); n = Math.Max(1, all.Count); odds = all.Where(o => net.Encoder.ActionOf(o.Move) == action).Sum(o => o.Prob);
                }
                log[k] += Math.Log((1 - Even) * odds + Even / n);
            }
        }
        double top = log.Max(); double[] At(double power) { var w = log.Select(l => Math.Exp(power * (l - top))).ToArray(); double sum = w.Sum(); return w.Select(x => x / sum).ToArray(); }
        weight = At(1);
        if (Effective < Math.Min(least, candidates))
        {
            double low = 0, high = 1;
            for (int i = 0; i < 30; i++) { double mid = (low + high) / 2; weight = At(mid); if (Effective < least) high = mid; else low = mid; }
            Power = low; weight = At(low);
        }
    }

    /// <summary>How many cards at the bottom of a deck (listed from there) the other player put there by injunction, since the last reshuffle and in the same form: dragon and human cards share names.</summary>
    int Under(List<Past> past, YPlayer form, List<string> deck)
    {
        int n = 0;
        foreach (var x in past.Where(x => x.Phase == YPhase_Injunction.Id_() && x.Actor != owner).Reverse())   // the last one is the lowest
        {
            var q = x.State.players[owner];
            if (q.character == form.character && q.reshuffledDeckTimes == form.reshuffledDeckTimes && n < deck.Count && x.Move == "click " + deck[n]) n++;
        }
        return n;
    }

    bool Counts(Past x, Dictionary<string, int> place)
    {
        var q = x.State.players[owner]; if (q.character != g.players[owner].character) return false;   // Dragon Midori's cards share their names with the human ones
        if (!q.Hand.Concat(q.RiverStanceCards).Any(c => place.ContainsKey(Id(c)))) return false;
        var shown = Listed(q, "BK"); if (q.revealedHandCards.Any(c => place.ContainsKey(Id(c))) || q.RiverStanceCards.Any(c => place.ContainsKey(Id(c)) && shown.Contains(c.RankSuit()))) return false;
        if (q.Hand.Concat(q.Deck).Concat(q.RiverStanceCards).Count(c => place.ContainsKey(Id(c))) != place.Count) return false;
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
            var hand = stance ? p.RiverStanceCards : p.Hand; hand.RemoveAll(q => !stance || !StanceCard(q)); hand.AddRange(known); hand.AddRange(shuffles[x].Take(hidden));
            p.Deck.Clear(); p.Deck.AddRange(bottom); p.Deck.AddRange(Shuffled(shuffles[x].Skip(hidden)));
            if (human.Count > 0)
            {
                var held = Listed(p, "HH"); var shown = Listed(p, "HK").Where(held.Remove).ToList(); var deck = Listed(p, "HD"); var rest = held.Concat(deck.Skip(under)).ToArray();
                for (int i = rest.Length - 1; i > 0; i--) { int j = rng.Next(i + 1); (rest[i], rest[j]) = (rest[j], rest[i]); }
                List(p, "HH", shown.Concat(rest.Take(held.Count))); List(p, "HD", deck.Take(under).Concat(rest.Skip(held.Count)));
            }
            c.UpdateCachedLegalCards(); return c;
        }).ToArray();
    }

    /// <summary>Puts the hidden cards of a dealt player into another copy of the same state.</summary>
    internal static void Put(YPlayer from, YPlayer to)
    {
        foreach (var (a, b) in new[] { (from.Hand, to.Hand), (from.Deck, to.Deck), (from.RiverStanceCards, to.RiverStanceCards) }) { b.Clear(); b.AddRange(a); }
        to.effects.Clear(); to.effects.AddRange(from.effects);
    }

    /// <summary>Why this combat is no guess between two players with hidden hands, or null.</summary>
    internal static string NoGuess(YRulesGame g) =>
        g.players.Any(p => p.effects.Any(e => e.StartsWith("MC1"))) ? "one player picks both cards" :
        g.players.Any(p => p.effects.Any(e => e.StartsWith("TK") && e.Length > 3)) ? "a known card is in the hand or on top of the deck" : null;

    /// <summary>The cards a player has set aside: River's normal hand in a stance, Dragon Midori's human hand.</summary>
    IEnumerable<CardInstance> Aside(YPlayer p) => stance ? p.RiverStanceCards.Where(c => !StanceCard(c)) : Listed(p, "HH").Select(x => human.GetValueOrDefault(x)).Where(c => c != null);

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

    /// <summary>For the quality of the weights: the chances of Holds for every kind, and whether the real hidden hand has one.</summary>
    internal object Check() => new { used = Used, effective = Math.Round(Effective, 1), power = Math.Round(Power, 3), hold = Enumerable.Range(0, Kinds.Length).Select(Holds).Select(x => new[] { Math.Round(x.Count, 4), Math.Round(x.Read, 4) }),
        real = Enumerable.Range(0, Kinds.Length).Select(k => slots.Take(hidden).Any(c => Kind(c.data) == k)) };

    /// <summary>The position as both players see it, with cards as the replay site's keys. Seats: 0 the mover, 1 the other player.</summary>
    internal static object Board(YRulesGame g, int mover, HandWeights[] weights, YRulesGame[,] deals, List<string>[][] moves)
    {
        var kinds = new SortedDictionary<string, string>(StringComparer.Ordinal);
        string Key(CardInstance c) { if (c == null) return null; string k = CardNames.Key(c.data); int n = Kind(c.data); kinds[k] = n < 0 ? "ability" : Kinds[n]; return k; }
        string Shown(LogEvent e, int o) { string k = Key(e.cards[o]); return k != null && e.switchedToBottomMove is { } side && side[o] ? k.Replace("/Special_", "/Quince_Special_") + "_Bottom" : k; }   // Quince's other side
        string[] Keys(IEnumerable<CardInstance> cs) => cs.Select(Key).ToArray();
        var seats = new[] { mover, 1 - mover }.Select((o, s) =>
        {
            var p = g.players[o]; var w = weights[s]; int n = moves[s].Length;
            var dealt = Enumerable.Range(0, n).Select(h => (s == 0 ? deals[h, 0] : deals[0, h]).players[o]).ToArray(); var hands = dealt.Select(q => q.Hand).ToArray();
            var shown = Listed(p, "HK");
            return new
            {
                character = CardNames.Section(p.character), gem = p.gemColor.ToString(), p.life, meter = p.superMeter, kd = p.isKnockedDown, edge = p.hasTheEdgeForCombats > 0, p.effects,
                known = Keys(w.stance ? p.Hand : w.known), discard = Keys(p.Discard), ongoing = Keys(p.Ongoing), hidden = w.stance ? 0 : w.hidden, bottom = Keys(w.bottom),
                aside = w.stance ? new { known = Keys(w.known), w.hidden, hands = dealt.Select(q => Keys(w.Aside(q))) }
                    : w.human.Count > 0 ? new { known = Keys(shown.Select(x => w.human.GetValueOrDefault(x)).Where(c => c != null)), hidden = Listed(p, "HH").Count - shown.Count, hands = dealt.Select(q => Keys(w.Aside(q))) } : null,
                asked = w.hidden, w.stance, unplaced = Keys(w.slots),
                hold = Enumerable.Range(0, Kinds.Length).Select(w.Holds).Select(x => new[] { Math.Round(x.Count, 4), Math.Round(x.Read, 4) }), used = w.Used, effective = Math.Round(w.Effective, 1),
                hands = hands.Select(Keys), cards = moves[s].Select((ms, h) => ms.Select(m => Key(CardOf(m, hands[h])))),
            };
        }).ToArray();
        var history = g.log.Where(e => e.type == LogEventType.Combat && e.cards is { Count: >= 2 }).Select(e => new { cards = new[] { Shown(e, mover), Shown(e, 1 - mover) }, winner = e.playerIdx == mover ? 0 : e.playerIdx == 1 - mover ? 1 : -1 }).ToArray();
        return new { seats, history, storm = g.gemStormActiveTurns > 0 ? g.gemStormActiveColor.ToString() : null, kinds };
    }
}
