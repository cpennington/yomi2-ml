using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace Yomi.Headless;

// What the look-ahead planner of the game workers (MainPlanner.cs, SelfPlayServer.cs) and the one of the in-game bot (src/Yomi.NetBot/NetPlanner.cs) share. Compiled into both, so it
// keeps to netstandard2.1 and to the rules engine's own API.

/// <summary>A game state in life points: life difference, plus a price per card and per meter for each side, a knockdown and the edge (docs/results/2026-12-20-ledger.md).</summary>
internal sealed class StatePrices(double hand, double meter, double knockdown, double edge)
{
    public static readonly StatePrices Ledger = new(2.0, 2.5, 9.9, 4.5);

    /// <summary>The state in life points for <paramref name="me"/>; a finished game counts plus or minus <paramref name="win"/>.</summary>
    public double Score(YRulesGame c, int me, bool over, double win = 1000)
    {
        if (over) { try { return c.GetWinnerPlayerIdx() == me ? win : -win; } catch { } }
        if (types != null) return Refit(c.players[me], true) - Refit(c.players[1 - me], false);
        return Side(c.players[me]) - Side(c.players[1 - me]) + (c.players[1 - me].isKnockedDown ? knockdown : 0) - (c.players[me].isKnockedDown ? knockdown : 0);
    }

    /// <summary>
    /// Leaves refit on 600,000 boundaries of training games (2026-12-23, python/ledger_cond.py's rows): Flat, one price a card; Types, the first card of each kind in my hand and the further ones
    /// priced apart, so that a hand with an answer of every kind is worth more than one with the same number of cards (Cale: tools for later, before it is known which will be needed).
    /// </summary>
    public static readonly StatePrices RefitFlat = new(2.7, 2.6, 2.9, 3.3) { types = new double[2, Kinds] };
    public static readonly StatePrices Types = new(1.7, 2.5, 2.8, 3.1) { types = new[,] { { 0.7, 4.6, 2.5, 2.6, 4.0, 1.4, 0.8, 0 }, { -0.7, -1.0, 1.4, 1.8, 0.9, 0.1, 1.6, 0 } } };
    const int Kinds = 8;
    double[,] types;   // [first or further card of the kind, kind]

    /// <summary>0 block, 1 full block, 2 dodge, 3 reversal (attack or throw above speed 10), 4 attack of speed 6 to 10, 5 slower attack, 6 throw, 7 the rest.</summary>
    internal static int Kind(CardData d) => d.type switch
    {
        CardType.LowBlock or CardType.HighBlock => 0, CardType.FullBlock => 1, CardType.Dodge => 2,
        CardType.Attack => d.speed > 10 ? 3 : d.speed > 5 ? 4 : 5, CardType.Throw => d.speed > 10 ? 3 : 6, _ => 7,
    };

    double Refit(YPlayer p, bool mine)
    {
        double x = p.life - (p.isKnockedDown ? mine ? 8.8 : knockdown : 0);
        if (!mine) return x + 2.5 * p.Hand.Count + 3.0 * p.superMeter + 3.0 * p.hasTheEdgeForCombats;
        x += hand * p.Hand.Count + meter * p.superMeter + edge * p.hasTheEdgeForCombats;
        int seen = 0;
        foreach (var c in p.Hand) { int k = Kind(c.data); x += types[(seen >> k) & 1, k]; seen |= 1 << k; }
        return x;
    }

    double Side(YPlayer p) => p.life + hand * p.Hand.Count + meter * p.superMeter + edge * p.hasTheEdgeForCombats;
}

public sealed partial class ComboAgent
{
    public static bool IsCombo(Actions.Decision d) => d.Phase is "31" or "32";
}

public sealed partial class OpenerSearch
{
    public const string FirstOpener = "25", SecondOpener = "26";

    /// <summary>
    /// A copy of the game with what <paramref name="me"/> cannot see redrawn: the opponent's hand cards that
    /// were never revealed, plus the opponent's deck, are shuffled together and dealt back in the same sizes;
    /// my own deck order is shuffled too.
    /// </summary>
    /// <param name="z">Hand guesser (Belief): a card of rank r goes to the hand with weight exp(z[r]); null: uniform.</param>
    public static YRulesGame Determinize(YRulesGame g, int me, Random rng, double[] z = null)
    {
        var c = g.Clone();
        var opp = c.players[1 - me];
        var known = opp.revealedHandCards.Select(x => x.RankSuit()).GroupBy(x => x).ToDictionary(x => x.Key, x => x.Count());
        var keep = new List<CardInstance>(); var pool = new List<CardInstance>();
        foreach (var card in opp.Hand)
        {
            string rs = card.RankSuit();
            if (known.TryGetValue(rs, out int n) && n > 0) { known[rs] = n - 1; keep.Add(card); }
            else pool.Add(card);
        }
        int handSize = opp.Hand.Count;
        pool.AddRange(opp.Deck);
        Shuffle(pool, rng);
        if (z != null)
        {
            // weighted draw without replacement (Efraimidis-Spirakis): the hand is the cards with the largest keys
            var keys = pool.Select(cd => { int r = (int)cd.data.rank; double w = Math.Exp(r < z.Length ? z[r] : 0);
                                          return Math.Log(1 - rng.NextDouble()) / w; }).ToArray();
            var order = Enumerable.Range(0, pool.Count).OrderByDescending(i => keys[i]).ToArray();
            pool = order.Select(i => pool[i]).ToList();
            int h = handSize - keep.Count;
            var rest = pool.Skip(h).ToList(); Shuffle(rest, rng);
            pool = pool.Take(h).Concat(rest).ToList();
        }
        opp.Hand.Clear(); opp.Hand.AddRange(keep); opp.Hand.AddRange(pool.Take(handSize - keep.Count));
        opp.Deck.Clear(); opp.Deck.AddRange(pool.Skip(handSize - keep.Count));
        Shuffle(c.players[me].Deck, rng);
        c.UpdateCachedLegalCards();
        return c;
    }

    static void Shuffle<T>(List<T> l, Random rng)
    {
        for (int i = l.Count - 1; i > 0; i--) { int j = rng.Next(i + 1); (l[i], l[j]) = (l[j], l[i]); }
    }
}

public sealed partial class MainAgent
{
    static readonly StatePrices Prices = StatePrices.Ledger;
    /// <summary>Totals of the process: decisions planned, moves played on copies, choices that differ from the inner agent's.</summary>
    public static long Planned, Steps, Differ;

    internal static bool Opener(string phase) => phase is OpenerSearch.FirstOpener or OpenerSearch.SecondOpener;

    /// <summary>Never offered to the planner: they only take a step back, which could loop (the nets cannot play them either, YOMI_NO_BACKOUT). They stay possible as the inner agent's own move.</summary>
    internal static bool BackOut(string m) => m.Contains("c_cancel") || m.EndsWith("c_undo") || m.Contains("c_toggle_");

    /// <summary>Whether this decision is planned: the mover's own choice between combats, neither a combat opener nor a combo.</summary>
    internal static bool Plans(Actions.Decision d, string own) => d.Actor == d.Target && d.Moves.Count >= 2 && !Opener(d.Phase) && !ComboAgent.IsCombo(d) && d.Moves.Contains(own);

    /// <summary>The move to play from the scores [move, repeat] (NaN = no score): own, unless another beats it by z standard errors of the paired difference.</summary>
    internal static string Pick(Actions.Decision d, string own, double[,] v, double z)
    {
        int n = d.Moves.Count, reps = v.GetLength(1), b = d.Moves.IndexOf(own), best = b; double bv = 0;
        for (int i = 0; i < n; i++)
        {
            if (i == b) continue;
            double m = 0, s = 0; int k = 0;
            for (int r = 0; r < reps; r++) { double x = v[i, r] - v[b, r]; if (double.IsNaN(x)) continue; k++; m += x; s += x * x; }
            if (k < Math.Max(3, reps / 2)) continue;
            m /= k; double se = Math.Sqrt(Math.Max(0, s / k - m * m) / (k - 1));
            if (m > 1e-9 && m > z * se && m > bv) { bv = m; best = i; }
        }
        Interlocked.Increment(ref Planned);
        if (best != b) Interlocked.Increment(ref Differ);
        return d.Moves[best];
    }

    internal static YRulesGame Copy(YRulesGame g, int me, string move, Random rng)
    {
        var c = OpenerSearch.Determinize(g, me, rng);
        c.randomGen._rng._state = (ulong)(rng.NextDouble() * long.MaxValue);   // the real game's random stream must not be known
        c.HandleMove(move, me, false, out _);
        return c;
    }

    public const int ModelBase = 10;
    /// <summary>Who plays seat actor of a copy (repeat r) for a plan of seat me: mode 2 me's net for both seats, mode 3 model r % models for the opponent's seat, else the seat's own net.</summary>
    internal static int PlayerOf(int mode, int actor, int me, int r, int models) => mode == 2 ? me : mode == 3 && actor != me ? ModelBase + r % models : actor;

    /// <summary>
    /// The same plan with the nets playing the copies (YOMI_MAIN_PLANNER=net:combats,repeats,z; the server sends the copies' decisions out with the games' own, so they are answered in
    /// the same batches by the nets of their seats). One per planned decision; the server plays each copy to Stop and records Value.
    /// </summary>
    internal sealed class NetPlan(YRulesGame g, Actions.Decision d, string own, int combats, int reps, double z, int seed, bool worst = false, int leaf = 0)
    {
        public readonly Actions.Decision D = d;
        readonly double[,] v = new double[d.Moves.Count, reps];
        readonly StatePrices prices = leaf switch { 0 => StatePrices.Ledger, 1 => StatePrices.RefitFlat, 2 => StatePrices.Types, _ => throw new ArgumentException("leaf") };
        int next, open = d.Moves.Count * reps;
        public bool Done => open == 0;
        public string Choice() { Interlocked.Increment(ref Planned); string m = Pick(D, own, v, z); if (m != own) Interlocked.Increment(ref Differ); return m; }

        /// <summary>The next copy to play, its move already made; false when none is left. Every move of a repeat gets the same redraw and random stream.</summary>
        public bool Next(out YRulesGame copy, out int cell)
        {
            for (; next < d.Moves.Count * reps;)
            {
                cell = next++; int i = cell / reps, r = cell % reps;
                if (d.Moves[i] == own || !BackOut(d.Moves[i]))
                    try { copy = Copy(g, d.Actor, d.Moves[i], new Random(unchecked(seed + r * 7919))); return true; } catch { }
                Record(cell, double.NaN);
            }
            copy = null; cell = -1; return false;
        }

        public bool Stop(Actions.Decision e, int openers) => openers >= 2 * combats && !ComboAgent.IsCombo(e);
        /// <summary>worst: the sign is turned, so the planner picks the move that looks worst (a control: it must lose games if the planner works).</summary>
        public double Value(YRulesGame c, bool over) => (worst ? -1 : 1) * (over ? prices.Score(c, d.Actor, true, 100) : prices.Score(c, d.Actor, false));
        public void Record(int cell, double x) { v[cell / reps, cell % reps] = x; open--; }
    }
}
