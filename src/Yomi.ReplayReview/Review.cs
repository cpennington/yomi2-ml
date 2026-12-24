using Yomi.Headless;
using Yomi.NetBot;

namespace Yomi.ReplayReview;

/// <summary>One option at a decision: the move, the net's odds, and what it led to when played on (life points against the average of the net's own range; se of that difference).</summary>
sealed record Option(string Move, string Rank, string Kind, double Prob, double? Score, double? Se, Dictionary<string, double> Against);

/// <summary>One decision of the player, with the net's range. Step is the recorded state in which the choice was open; Expect is what the net expects from the opponent in a combat, by kind of card.</summary>
sealed record Decision(int Step, int Turn, int Player, string Phase, bool Combat, string Chosen, double ChosenProb, int ChosenRank, List<Option> Options, Dictionary<string, double> Expect, Levels Levels);

/// <summary>
/// What the net would have done at a player's decisions, and why. The odds come from one forward pass on what the player could see. The scores: every option worth a look is played on in copies
/// of the game through this combat and the next, the net playing both seats, the cards the player could not see redrawn for every copy (the same redraws for every option), and the state after them
/// is priced in life points (StatePrices.Ledger). In a combat both cards are chosen blind, so the opponent's card in a copy is drawn from the net's own odds with the redrawn hand, never the real one.
/// </summary>
partial class Review(NetBot.NetBot bot, int repeats, int threads)
{
    internal static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> Lost = new();   // why copies did not finish
    static double Fail(string why) { Lost.AddOrUpdate(why, 1, (_, n) => n + 1); return double.NaN; }

    const int Combats = 2, MaxMoves = 400, MaxOptions = 8; const double MinProb = 0.02;

    /// <summary>The player's real choices in order: openers are put back into the order the net knows (the mover's card first, then the other's, face down), empty and forced moves are left out.</summary>
    internal static List<(Made made, YRulesGame first, string answer)> Choices(List<Made> moves, int player)
    {
        var o = new List<(Made, YRulesGame, string)>();
        for (int i = 0; i < moves.Count; i++)
        {
            var m = moves[i]; var g = m.Before; string ph = g.phaseStack.Count > 0 ? g.phaseStack[^1].Id() : "";
            if (m.Move is "" or "timeout") continue;
            if (!MainAgent.Opener(ph)) { if (m.Player == player) o.Add((m, null, null)); continue; }
            int mover = g.GetPlayerIndexToMove();
            if (ph == OpenerSearch.FirstOpener && m.Player != mover)   // the other seat was quicker: its choice belongs after the mover's
            {
                var a = moves.Skip(i + 1).Take(4).FirstOrDefault(x => x.Player == mover && MainAgent.Opener(x.Before.phaseStack[^1].Id()));
                if (a == null) continue;
                if (player == mover) o.Add((a with { Before = g, Step = m.Step }, g, KindOf(g, m.Player, m.Move)));
                else
                {
                    var c = new YRulesGame(g, includingPreviousComboGameStates: true); c.HandleMove(a.Move, a.Player, false, out _);
                    o.Add((m with { Before = c }, g, KindOf(g, a.Player, a.Move)));
                }
                i = moves.IndexOf(a);
            }
            else if (m.Player == player)
            {
                bool second = ph != OpenerSearch.FirstOpener; var x = second ? (i > 0 ? moves[i - 1] : null) : moves.Skip(i + 1).Take(4).FirstOrDefault(y => y.Player != player && MainAgent.Opener(y.Before.phaseStack[^1].Id()));
                o.Add((m, second ? x?.Before : g, x != null && x.Player != player ? KindOf(x.Before, x.Player, x.Move) : null));
            }
        }
        return o;
    }

    internal Decision Look(Made m, YRulesGame first, string answer)
    {
        var g = m.Before; var d = Actions.Legal(g);
        if (d == null || d.Actor != m.Player || d.Target != m.Player || d.Moves.Count < 2) return null;
        var odds = bot.Odds(g, d); int act = bot.Encoder.ActionOf(m.Move), at = odds.FindIndex(x => bot.Encoder.ActionOf(x.Move) == act);
        if (odds.Count < 2 || at < 0) return null;
        bool combat = MainAgent.Opener(d.Phase);
        var look = odds.Where((x, i) => i == at || (i < MaxOptions && x.Prob >= MinProb)).Select(x => x.Move).ToList();
        var (score, se, against, expect) = look.Count > 1 && (!combat || first != null) ? Play(combat ? first : g, m.Player, combat, d.Phase == OpenerSearch.SecondOpener, look, odds) : (null, null, null, null);
        var list = odds.Select(x =>
        {
            int k = look.IndexOf(x.Move); bool ok = score != null && k >= 0 && !double.IsNaN(score[k]);
            return new Option(x.Move, Rank(x.Move), KindOf(g, m.Player, x.Move), Math.Round(x.Prob, 4), ok ? Math.Round(score[k], 2) : null, ok ? Math.Round(se[k], 2) : null, ok ? against?[k] : null);
        }).ToList();
        return new Decision(m.Step - 1, g.turnNumber, m.Player, d.Phase, combat, m.Move, odds[at].Prob, at, list, expect, combat && first != null ? LevelsOf(first, m.Player, odds, m.Move, answer) : null);
    }

    static string Rank(string move) { int sp = move.IndexOf(' '); return sp > 0 && sp + 1 < move.Length ? move[(sp + 1)..] : null; }

    static string KindOf(YRulesGame g, int player, string move)
    {
        string r = Rank(move); if (r == null) return null;
        var p = g.players[player]; var c = p.Hand.Concat(p.Table).Concat(p.Discard).FirstOrDefault(x => x.RankSuit() == r); return c == null ? null : Kind(c.data);
    }

    /// <summary>The kinds the feedback speaks of; an attack or throw above speed 10 is a reversal.</summary>
    static string Kind(CardData d) => d.type switch
    {
        CardType.Attack => d.speed > 10 ? "reversal" : "attack", CardType.Throw => d.speed > 10 ? "reversal" : "throw", CardType.Dodge => "dodge",
        CardType.LowBlock or CardType.HighBlock or CardType.FullBlock => "block", _ => "other",
    };

    (double[] score, double[] se, Dictionary<string, double>[] against, Dictionary<string, double> expect) Play(YRulesGame root, int me, bool combat, bool second, List<string> look, List<(string Move, double Prob)> odds)
    {
        int n = look.Count; var v = new double[n, repeats]; var met = new string[n, repeats];
        Spread(root, n * repeats, (mine, cell) =>
            {
                int i = cell % n, r = cell / n;
                try { v[i, r] = One(mine, me, look[i], combat, second, r, out met[i, r]); } catch (Exception e) { v[i, r] = Fail(e.GetType().Name + " " + e.Message.Split('\n')[0] + " " + e.StackTrace?.Split('\n')[0].Trim()); }
            });
        // each option against the average of the net's range, on the same redraws
        var w = look.Select(m => odds.First(x => x.Move == m).Prob).ToArray(); double sw = w.Sum(); if (sw <= 0) { w = w.Select(_ => 1.0).ToArray(); sw = n; }
        var full = Enumerable.Range(0, repeats).Where(r => Enumerable.Range(0, n).All(i => !double.IsNaN(v[i, r]))).ToArray();
        if (full.Length < repeats / 2) return (null, null, null, null);
        var avg = full.ToDictionary(r => r, r => Enumerable.Range(0, n).Sum(i => w[i] / sw * v[i, r]));
        var score = new double[n]; var se = new double[n]; var against = new Dictionary<string, double>[n]; var expect = combat ? new Dictionary<string, double>() : null;
        for (int i = 0; i < n; i++)
        {
            var x = full.Select(r => v[i, r] - avg[r]).ToArray(); score[i] = x.Average(); se[i] = Math.Sqrt(x.Sum(y => (y - score[i]) * (y - score[i])) / Math.Max(1, x.Length - 1) / x.Length);
            if (!combat) continue;
            double all = full.Average(r => avg[r]);
            against[i] = full.Where(r => met[i, r] != null).GroupBy(r => met[i, r]).Where(k => k.Count() >= 5).ToDictionary(k => k.Key, k => Math.Round(k.Average(r => v[i, r]) - all, 1));
        }
        if (combat) foreach (var k in full.Select(r => met[0, r]).Where(k => k != null).GroupBy(k => k).OrderByDescending(k => k.Count())) expect[k.Key] = Math.Round(k.Count() / (double)full.Length, 3);
        return (score, se, combat ? against : null, expect);
    }

    /// <summary>Runs work(own copy of root, cell) for every cell on the threads.</summary>
    void Spread(YRulesGame root, int cells, Action<YRulesGame, int> work)
    {
        int next = -1;
        void Run(YRulesGame mine) { for (int cell; (cell = Interlocked.Increment(ref next)) < cells;) work(mine, cell); }
        var ts = Enumerable.Range(1, threads - 1).Select(_ => { var c = root.Clone(); return new Thread(() => Run(c), 16 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal }; }).ToList();
        var own = root.Clone(); foreach (var t in ts) t.Start(); Run(own); foreach (var t in ts) t.Join();
    }

    /// <summary>One copy: the hidden cards redrawn, the option played (in a combat with the opponent's card from the net), then the net on both seats to the first choice after the second combat.</summary>
    double One(YRulesGame root, int me, string move, bool combat, bool second, int r, out string met, string answer = null, int combats = Combats)
    {
        met = null; var c = OpenerSearch.Determinize(root, me, new Random(unchecked(77 + r * 7919))); var rng = new Random(unchecked(31 + r * 104729)); var st = new NetBot.NetBot.Rules(); int openers = 0;
        foreach (var p in c.players) p.type = PlayerType.AI;   // as in training; two local seats would wait for the screen to be passed after every turn
        c.randomGen._rng._state = (ulong)(rng.NextDouble() * long.MaxValue); bool made = false;
        for (int k = 0; k < MaxMoves; k++)
        {
            var e = Actions.Legal(c);
            if (e == null) return StatePrices.Ledger.Score(c, me, true, 100);
            if (e.Moves.Count == 0) return Fail("no moves in " + e.Phase);
            if (openers >= 2 * combats && !ComboAgent.IsCombo(e)) return StatePrices.Ledger.Score(c, me, false);
            st.Enter(e, c.turnNumber); string m;
            if (!made && e.Actor == me) { m = move; made = true; if (!e.Moves.Contains(m)) return Fail($"option not legal in {e.Phase} (started in {root.phaseStack[^1].Id()})"); }
            else if (answer != null && met == null && e.Actor != me && MainAgent.Opener(e.Phase))   // the opponent's card is given by kind: the net's likeliest of that kind, if the redrawn hand has one
            {
                m = bot.Odds(c, e).Select(x => x.Move).FirstOrDefault(x => KindOf(c, e.Actor, x) == answer); if (m == null) return double.NaN;
            }
            else if (e.Moves.Count == 1) m = e.Moves[0];
            else { var p = bot.Choose(c, e, st, rng); if (p.Rescue) return Fail("rescue in " + e.Phase); m = p.Move; }
            if (combat && met == null && e.Actor != me && MainAgent.Opener(e.Phase)) met = KindOf(c, e.Actor, m);
            st.Observe(e.Phase, m, e.Actor, c.turnNumber);
            if (MainAgent.Opener(e.Phase)) openers++;
            c.HandleMove(m, e.Actor, false, out _);
        }
        return Fail("too many moves");
    }
}
