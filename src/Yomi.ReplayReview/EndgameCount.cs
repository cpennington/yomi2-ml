// How large the last turns of a game are: every legal sequence from a late combat opener, counted on copies of the engine (Program.cs --endgame; docs/future-tests/endgame-benchmark.md).
using System.Diagnostics;
using System.Text.Json;
using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>
/// The positions: games of the net against itself, stopped at the first combat with both players at or below a life total (one position a game and total). From there every legal move of both players
/// is tried, card copies of one rank as one move and without the moves that only step back, to two ends: the first choice after the combat that is no combo choice, and the next combat's opener (or the
/// end of the game). Both hands and the random stream are the real ones, so this is the tree of ONE deal: a solver needs one such tree for every hand the opponent may hold.
/// States reached in several ways are counted once; "sequences" counts the ways.
/// </summary>
sealed class EndgameCount(NetBot.NetBot bot, int maxStates, double maxSeconds)
{
    sealed class TooLarge : Exception { }

    sealed class Walk(NetBot.NetBot bot, bool toNextCombat, int maxStates, double maxSeconds)
    {
        public readonly Dictionary<string, double> Ways = new(); public readonly HashSet<string> Ends = new(); public int Finished, Depth; readonly Stopwatch clock = Stopwatch.StartNew();
        public double Seconds => clock.Elapsed.TotalSeconds;

        /// <summary>The number of sequences from g to an end.</summary>
        public double Go(YRulesGame g, int openers, int depth)
        {
            Depth = Math.Max(Depth, depth); var d = Actions.Legal(g); string key = Key(g, openers);
            if (d == null || d.Moves.Count == 0) { if (Ends.Add(key)) Finished++; return 1; }
            if (openers >= 2 && (toNextCombat ? d.Phase == OpenerSearch.FirstOpener : !ComboAgent.IsCombo(d))) { Ends.Add(key); return 1; }
            if (Ways.TryGetValue(key, out double known)) return known;
            if (Ways.Count + Ends.Count >= maxStates || clock.Elapsed.TotalSeconds > maxSeconds || depth > 400) throw new TooLarge();
            Ways[key] = 0;   // a way back to a state still open adds no sequence
            double sum = 0;
            foreach (var m in Moves(bot, d))
            {
                var c = g.Clone(); c.HandleMove(m, d.Actor, false, out _); c.undoStates.Clear();
                sum += Go(c, openers + (MainAgent.Opener(d.Phase) ? 1 : 0), depth + 1);
            }
            return Ways[key] = sum;
        }
    }

    static List<string> Moves(NetBot.NetBot bot, Actions.Decision d)
    {
        var keep = d.Moves.Where(m => !MainAgent.BackOut(m)).ToList(); if (keep.Count == 0) keep = d.Moves;
        return keep.GroupBy(m => bot.Encoder.ActionOf(m) is var a && a >= 0 ? a.ToString() : m).Select(x => x.First()).ToList();
    }

    static string Key(YRulesGame g, int openers)
    {
        g.undoStates.Clear(); return openers + Matcher.Clockless(g.Serialize(g.log.Count));
    }

    object Count(YRulesGame g, bool toNextCombat)
    {
        var w = new Walk(bot, toNextCombat, maxStates, maxSeconds); double ways = 0; bool whole = true; string error = null;
        try { ways = w.Go(g, 0, 0); } catch (TooLarge) { whole = false; } catch (Exception e) { whole = false; error = e.GetType().Name + " " + e.Message.Split('\n')[0]; }
        return new { whole, error, states = w.Ways.Count + w.Ends.Count, ends = w.Ends.Count, over = w.Finished, sequences = whole ? ways : (double?)null, depth = w.Depth, seconds = Math.Round(w.Seconds, 2) };
    }

    public void Run(TextWriter o, int games, int[] lives, int threads, double maxMinutes)
    {
        var all = Stopwatch.StartNew(); int next = 0, failed = 0, over = 0, cut = 0; _ = bot.Encoder;   // made once, before the threads
        void Work()
        {
            for (int s; (s = Interlocked.Increment(ref next)) <= games && all.Elapsed.TotalMinutes < maxMinutes;)
            {
                try
                {
                    var rng = new Random(s * 7919); var g = Match.Create(new MatchSetup(Characters[rng.Next(Characters.Length)], Gems[rng.Next(Gems.Length)],
                        Characters[rng.Next(Characters.Length)], Gems[rng.Next(Gems.Length)], AIDifficulty.Hard, AIDifficulty.Hard, s));
                    var st = new NetBot.NetBot.Rules(); int at = 0;
                    for (int k = 0; k < 4000 && at < lives.Length; k++)
                    {
                        var d = Actions.Legal(g); if (d == null) { Interlocked.Increment(ref over); break; }
                        if (d.Phase == OpenerSearch.FirstOpener && Math.Max(g.players[0].life, g.players[1].life) <= lives[at])
                        {
                            while (at + 1 < lives.Length && Math.Max(g.players[0].life, g.players[1].life) <= lives[at + 1]) at++;
                            var c = g.Clone(); c.undoStates.Clear(); var first = Moves(bot, d); var c2 = c.Clone(); c2.HandleMove(first[0], d.Actor, false, out _); var d2 = Actions.Legal(c2);
                            var line = JsonSerializer.Serialize(new
                            {
                                game = s, limit = lives[at], turn = g.turnNumber, characters = g.players.Select(p => p.character.ToString()), life = g.players.Select(p => p.life), hand = g.players.Select(p => p.Hand.Count),
                                super = g.players.Select(p => p.superMeter), mover = d.Actor, openers = new[] { first.Count, d2 == null ? 0 : Moves(bot, d2).Count },
                                combat = Count(c.Clone(), false), turn_end = Count(c.Clone(), true),
                            });
                            lock (o) { o.WriteLine(line); o.Flush(); }
                            at++; if (at >= lives.Length) break;
                        }
                        st.Enter(d, g.turnNumber); string m = d.Moves.Count == 1 ? d.Moves[0] : bot.Choose(g, d, st, rng) is { Rescue: false } p0 ? p0.Move : null;
                        if (m == null) { Interlocked.Increment(ref cut); break; }
                        st.Observe(d.Phase, m, d.Actor, g.turnNumber); g.HandleMove(m, d.Actor, false, out _);
                    }
                }
                catch (Exception e) { Interlocked.Increment(ref failed); Console.WriteLine($"game {s}: {e.GetType().Name} {e.Message.Split('\n')[0]}"); }
            }
        }
        var ts = Enumerable.Range(0, threads).Select(_ => new Thread(Work, 256 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal }).ToList();
        foreach (var t in ts) t.Start(); foreach (var t in ts) t.Join();
        Console.WriteLine($"{Math.Min(next, games)} games, {over} ended before the last position, {cut} given up, {failed} failed, {all.Elapsed.TotalMinutes:F1} min");
    }

    internal static readonly YCharacter[] Characters = YRulesGame.validCharactersForRandomSelect.ToArray();
    internal static readonly YGemColor[] Gems = YRulesGame.validGemsForRandomSelect.ToArray();
}
