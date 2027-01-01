// One combat as a game of its own: what every pair of opening cards is worth, for sampled hands of both players (Program.cs --combat; docs/future-tests/endgame-benchmark.md; read by python/combat_gap.py).
using System.Diagnostics;
using System.Text.Json;
using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>
/// The positions: games of the first net against itself, each stopped at one combat (the 1st to the 8th, dealt evenly). Both players' hidden cards are redrawn "hands" times, uniformly over what the
/// other player cannot rule out; the decks are separate, so every hand of one player goes with every hand of the other. For every pair of hands and every pair of cards the combat is played out on a
/// copy, the first net making the combo and defence choices, up to the first choice after the combat that is no combo choice; that state is worth what the first net expects from it (the result, if
/// the game is over), from -1 to 1 for the mover. One pair of hands has one random stream for all pairs of cards. The nets under test only give their odds for the opening card, so all of them are
/// measured on the same table; oddsOnly gives further nets' odds for a table that exists (same first net, games, hands and seed). train also writes what a net is shown at each opening choice and
/// the action numbers of the cards (python/opener_train.py). weigh > 0 deals the hidden cards by how the player has played (HandWeights.cs) from that many candidate hands, and adds the board and,
/// with a second net, its price of every end state (value2): what python/daily_puzzle.py needs. The table is the slow part, so with weigh a combat that cannot give a puzzle is passed over before it
/// (Skip) and the game goes on to its next combat, up to the LastCombat-th. weigh with train (combats to learn from) passes over only a combat without a guess, evens the
/// weights out where too few candidates would be left to deal from, and leaves the board out.
/// </summary>
sealed class OpenerGame(List<(string name, NetBot.NetBot bot)> nets, int hands, int seed, bool oddsOnly = false, bool train = false, int weigh = 0)
{
    const int MaxCombat = 8, LastCombat = 12, MaxMoves = 200;
    const double MinHands = 40, MaxApart = 0.3;   // as in python/daily_puzzle.py: evenly weighed hands the opponent must have left, and how far apart the nets' ranges may be
    readonly bool puzzle = weigh > 0 && !train;
    readonly NetBot.NetBot judge = nets[0].bot, pricer = weigh > 0 && nets.Count > 1 ? nets[1].bot : null;

    sealed class Side { public List<string>[] Moves; public double[][][] Odds; public int[][] Acts; public object[] X; }   // [hand][card], [net][hand][card], [hand][card], [hand] = (numbers of the inputs that are not zero, their values)

    /// <summary>Time spent working: every thread waits while data/full/PAUSE exists (a game is being played on this machine; 2026-12-26), and the wait does not count.</summary>
    internal sealed class Clock
    {
        internal static string Pause = ""; static readonly object one = new(); static long looked = -10000; static volatile bool paused; static double waited;
        readonly Stopwatch t = Stopwatch.StartNew();
        public TimeSpan Elapsed => t.Elapsed - TimeSpan.FromSeconds(waited);
        public static void Hold()
        {
            if (!paused && Environment.TickCount64 - Interlocked.Read(ref looked) < 2000) return;
            lock (one)
            {
                paused = File.Exists(Pause); var w = Stopwatch.StartNew();
                while (File.Exists(Pause)) Thread.Sleep(5000);
                if (paused) waited += w.Elapsed.TotalSeconds; paused = false; Interlocked.Exchange(ref looked, Environment.TickCount64);
            }
        }
    }

    static Actions.Decision NoBackOut(Actions.Decision d) { var k = d.Moves.Where(m => !MainAgent.BackOut(m)).ToList(); return k.Count > 0 && k.Count < d.Moves.Count ? d with { Moves = k } : d; }

    /// <summary>The nets' odds for one hand: the mean over copies that differ only in what its player cannot see.</summary>
    void Read(Side s, int h, List<(YRulesGame g, Actions.Decision d)> same)
    {
        var (g, d) = same[0];
        var all = nets.Select(n => same.Select(x => n.bot.Odds(x.g, x.d).ToDictionary(o => judge.Encoder.ActionOf(o.Move), o => o)).ToList()).ToList(); var first = all[0][0];
        var acts = first.Keys.OrderBy(a => a).ToList(); s.Moves[h] = acts.Select(a => first[a].Move).ToList();
        for (int n = 0; n < nets.Count; n++) s.Odds[n][h] = acts.Select(a => Math.Round(all[n].Average(x => x[a].Prob), 5)).ToArray();
        if (!train) return;
        var x = new float[judge.Encoder.Features]; judge.Encoder.Encode(g, d.Actor, d, x); var on = Enumerable.Range(0, x.Length).Where(i => x[i] != 0).ToArray();
        s.Acts[h] = acts.ToArray(); s.X[h] = new object[] { on, on.Select(i => x[i]).ToArray() };
    }

    internal static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> Lost = new(), Skipped = new();   // why copies did not finish; why combats were passed over
    static string Skip(string why) { Skipped.AddOrUpdate(why, 1, (_, n) => n + 1); return null; }

    /// <summary>How far apart the nets are on the kinds of card a side plays over its hands: the mean over pairs of nets of half the summed differences. 1 if an opening is no card.</summary>
    double Apart(Side s, YRulesGame[] deals, int player)
    {
        var shares = new List<double[]>();
        for (int n = 0; n < nets.Count; n++)
        {
            if (nets[n].name.Contains('@')) continue;
            var x = new double[HandWeights.Kinds.Length];
            for (int h = 0; h < s.Moves.Length; h++)
                for (int a = 0; a < s.Moves[h].Count; a++)
                {
                    var c = HandWeights.CardOf(s.Moves[h][a], deals[h].players[player].Hand); int k = c == null ? -1 : HandWeights.Kind(c.data); if (k < 0) return 1;
                    x[k] += s.Odds[n][h][a] / s.Moves.Length;
                }
            shares.Add(x);
        }
        var far = Enumerable.Range(0, shares.Count).SelectMany(i => Enumerable.Range(0, i).Select(j => shares[i].Zip(shares[j], (p, q) => Math.Abs(p - q)).Sum() / 2)).ToList();
        return far.Count == 0 ? 0 : far.Average();
    }
    static (double, double) Fail(string why) { Lost.AddOrUpdate(why, 1, (_, n) => n + 1); return (double.NaN, double.NaN); }

    /// <summary>The value of the state after the combat for the mover, by the first net and by the second (NaN without one); NaN if the copy did not get there.</summary>
    (double, double) Play(YRulesGame root, int mover, string first, string second, int stream)
    {
        Clock.Hold();
        var c = root.Clone(); var rng = new Random(stream); c.randomGen._rng._state = (ulong)(rng.NextDouble() * long.MaxValue); var st = new NetBot.NetBot.Rules(); int openers = 0;
        for (int k = 0; k < MaxMoves; k++)
        {
            var e = Actions.Legal(c); if (e == null) { int w = c.GetWinnerPlayerIdx(); double r = w == mover ? 1 : w == 1 - mover ? -1 : 0; return (r, r); }
            if (e.Moves.Count == 0) return Fail("no moves in " + e.Phase);
            st.Enter(e, c.turnNumber); bool end = openers >= 2 && !ComboAgent.IsCombo(e); string m;
            if (openers < 2) { m = openers == 0 ? first : second; if (!MainAgent.Opener(e.Phase) || (e.Actor == mover) != (openers == 0) || !e.Moves.Contains(m)) return Fail($"card {openers} not legal in {e.Phase}"); openers++; }
            else if (!end && e.Moves.Count == 1) m = e.Moves[0];
            else { var p = judge.Choose(c, e, st, rng); if (p.Rescue) return Fail("rescue in " + e.Phase); if (end) { int sign = e.Actor == mover ? 1 : -1; return (sign * p.Value, pricer == null ? double.NaN : sign * pricer.Choose(c, e, st, rng).Value); } m = p.Move; }
            st.Observe(e.Phase, m, e.Actor, c.turnNumber); c.HandleMove(m, e.Actor, false, out _);
        }
        return Fail("too many moves");
    }

    string Position(YRulesGame g, int s, int combat, int mover, List<HandWeights.Past> past)
    {
        int n = hands; var deals = new YRulesGame[n, n]; var side = new[] { New(), New() };
        Side New() => new() { Moves = new List<string>[n], Odds = nets.Select(_ => new double[n][]).ToArray(), Acts = new int[n][], X = new object[n] };
        // a redraw also shuffles the other seat's deck, so the two are drawn apart from the same state and put together: hand i of the mover is then the same whatever hand j the other player has
        if (puzzle && g.gemStormActiveTurns > 0) return Skip("gem storm");
        if (weigh > 0 && HandWeights.NoGuess(g) is { } why) return Skip(why);
        var weights = weigh == 0 ? null : new[] { mover, 1 - mover }.Select((o, k) => new HandWeights(judge, g, o, past, weigh, new Random(unchecked(s * 1021 + k * 15485863 + 3)), puzzle ? 0 : 3 * hands)).ToArray();
        var open = new[] { 0, 1 }.Where(k => weights != null && weights[1 - k].Effective >= MinHands).ToList();   // the seats a puzzle can be about: what matters is what the other one can hold
        if (puzzle && open.Count == 0) return Skip("too few likely hands");
        var mine = weights != null ? weights[0].Deals(n) : Enumerable.Range(0, n).Select(i => OpenerSearch.Determinize(g, 1 - mover, new Random(unchecked(s * 1009 + i * 7919 + 1)))).ToArray();
        var theirs = weights != null ? weights[1].Deals(n) : Enumerable.Range(0, n).Select(j => OpenerSearch.Determinize(g, mover, new Random(unchecked(s * 1013 + j * 104729 + 2)))).ToArray();
        for (int i = 0; i < n; i++)
            for (int j = 0; j < (oddsOnly && i > 0 ? 1 : n); j++)
            {
                var c = mine[i].Clone(); HandWeights.Put(theirs[j].players[1 - mover], c.players[1 - mover]); c.UpdateCachedLegalCards(); deals[i, j] = c;
            }
        // the nets are shown the hand River sets aside in a stance (FullEncoder: RiverStanceCards), which the other player cannot see: their odds against it are averaged over all its deals
        int Deals(int other) => weigh > 0 && HandWeights.Stance(g.players[other]) ? n : 1;
        for (int i = 0; i < n; i++) Read(side[0], i, Enumerable.Range(0, Deals(1 - mover)).Select(j => deals[i, j]).Select(c => (c, NoBackOut(Actions.Legal(c)))).ToList());
        for (int j = 0; j < n; j++)
        {
            var seen = new List<(YRulesGame, Actions.Decision)>();
            for (int i = 0; i < Deals(mover); i++)
            {
                var c = deals[i, j].Clone(); c.HandleMove(side[0].Moves[i][0], mover, false, out _); var d = Actions.Legal(c);
                if (d == null || d.Phase != OpenerSearch.SecondOpener || d.Actor == mover) return null;
                seen.Add((c, NoBackOut(d)));
            }
            Read(side[1], j, seen);
        }
        if (puzzle && open.All(k => Apart(side[1 - k], k == 1 ? mine : theirs, k == 1 ? mover : 1 - mover) >= MaxApart)) return Skip("the nets disagree on the range");
        var u = new double?[n][][][]; var u2 = pricer == null ? null : new double?[n][][][]; static double? Cell(double v) => double.IsNaN(v) ? null : Math.Round(v, 3);
        for (int i = 0; i < n && !oddsOnly; i++)
        {
            u[i] = new double?[n][][]; if (u2 != null) u2[i] = new double?[n][][];
            for (int j = 0; j < n; j++)
            {
                var v = side[0].Moves[i].Select(x => side[1].Moves[j].Select(y => Play(deals[i, j], mover, x, y, unchecked(s * 31 + i * 1000 + j))).ToArray()).ToArray();
                u[i][j] = v.Select(r => r.Select(z => Cell(z.Item1)).ToArray()).ToArray(); if (u2 != null) u2[i][j] = v.Select(r => r.Select(z => Cell(z.Item2)).ToArray()).ToArray();
            }
        }
        return JsonSerializer.Serialize(new
        {
            game = s, combat, mover, turn = g.turnNumber, nets = nets.Select(x => x.name), characters = g.players.Select(p => p.character.ToString()), gems = g.players.Select(p => p.gemColor.ToString()),
            life = g.players.Select(p => p.life), hand = g.players.Select(p => p.Hand.Count), known = g.players.Select(p => p.revealedHandCards.Count),
            moves = side.Select(x => x.Moves), odds = side.Select(x => x.Odds), acts = train ? side.Select(x => x.Acts) : null, x = train ? side.Select(x => x.X) : null, value = oddsOnly ? null : u,
            value2 = oddsOnly ? null : u2, dealt = weights == null || puzzle ? null : weights.Select(w => w.Check()), board = !puzzle ? null : HandWeights.Board(g, mover, weights, deals, side.Select(x => x.Moves).ToArray()),
        });
    }

    public void Run(TextWriter o, int games, int threads, double maxMinutes)
    {
        var all = new Clock(); int next = 0, done = 0, early = 0, failed = 0; foreach (var x in nets) _ = x.bot.Encoder;
        void Work()
        {
            for (int k; (k = Interlocked.Increment(ref next)) <= games && all.Elapsed.TotalMinutes < maxMinutes;)
            {
                int s = seed * 100000 + k;
                try
                {
                    var rng = new Random(s * 7919); var g = Match.Create(new MatchSetup(EndgameCount.Characters[rng.Next(EndgameCount.Characters.Length)], EndgameCount.Gems[rng.Next(EndgameCount.Gems.Length)],
                        EndgameCount.Characters[rng.Next(EndgameCount.Characters.Length)], EndgameCount.Gems[rng.Next(EndgameCount.Gems.Length)], AIDifficulty.Hard, AIDifficulty.Hard, s));
                    var st = new NetBot.NetBot.Rules(); int want = 1 + k % MaxCombat, combat = 0; string line = null; var past = new List<HandWeights.Past>();
                    for (int t = 0; t < 4000; t++)
                    {
                        var d = Actions.Legal(g); if (d == null) { Interlocked.Increment(ref early); break; }
                        if (d.Phase == OpenerSearch.FirstOpener && (++combat == want || weigh > 0 && combat > want && combat <= LastCombat))
                        {
                            var c = g.Clone(); c.undoStates.Clear(); line = Position(c, s, combat, d.Actor, past); if (line != null) break;
                            if (weigh == 0) { Interlocked.Increment(ref failed); break; }
                        }
                        st.Enter(d, g.turnNumber); string m = d.Moves.Count == 1 ? d.Moves[0] : judge.Choose(g, d, st, rng) is { Rescue: false } p ? p.Move : null;
                        if (m == null) { Interlocked.Increment(ref failed); break; }
                        if (weigh > 0 && d.Moves.Count > 1) { var c = g.Clone(); c.undoStates.Clear(); past.Add(new(c, d.Actor, d.Phase, m)); }
                        st.Observe(d.Phase, m, d.Actor, g.turnNumber); g.HandleMove(m, d.Actor, false, out _);
                    }
                    if (line != null) lock (o) { o.WriteLine(line); o.Flush(); done++; }
                }
                catch (Exception e) { Interlocked.Increment(ref failed); Console.WriteLine($"game {s}: {e.GetType().Name} {e.Message.Split('\n')[0]} {e.StackTrace?.Split('\n')[0].Trim()}"); }
            }
        }
        var ts = Enumerable.Range(0, threads).Select(_ => new Thread(Work, 64 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal }).ToList();
        foreach (var t in ts) t.Start(); foreach (var t in ts) t.Join();
        Console.WriteLine($"{done} positions, {early} games over before their combat, {failed} failed, {all.Elapsed.TotalMinutes:F1} min");
        foreach (var (why, n) in Lost.OrderByDescending(x => x.Value)) Console.WriteLine($"  {n} copies: {why}");
        foreach (var (why, n) in Skipped.OrderByDescending(x => x.Value)) Console.WriteLine($"  {n} combats passed over: {why}");
    }
}
