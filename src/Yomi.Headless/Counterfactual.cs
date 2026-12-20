namespace Yomi.Headless;

/// <summary>
/// counterfactual: for in-between decisions of seat 0 (everything outside the combat openers), play every legal option forward from the
/// real game state (the real hidden hands) to the end of the next combat, R times per option, and print one line per (decision, option, repeat).
/// Both seats continue with the builtin AI (plus eps random moves, since the AI is deterministic); every repeat uses the same random stream for all
/// options. Columns (tab separated): game turn phase nmoves option rep life0 life1 life0_after life1_after reached blocks dodges attacks throws chosen
/// where blocks..throws count seat 0's hand at the next combat's first opener (what the choice left in hand) and chosen is the move actually played.
///   counterfactual --games 200 --seed 1 --reps 4 --per-game 3 [--agent builtin] > cf.tsv
/// SelfPlayServer calls Branch from its own games (selfplay-serve --cf-out file --cf-p 0.03 --cf-reps 6) so the chosen move is a net's.
/// </summary>
public static class Counterfactual
{
    static readonly Dictionary<string, StreamWriter> writers = new();
    /// <summary>One writer per file for the whole process (a worker runs many jobs; each would otherwise open the same file again).</summary>
    public static StreamWriter Writer(string path)
    {
        lock (writers)
        {
            if (!writers.TryGetValue(path, out var w)) writers[path] = w = new StreamWriter(new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };
            return w;
        }
    }

    /// <summary>Where a branch's time goes (ticks): copying the game, applying moves, listing legal moves, the agent's choice. Printed by Run to stderr.</summary>
    public static long TCopy, TMove, TLegal, TAgent, NCopy, NMove, NAgent;
    /// <summary>YOMI_CF_SHORT=1: stop each rollout once the three-combat damage balance is known (the dataset's score; the rollout winner is then -1).
    /// YOMI_CF_PRUNE=m: after 3 repeats, stop repeating options whose mean three-combat balance is more than m life below the best option's (they keep their 3 repeats).</summary>
    static readonly bool Short = Environment.GetEnvironmentVariable("YOMI_CF_SHORT") == "1";
    static readonly double Prune = double.TryParse(Environment.GetEnvironmentVariable("YOMI_CF_PRUNE"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var pm) ? pm : 0;
    /// <summary>YOMI_CF_DETERMINIZE=1: each repeat starts from a copy in which the cards the branching seat cannot see (the opponent's unrevealed hand and deck, its own deck order) are redrawn
    /// (OpenerSearch.Determinize), the same redraw for every option of that repeat; the score then estimates the average over what the seat does not know, not the one deal that happened.</summary>
    static readonly bool Det = Environment.GetEnvironmentVariable("YOMI_CF_DETERMINIZE") == "1";
    static long Now() => System.Diagnostics.Stopwatch.GetTimestamp();
    static bool IsOpener(string phase) => phase == "25" || phase == "26";
    public static bool Eligible(Actions.Decision d, int seat) => d.Actor == seat && d.Target == seat && !IsOpener(d.Phase) && d.Moves.Count >= 2;

    public static void Branch(YRulesGame g, Actions.Decision d, int seat, int gameId, int seed, string chosen, int reps, double eps, IAgent agent, TextWriter o,
                              TextWriter ds = null, FullEncoder enc = null)
    {
        var sum = new double[d.Moves.Count]; var cnt = new int[d.Moves.Count];
        var drop = new bool[d.Moves.Count];
        var s4 = new double[d.Moves.Count]; var c4 = new int[d.Moves.Count]; var s8 = new double[d.Moves.Count]; var c8 = new int[d.Moves.Count];   // the same scores from the first 4 and the first 8 repeats only (label-noise tests)
        for (int r = 0; r < reps; r++)
        {
            for (int oi = 0; oi < d.Moves.Count; oi++)
            {
                if (drop[oi]) continue;
                long t0 = Now();
                var c = Det ? OpenerSearch.Determinize(g, seat, new Random(unchecked(seed * 131 + g.turnNumber * 17 + r))) : new YRulesGame(g, false, false);   // a copy of the real state, hidden cards included (or redrawn)
                Interlocked.Add(ref TCopy, Now() - t0); Interlocked.Increment(ref NCopy);
                var crng = new Random(unchecked(seed * 31 + g.turnNumber * 7 + r));
                double l0 = g.players[seat].life, l1 = g.players[1 - seat].life;
                int openers = 0, steps = 0, bl = -1, dg = -1, at = -1, th = -1; bool reached = false; var cum = new[] { "x", "x", "x" }; string win = "-1"; double a0 = double.NaN, a1 = double.NaN;
                try
                {
                    t0 = Now(); c.HandleMove(d.Moves[oi], d.Actor, false, out _); Interlocked.Add(ref TMove, Now() - t0); Interlocked.Increment(ref NMove);
                    while (steps++ < 1500)
                    {
                        t0 = Now(); var e = Actions.Legal(c); Interlocked.Add(ref TLegal, Now() - t0);
                        if (e == null || e.Moves.Count == 0) { try { win = c.GetWinnerPlayerIdx() == seat ? "1" : "0"; } catch { } break; }
                        bool op = IsOpener(e.Phase);
                        if (op && openers == 0)
                        {
                            bl = dg = at = th = 0;
                            foreach (var h in c.players[seat].Hand)
                                switch (h.data.type) { case CardType.Dodge: dg++; break; case CardType.Attack: at++; break; case CardType.Throw: th++; break; case CardType.LowBlock: case CardType.HighBlock: case CardType.FullBlock: bl++; break; }
                        }
                        t0 = Now(); string m = crng.NextDouble() < eps ? e.Moves[crng.Next(e.Moves.Count)] : agent.Choose(c, e, crng); Interlocked.Add(ref TAgent, Now() - t0); Interlocked.Increment(ref NAgent);
                        if (!Batch.IsLegal(e, m)) m = e.Moves.Contains("c_done") ? "c_done" : e.Moves[crng.Next(e.Moves.Count)];
                        t0 = Now(); c.HandleMove(m, e.Actor, false, out _); Interlocked.Add(ref TMove, Now() - t0); Interlocked.Increment(ref NMove);
                        if (op) { openers++; if (openers == 2) { reached = true; a0 = c.players[seat].life; a1 = c.players[1 - seat].life; } if (openers is 4 or 6 or 8) cum[openers / 2 - 2] = ((l1 - c.players[1 - seat].life) - (l0 - c.players[seat].life)).ToString(); }
                        if (Short && openers == 6) break;
                    }
                }
                catch { }
                if (reached && cum[1] != "x") { double v = double.Parse(cum[1]); sum[oi] += v; cnt[oi]++; if (r < 4) { s4[oi] += v; c4[oi]++; } if (r < 8) { s8[oi] += v; c8[oi]++; } }
                lock (o) o.WriteLine($"{gameId}\t{g.turnNumber}\t{d.Phase}\t{d.Moves.Count}\t{d.Moves[oi]}\t{r}\t{l0}\t{l1}\t{a0}\t{a1}\t{(reached ? 1 : 0)}\t{bl}\t{dg}\t{at}\t{th}\t{chosen}\t{cum[0]}\t{cum[1]}\t{cum[2]}\t{win}");
            }
            if (Prune > 0 && r == 2)
            {
                double best = double.NegativeInfinity;
                for (int oi = 0; oi < drop.Length; oi++) if (cnt[oi] > 0) best = Math.Max(best, sum[oi] / cnt[oi]);
                for (int oi = 0; oi < drop.Length; oi++) if (cnt[oi] >= 3 && sum[oi] / cnt[oi] < best - Prune) drop[oi] = true;
            }
        }
        if (ds != null && enc != null)
        {
            var parts = new List<string>();
            for (int oi = 0; oi < d.Moves.Count; oi++)
            {
                int a = enc.ActionOf(d.Moves[oi]);
                if (a >= 0 && cnt[oi] >= 3) parts.Add(a + ":" + (sum[oi] / cnt[oi]).ToString("R", System.Globalization.CultureInfo.InvariantCulture));
            }
            if (parts.Count >= 2)
            {
                var feat = new float[enc.Features]; enc.Encode(g, d.Actor, d, feat);
                var sb = new System.Text.StringBuilder();
                for (int i = 0; i < feat.Length; i++) if (feat[i] != 0) sb.Append(i).Append(':').Append(feat[i].ToString("R", System.Globalization.CultureInfo.InvariantCulture)).Append(' ');
                // fields 6 and 7: the option scores from the first 4 and the first 8 repeats only (options measured at least 3 times in both; empty with fewer than 8 repeats); field 8: the game's seed, which identifies the game (field 1 is only a slot number within a batch)
                var p4 = new List<string>(); var p8 = new List<string>();
                if (reps >= 8)
                    for (int oi = 0; oi < d.Moves.Count; oi++)
                    {
                        int a = enc.ActionOf(d.Moves[oi]);
                        if (a < 0 || cnt[oi] < 3) continue;
                        if (c4[oi] >= 3) p4.Add(a + ":" + (s4[oi] / c4[oi]).ToString("R", System.Globalization.CultureInfo.InvariantCulture));
                        if (c8[oi] >= 3) p8.Add(a + ":" + (s8[oi] / c8[oi]).ToString("R", System.Globalization.CultureInfo.InvariantCulture));
                    }
                lock (ds) ds.WriteLine($"{gameId}\t{d.Phase}\t{enc.ActionOf(chosen)}\t{string.Join(" ", parts)}\t{sb}\t{string.Join(" ", p4)}\t{string.Join(" ", p8)}\t{seed}");
            }
        }
    }

    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "200"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        int reps = int.Parse(opts.GetValueOrDefault("reps", "4"));
        int perGame = int.Parse(opts.GetValueOrDefault("per-game", "3"));
        var agent = Batch.AgentFor(opts.GetValueOrDefault("agent", "builtin"));
        double eps = double.Parse(opts.GetValueOrDefault("eps", "0.1"), System.Globalization.CultureInfo.InvariantCulture);
        var o = Console.Out;
        for (int gi = 0; gi < games; gi++)
        {
            var s = setup(seed0 + gi);
            var g = Match.Create(s); var rng = new Random(s.Seed ^ 0x5EED); int moves = 0, taken = 0;
            while (moves < 1500)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                string mv = agent.Choose(g, d, rng);
                if (!Batch.IsLegal(d, mv)) mv = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                if (Eligible(d, 0) && taken < perGame && rng.NextDouble() < 0.06) { taken++; Branch(g, d, 0, gi, s.Seed * 31 + moves * 7, mv, reps, eps, agent, o); }
                try { g.HandleMove(mv, d.Actor, false, out _); } catch { break; }
                moves++;
            }
        }
        double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        Console.Error.WriteLine($"profile: copy {TCopy * f:F0} ms ({NCopy} copies, {TCopy * f / Math.Max(1, NCopy):F3} ms each); moves {TMove * f:F0} ms ({NMove}, {TMove * f / Math.Max(1, NMove):F3} each); legal {TLegal * f:F0} ms; agent {TAgent * f:F0} ms ({NAgent}, {TAgent * f / Math.Max(1, NAgent):F3} each)");
        return 0;
    }
}
