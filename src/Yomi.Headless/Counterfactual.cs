namespace Yomi.Headless;

/// <summary>
/// counterfactual: for in-between decisions of seat 0 (everything outside the combat openers), play every legal option forward from the
/// real game state (the real hidden hands) to the end of the next combat, R times per option, and print one line per (decision, option, repeat).
/// Both seats continue with the builtin AI; every repeat uses the same random stream for all options (common random numbers), so the
/// differences between options are not just sampling noise. Output (tab separated): game turn phase nmoves option rep life0 life1 life0_after life1_after combat_reached
///   counterfactual --games 200 --seed 1 --reps 4 --per-game 3 [--agent builtin] > cf.tsv
/// </summary>
public static class Counterfactual
{
    static bool IsOpener(string phase) => phase == "25" || phase == "26";

    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "200"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        int reps = int.Parse(opts.GetValueOrDefault("reps", "4"));
        int perGame = int.Parse(opts.GetValueOrDefault("per-game", "3"));
        var agent = Batch.AgentFor(opts.GetValueOrDefault("agent", "builtin"));
        double eps = double.Parse(opts.GetValueOrDefault("eps", "0.1"), System.Globalization.CultureInfo.InvariantCulture);   // chance a continuation move is random (the builtin AI itself is deterministic, so repeats would be identical)
        var o = Console.Out;
        for (int gi = 0; gi < games; gi++)
        {
            var s = setup(seed0 + gi);
            var g = Match.Create(s); var rng = new Random(s.Seed ^ 0x5EED); int moves = 0, taken = 0;
            while (moves < 1500)
            {
                var d = Actions.Legal(g);
                if (d == null || d.Moves.Count == 0) break;
                if (d.Actor == 0 && d.Target == 0 && !IsOpener(d.Phase) && d.Moves.Count >= 2 && taken < perGame && rng.NextDouble() < 0.06)
                {
                    taken++;
                    for (int oi = 0; oi < d.Moves.Count; oi++)
                        for (int r = 0; r < reps; r++)
                        {
                            var c = new YRulesGame(g, false, false);   // a copy of the real state, hidden cards included
                            var crng = new Random(unchecked(s.Seed * 31 + moves * 7 + r));
                            double l0 = g.players[0].life, l1 = g.players[1].life;
                            int openers = 0, steps = 0; bool reached = false;
                            try
                            {
                                c.HandleMove(d.Moves[oi], d.Actor, false, out _);
                                while (steps++ < 400)
                                {
                                    var e = Actions.Legal(c);
                                    if (e == null || e.Moves.Count == 0) break;
                                    string m = crng.NextDouble() < eps ? e.Moves[crng.Next(e.Moves.Count)] : agent.Choose(c, e, crng);
                                    if (!Batch.IsLegal(e, m)) m = e.Moves.Contains("c_done") ? "c_done" : e.Moves[crng.Next(e.Moves.Count)];
                                    bool op = IsOpener(e.Phase);
                                    c.HandleMove(m, e.Actor, false, out _);
                                    if (op && ++openers == 2) { reached = true; break; }
                                }
                            }
                            catch { }
                            o.WriteLine($"{gi}\t{g.turnNumber}\t{d.Phase}\t{d.Moves.Count}\t{d.Moves[oi]}\t{r}\t{l0}\t{l1}\t{c.players[0].life}\t{c.players[1].life}\t{(reached ? 1 : 0)}");
                        }
                }
                string mv = agent.Choose(g, d, rng);
                if (!Batch.IsLegal(d, mv)) mv = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                try { g.HandleMove(mv, d.Actor, false, out _); } catch { break; }
                moves++;
            }
        }
        return 0;
    }
}
