using System.Globalization;

namespace Yomi.Headless;

/// <summary>
/// Look-ahead planner for the choices between combats (rules-review idea 1; Cale: model the next two combats, because resources refresh at the turn change). For every legal move of a
/// decision that is neither a combat opener nor a combo, the game is played on from copies with the cards the player cannot see redrawn (OpenerSearch.Determinize), both seats following the
/// built-in AI plus some random moves, through the next COMBATS combats and their combos to the first decision after them. That state is scored like the combo planner's (life, cards, meter, knockdown,
/// edge at the ledger's prices). Every option of a repeat gets the same redraw and random stream, and the inner agent's move is replaced only when another beats it by Z standard errors.
/// Agent names: "main" = "main:2,16,2" = combats, repeats, Z.
/// The other side's combat choices are the built-in AI's, not a solved mix: this measures what planning is worth before a payoff matrix is built.
/// </summary>
public sealed partial class MainAgent(IAgent inner, int combats, int reps, double z) : IAgent
{
    const double Eps = 0.1; const int MaxSteps = 600;
    public static MainAgent Parse(string name, IAgent inner)
    {
        var p = (name.Contains(':') ? name[(name.IndexOf(':') + 1)..] : "2,16,2").Split(',');
        if (p.Length != 3) throw new ArgumentException($"main planner '{name}': need combats,repeats,z");
        return new MainAgent(inner, int.Parse(p[0]), int.Parse(p[1]), double.Parse(p[2], CultureInfo.InvariantCulture));
    }

    public string Choose(YRulesGame g, Actions.Decision d, Random rng)
    {
        string own = inner.Choose(g, d, rng);
        return Plan(g, d, own, rng);
    }

    /// <summary>The planned move for a decision between combats; <paramref name="own"/> (another player's choice) for every other decision and when nothing is clearly better.</summary>
    public string Plan(YRulesGame g, Actions.Decision d, string own, Random rng)
    {
        if (!Plans(d, own)) return own;
        int n = d.Moves.Count, b = d.Moves.IndexOf(own), seed = rng.Next();
        var v = new double[n, reps];
        for (int r = 0; r < reps; r++)
            for (int i = 0; i < n; i++) v[i, r] = i != b && BackOut(d.Moves[i]) ? double.NaN : Play(g, d, d.Moves[i], unchecked(seed + r * 7919));
        return Pick(d, own, v, z);
    }

    /// <summary>The score for the mover after this move and the next combats; NaN when the copy fails or never gets there.</summary>
    double Play(YRulesGame g, Actions.Decision d, string move, int seed)
    {
        int me = d.Actor, openers = 0, steps = 0;
        var rng = new Random(seed);
        try
        {
            var c = Copy(g, me, move, rng);
            for (; steps < MaxSteps; steps++)
            {
                var e = Actions.Legal(c);
                if (e == null) return Prices.Score(c, me, true, 100);
                if (e.Moves.Count == 0) return double.NaN;
                if (openers >= 2 * combats && !ComboAgent.IsCombo(e)) return Prices.Score(c, me, false);
                string m = rng.NextDouble() < Eps ? e.Moves[rng.Next(e.Moves.Count)] : BuiltinAgent.Instance.Choose(c, e, rng);
                if (!Batch.IsLegal(e, m)) m = e.Moves.Contains("c_done") ? "c_done" : e.Moves[rng.Next(e.Moves.Count)];
                c.HandleMove(m, e.Actor, false, out _);
                if (Opener(e.Phase)) openers++;
            }
            return double.NaN;
        }
        catch { return double.NaN; }
        finally { Interlocked.Add(ref Steps, steps); }
    }
}
