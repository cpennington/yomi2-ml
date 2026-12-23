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
public sealed class MainAgent(IAgent inner, int combats, int reps, double z) : IAgent
{
    const double Eps = 0.1; const int MaxSteps = 600;
    static readonly ComboAgent Prices = ComboAgent.Parse("combo", null);
    /// <summary>Totals of the process: decisions planned, moves played on copies, choices that differ from the inner agent's.</summary>
    public static long Planned, Steps, Differ;

    public static MainAgent Parse(string name, IAgent inner)
    {
        var p = (name.Contains(':') ? name[(name.IndexOf(':') + 1)..] : "2,16,2").Split(',');
        if (p.Length != 3) throw new ArgumentException($"main planner '{name}': need combats,repeats,z");
        return new MainAgent(inner, int.Parse(p[0]), int.Parse(p[1]), double.Parse(p[2], CultureInfo.InvariantCulture));
    }

    internal static bool Opener(string phase) => phase is OpenerSearch.FirstOpener or OpenerSearch.SecondOpener;

    public string Choose(YRulesGame g, Actions.Decision d, Random rng)
    {
        string own = inner.Choose(g, d, rng);
        return Plan(g, d, own, rng);
    }

    /// <summary>Never offered to the planner: they only take a step back, which could loop (the nets cannot play them either, YOMI_NO_BACKOUT). They stay possible as the inner agent's own move.</summary>
    static bool BackOut(string m) => m.Contains("c_cancel") || m.EndsWith("c_undo") || m.Contains("c_toggle_");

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

    static YRulesGame Copy(YRulesGame g, int me, string move, Random rng)
    {
        var c = OpenerSearch.Determinize(g, me, rng);
        c.randomGen._rng._state = (ulong)rng.NextInt64();   // the real game's random stream must not be known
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
    internal sealed class NetPlan(YRulesGame g, Actions.Decision d, string own, int combats, int reps, double z, int seed, bool worst = false)
    {
        public readonly Actions.Decision D = d;
        readonly double[,] v = new double[d.Moves.Count, reps];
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
        public double Value(YRulesGame c, bool over) => (worst ? -1 : 1) * (over ? Prices.Score(c, d.Actor, true, 100) : Prices.Score(c, d.Actor, false));
        public void Record(int cell, double x) { v[cell / reps, cell % reps] = x; open--; }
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
