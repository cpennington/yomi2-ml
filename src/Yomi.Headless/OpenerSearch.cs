namespace Yomi.Headless;

/// <summary>
/// One-step search at the combat openers (phase 25: active player's opener, phase 26: defender's), the
/// full-game version of the mini-game's hand-aware per-turn re-solve.
///
/// For N samples of the hidden state (the opponent's unrevealed hand cards and both decks, redrawn from the
/// cards they could be), it plays every (my opener, opponent opener) pair on a copy of the game and values
/// the next decision point with the network's value head (requested from the driver as extra rows), or the
/// result if the game ended. It then solves max_x mean_s min_{y_s} x' M_s y_s: one mix for me (I do not see the
/// opponent's hand) and a separate best reply per sample for the opponent (who does), by regret matching.
///
/// When I am the defender, the opponent has already committed face down; the search starts from a snapshot
/// taken just before that commit, so its card is redrawn like the rest of its hand.
/// </summary>
public sealed class OpenerSearch
{
    public const string FirstOpener = "25", SecondOpener = "26";

    readonly FullEncoder enc;
    public OpenerSearch(FullEncoder enc) { this.enc = enc; }

    public sealed class Job
    {
        public int Me;
        public int[] MyActions;                         // action ids, in the order of the matrix rows
        public List<int[]> OppActions = new();          // per sample, action ids of the columns
        public List<double[,]> M = new();               // per sample, value to me; NaN until evaluated
        public List<(int s, int a, int b, double sign)> Rows = new();   // evaluation rows for the driver
        public List<float[]> Feats = new();
        public List<byte[]> Masks = new();
    }

    /// <summary>Build the job (expanding all opener pairs), or null if search does not apply here.</summary>
    public Job Build(YRulesGame g, YRulesGame snapshot, Actions.Decision d, int samples, Random rng)
    {
        if (d.Phase != FirstOpener && d.Phase != SecondOpener) return null;
        if (d.Target != d.Actor) return null;   // Mistress Command: leave to the policy
        int me = d.Actor;
        var myActions = d.Moves.Select(enc.ActionOf).Where(a => a >= 0).Distinct().ToArray();
        if (myActions.Length < 2) return null;
        bool meFirst = d.Phase == FirstOpener;
        var root = meFirst ? g : snapshot;
        if (root == null) return null;
        var job = new Job { Me = me, MyActions = myActions };
        double[] z = null;
        if (Belief.Shared != null)
        {
            var fx = new float[enc.Features];
            enc.Encode(g, me, d, fx);
            z = Belief.Shared.Z(fx);
        }
        for (int s = 0; s < samples; s++)
        {
            var D = Determinize(root, me, rng, z);
            var d1 = Actions.Legal(D);
            if (d1 == null || d1.Phase != FirstOpener) return null;
            int first = d1.Actor;
            if ((first == me) != meFirst) return null;
            var firstActs = d1.Moves.Select(enc.ActionOf).Where(a => a >= 0).Distinct().ToArray();
            int[] oppActs = null;
            var cells = new List<(int a, int b, YRulesGame after)>();
            foreach (int fa in firstActs)
            {
                var D1 = D.Clone();
                D1.HandleMove(d1.Moves.First(m => enc.ActionOf(m) == fa), first, false, out _);
                var d2 = Actions.Legal(D1);
                if (d2 == null || d2.Phase != SecondOpener) return null;
                var secondActs = d2.Moves.Select(enc.ActionOf).Where(a => a >= 0).Distinct().ToArray();
                if (meFirst) oppActs ??= secondActs;
                foreach (int sa in secondActs)
                {
                    var D2 = D1.Clone();
                    D2.HandleMove(d2.Moves.First(m => enc.ActionOf(m) == sa), 1 - first, false, out _);
                    int myA = meFirst ? fa : sa, oppA = meFirst ? sa : fa;
                    cells.Add((myA, oppA, D2));
                }
            }
            if (!meFirst) oppActs = firstActs;
            if (oppActs == null || oppActs.Length == 0) return null;
            var M = new double[myActions.Length, oppActs.Length];
            for (int i = 0; i < myActions.Length; i++) for (int j = 0; j < oppActs.Length; j++) M[i, j] = double.NaN;
            foreach (var (a, b, after) in cells)
            {
                int i = Array.IndexOf(myActions, a), j = Array.IndexOf(oppActs, b);
                if (i < 0 || j < 0) continue;
                var dn = Actions.Legal(after);
                if (dn == null)
                {
                    int w = after.GetWinnerPlayerIdx();
                    M[i, j] = w == me ? 1 : w == 1 - me ? -1 : 0;
                    continue;
                }
                var f = new float[enc.Features];
                enc.Encode(after, dn.Actor, dn, f);
                var mk = new byte[enc.Actions];
                foreach (var m in dn.Moves) { int x = enc.ActionOf(m); if (x >= 0) mk[x] = 1; }
                job.Rows.Add((job.M.Count, i, j, dn.Actor == me ? 1 : -1));
                job.Feats.Add(f); job.Masks.Add(mk);
            }
            job.M.Add(M);
            job.OppActions.Add(oppActs);
        }
        return job;
    }

    /// <summary>Fill in the evaluated rows and solve; returns my mixed strategy over job.MyActions.</summary>
    public double[] Solve(Job job, float[] values, int iters = 1000) => Solve(job, values, out _, iters);

    /// <summary>As Solve, and q[i]: the value of my action i against the opponent's average strategy, over samples.</summary>
    public double[] Solve(Job job, float[] values, out double[] q, int iters = 1000)
    {
        for (int r = 0; r < job.Rows.Count; r++)
        {
            var (s, a, b, sign) = job.Rows[r];
            job.M[s][a, b] = sign * values[r];
        }
        int nA = job.MyActions.Length, S = job.M.Count;
        // A row I cannot play in a sample (my hand is fixed, so this is rare) counts as a loss there.
        foreach (var M in job.M)
            for (int i = 0; i < nA; i++) for (int j = 0; j < M.GetLength(1); j++) if (double.IsNaN(M[i, j])) M[i, j] = -1;
        var rx = new double[nA]; var ax = new double[nA]; var x = new double[nA];
        var ry = job.M.Select(M => new double[M.GetLength(1)]).ToArray();
        var y = job.M.Select(M => new double[M.GetLength(1)]).ToArray();
        var ay = job.M.Select(M => new double[M.GetLength(1)]).ToArray();
        for (int t = 1; t <= iters; t++)
        {
            Rm(rx, x);
            for (int s = 0; s < S; s++) Rm(ry[s], y[s]);
            var ux = new double[nA];
            for (int s = 0; s < S; s++)
            {
                var M = job.M[s]; int nB = M.GetLength(1);
                var uy = new double[nB];
                for (int i = 0; i < nA; i++)
                    for (int j = 0; j < nB; j++) { ux[i] += y[s][j] * M[i, j] / S; uy[j] -= x[i] * M[i, j]; }
                double vy = 0; for (int j = 0; j < nB; j++) vy += y[s][j] * uy[j];
                for (int j = 0; j < nB; j++) ry[s][j] = Math.Max(ry[s][j] + uy[j] - vy, 0);
            }
            double vx = 0; for (int i = 0; i < nA; i++) vx += x[i] * ux[i];
            for (int i = 0; i < nA; i++) { rx[i] = Math.Max(rx[i] + ux[i] - vx, 0); ax[i] += t * x[i]; }
            for (int s = 0; s < S; s++) for (int j = 0; j < y[s].Length; j++) ay[s][j] += t * y[s][j];
        }
        q = new double[nA];
        for (int s = 0; s < S; s++)
        {
            var M = job.M[s]; int nB = M.GetLength(1); double zy = ay[s].Sum();
            for (int i = 0; i < nA; i++) for (int j = 0; j < nB; j++) q[i] += ay[s][j] / zy * M[i, j] / S;
        }
        double z = ax.Sum();
        for (int i = 0; i < nA; i++) ax[i] /= z;
        return ax;
    }

    static void Rm(double[] r, double[] p)
    {
        double z = 0; foreach (var v in r) z += v;
        for (int i = 0; i < r.Length; i++) p[i] = z > 0 ? r[i] / z : 1.0 / r.Length;
    }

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
