namespace Yomi.Mini;

/// <summary>
/// Decision-time search as the full game could run it, graded exactly here. At the start of a turn the searching player ("me") knows one hand and can only sample the others, so
/// every information state of mine is solved on its own: K opponent hands and K hands I could hold (my real one among them) are drawn from the blueprint's ranges, that turn is solved with CFR+, the
/// start of the next turn is valued by the blueprint (or, with multi, by the continuation the opponent likes best), and only my real hand's mix is kept.
///   known  = I alone, with my real hand: the opponent answers as if it saw my hand. This is what the full game's OpenerSearch does.
///   range  = my other possible hands are in the solve too, so the opponent's reply cannot depend on my hand.
///   safe   = each opponent hand may take its blueprint value instead of entering (the re-solve gadget).
///   pull   = both sides pay pull * KL(mix || blueprint) at each info set, which keeps the solution near the blueprint's mix.
///   opener = only the card choices are solved; combo decisions stay with the blueprint.
/// samples 0 = every hand, weighted by the blueprint's reach. draws = searches with their own samples whose mixes are averaged: a player samples anew at every decision, so an
/// opponent faces the average over samples and cannot learn one sample's mistakes.
/// </summary>
public sealed class HandSearch
{
    public sealed record Options(bool Known, bool Safe, bool Multi, double Pull, bool OpenerOnly, int Samples, int Iters, double Bias = 5, int Seed = 1, double Noise = 0, int Draws = 1);

    readonly GameTree t; readonly double[] bp, nodeV, rc; readonly double[][] rp; readonly int[] parent, turn; readonly string[] pubOf; readonly double[][][] leafOpts;
    readonly Dictionary<string, List<int>> groups = new();
    readonly int[][] leafInfo;   // [player][node]: the player's next info set below a leaf, -1 none
    readonly int[][] state;      // [player][root node]: id of the player's information state at a turn's start

    public HandSearch(GameTree tree, double[] sigma, double bias)
    {
        t = tree; bp = sigma; nodeV = Eval.NodeValues(t, sigma);
        parent = new int[t.Nodes]; turn = new int[t.Nodes]; pubOf = new string[t.Nodes]; Array.Fill(parent, -1);
        for (int n = 0; n < t.Nodes; n++) for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) parent[t.Child[e]] = n;
        rc = new double[t.Nodes]; rp = [new double[t.Nodes], new double[t.Nodes]]; rc[0] = rp[0][0] = rp[1][0] = 1;
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] == GameTree.Decision)
            {
                string key = t.Key[t.Infoset[n]], pub = key[(key.IndexOf('|', 2) + 1)..]; int cut = pub.LastIndexOf(';');
                pubOf[n] = cut >= 0 ? pub[..(cut + 1)] : ""; turn[n] = pubOf[n].Count(c => c == ';');
            }
            else turn[n] = parent[n] >= 0 ? turn[parent[n]] : 0;
            if (t.Type[n] == GameTree.Terminal) continue;
            for (int j = 0; j < t.EdgeCount[n]; j++)
            {
                int c = t.Child[t.EdgeStart[n] + j]; rc[c] = rc[n]; rp[0][c] = rp[0][n]; rp[1][c] = rp[1][n];
                if (t.Type[n] == GameTree.ChanceNode) rc[c] *= t.Prob[t.EdgeStart[n] + j]; else rp[t.Player[n]][c] *= bp[t.IsActionOffset[t.Infoset[n]] + j];
            }
        }
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] != GameTree.Decision) continue;
            int a = parent[n]; while (a >= 0 && t.Type[a] != GameTree.Decision) a = parent[a];
            if (a >= 0 && turn[a] == turn[n]) continue;
            if (!groups.TryGetValue(pubOf[n], out var l)) groups[pubOf[n]] = l = new(); l.Add(n);
        }
        leafInfo = [new int[t.Nodes], new int[t.Nodes]]; state = [new int[t.Nodes], new int[t.Nodes]];
        foreach (var x in leafInfo) Array.Fill(x, -1);
        // children have higher numbers than their parents, so one backward pass finds the next info set of each player
        for (int n = t.Nodes - 1; n >= 0; n--)
            for (int p = 0; p < 2; p++)
            {
                if (t.Type[n] == GameTree.Decision && t.Player[n] == p) { leafInfo[p][n] = t.Infoset[n]; continue; }
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n] && leafInfo[p][n] < 0; e++) leafInfo[p][n] = leafInfo[p][t.Child[e]];
            }
        var synth = new Dictionary<string, int>();
        foreach (var (pub, roots) in groups)
            foreach (int r in roots)
                for (int p = 0; p < 2; p++)
                {
                    int s = leafInfo[p][r];
                    if (s >= 0 && KeyTurn(s) == turn[r]) { state[p][r] = s; continue; }
                    int c = r, a = parent[r]; while (a >= 0 && !(t.Type[a] == GameTree.Decision && t.Player[a] == p)) { c = a; a = parent[a]; }
                    string sk = $"{p}:{(a < 0 ? -1 : t.Infoset[a])}:{(a < 0 ? 0 : Array.IndexOf(t.Child, c, t.EdgeStart[a], t.EdgeCount[a]) - t.EdgeStart[a])}:{pub}";
                    if (!synth.TryGetValue(sk, out int id)) synth[sk] = id = t.Infosets + synth.Count;
                    state[p][r] = id;
                }
        // the opponent's continuations at the horizon (Brown, Sandholm and Amos 2018): blueprint, its best reply to the blueprint, and the blueprint biased towards each action
        leafOpts = new double[2][][]; var labels = t.IsActions.SelectMany(x => x).Distinct().OrderBy(x => x).ToArray();
        for (int q = 0; q < 2; q++)
        {
            int op = 1 - q; var list = new List<double[]> { nodeV }; var (_, br) = Eval.BestResponse(t, bp, op); var pol = (double[])bp.Clone();
            for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == op && br[s] >= 0) for (int a = 0; a < t.IsActionCount[s]; a++) pol[t.IsActionOffset[s] + a] = a == br[s] ? 1 : 0;
            list.Add(Eval.NodeValues(t, pol));
            foreach (var lab in labels)
            {
                pol = (double[])bp.Clone();
                for (int s = 0; s < t.Infosets; s++)
                {
                    if (t.IsPlayer[s] != op) continue; int o = t.IsActionOffset[s]; double z = 0;
                    for (int a = 0; a < t.IsActionCount[s]; a++) { if (t.IsActions[s][a] == lab) pol[o + a] *= bias; z += pol[o + a]; }
                    if (z > 0) for (int a = 0; a < t.IsActionCount[s]; a++) pol[o + a] /= z;
                }
                list.Add(Eval.NodeValues(t, pol));
            }
            leafOpts[q] = list.ToArray();
        }
    }

    int KeyTurn(int s) { string k = t.Key[s]; int n = 0; for (int i = k.IndexOf('|', 2) + 1; i < k.Length; i++) if (k[i] == ';') n++; return n; }

    public double[] Run(Options o, int threads)
    {
        if (o.Draws > 1)
        {
            var sum = new double[bp.Length];
            for (int d = 0; d < o.Draws; d++) { var one = Run(o with { Draws = 1, Seed = o.Seed + d }, threads); for (int a = 0; a < sum.Length; a++) sum[a] += one[a] / o.Draws; }
            return sum;
        }
        var res = (double[])bp.Clone();
        var jobs = new List<(List<int> roots, int me, int mine)>();
        foreach (var roots in groups.Values)
            for (int me = 0; me < 2; me++)
                foreach (int s in roots.Select(r => state[me][r]).Distinct()) if (s < t.Infosets) jobs.Add((roots, me, s));
        Parallel.ForEach(jobs.Select((j, i) => (j, i)), new ParallelOptions { MaxDegreeOfParallelism = threads }, x =>
            new Solve(this, o, x.j.roots, x.j.me, x.j.mine, new Random(o.Seed * 1000003 + x.i)).Run(res));
        return res;
    }

    /// <summary>One information state of the searching player at one turn's start.</summary>
    sealed class Solve
    {
        readonly HandSearch h; readonly Options o; readonly GameTree t; readonly List<int> roots = new(); readonly List<double[]> w = new(); readonly int me, mine, T0; readonly Random rng;
        sealed class Info { public double[] R, S, X; public double W; }
        readonly Dictionary<int, Info> info = new(); readonly Dictionary<int, Info> cont = new();
        readonly Dictionary<int, double> noise = new();

        public Solve(HandSearch h, Options o, List<int> all, int me, int mine, Random rng)
        {
            (this.h, this.o, t, this.me, this.mine, this.rng) = (h, o, h.t, me, mine, rng); T0 = h.turn[all[0]];
            int op = 1 - me; var mass = new[] { new Dictionary<int, double>(), new Dictionary<int, double>() };
            foreach (int r in all)
            {
                double c = h.rc[r] * h.rp[0][r] * h.rp[1][r];
                for (int p = 0; p < 2; p++) mass[p][h.state[p][r]] = mass[p].GetValueOrDefault(h.state[p][r]) + c;
            }
            var f = new Dictionary<int, double>[2];
            for (int p = 0; p < 2; p++)
            {
                double z = mass[p].Values.Sum();
                if (z <= 0) { foreach (int k in mass[p].Keys.ToArray()) mass[p][k] = 1; z = mass[p].Count; }
                if (p == me && o.Known) { f[p] = new() { [mine] = 1 }; continue; }
                if (o.Samples == 0) { f[p] = mass[p].ToDictionary(k => k.Key, _ => 1.0); if (p == me && mass[p][mine] <= 0) f[p][mine] = 1; continue; }
                var ks = mass[p].Keys.ToArray(); var cnt = new Dictionary<int, double>();
                // my real hand is in the solve at its own probability, not as one of K samples: at 1/K the opponent's reply would aim at it
                int m = o.Samples; double u0 = rng.NextDouble(); double own = p == me ? mass[p][mine] : 0;
                if (own > 0) { z -= own; ks = ks.Where(k => k != mine).ToArray(); }
                for (int i = 0; i < m; i++)   // evenly spaced draws: less spread than independent ones
                {
                    double u = (i + u0) / m * z; int k = 0; while (k < ks.Length - 1 && (u -= mass[p][ks[k]]) > 0) k++;
                    if (ks.Length > 0) cnt[ks[k]] = cnt.GetValueOrDefault(ks[k]) + 1;
                }
                f[p] = cnt.ToDictionary(k => k.Key, k => k.Value / m / Math.Max(mass[p][k.Key] / z, 1e-9));
                if (p == me) f[p][mine] = 1;
            }
            foreach (int r in all)
                if (f[0].TryGetValue(h.state[0][r], out double a) && f[1].TryGetValue(h.state[1][r], out double b))
                {
                    double ra = h.rp[0][r], rb = h.rp[1][r];
                    if (me == 0 && h.state[0][r] == mine && ra <= 0) ra = 1e-6; if (me == 1 && h.state[1][r] == mine && rb <= 0) rb = 1e-6;
                    roots.Add(r); w.Add([a * ra, b * rb]);
                }
        }

        Info At(int s)
        {
            if (info.TryGetValue(s, out var x)) return x;
            int n = t.IsActionCount[s]; x = new Info { R = new double[n], S = new double[n], X = new double[n] };
            if (Fixed(s)) for (int a = 0; a < n; a++) x.X[a] = h.bp[t.IsActionOffset[s] + a]; else Array.Fill(x.X, 1.0 / n);
            return info[s] = x;
        }
        bool Fixed(int s) => o.OpenerOnly && t.Key[s].EndsWith('c');
        static void Match(Info x) { double z = 0; foreach (var r in x.R) z += r; for (int a = 0; a < x.X.Length; a++) x.X[a] = z > 0 ? x.R[a] / z : 1.0 / x.X.Length; }

        double Leaf(int n, int i, double piO)
        {
            double sg = i == 0 ? 1 : -1, e = 0;
            if (o.Noise > 0 && !noise.TryGetValue(n, out e)) noise[n] = e = o.Noise * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
            int L = o.Multi ? h.leafInfo[1 - me][n] : -1;
            if (L < 0) return sg * (h.nodeV[n] + e);
            var lo = h.leafOpts[me];
            if (!cont.TryGetValue(L, out var x)) { cont[L] = x = new Info { R = new double[lo.Length], X = new double[lo.Length] }; Array.Fill(x.X, 1.0 / lo.Length); }
            double v = 0; for (int k = 0; k < lo.Length; k++) v += x.X[k] * lo[k][n];
            if (i == 1 - me) for (int k = 0; k < lo.Length; k++) x.R[k] += piO * sg * (lo[k][n] - v);
            return sg * (v + e);
        }

        double Walk(int n, int i, double piI, double piO, int it)
        {
            if (t.Type[n] == GameTree.Terminal) return i == 0 ? t.Value[n] : -t.Value[n];
            if (t.Type[n] == GameTree.Decision && h.turn[n] > T0) return Leaf(n, i, piO);
            int e0 = t.EdgeStart[n], ec = t.EdgeCount[n]; double v = 0;
            if (t.Type[n] == GameTree.ChanceNode) { for (int e = e0; e < e0 + ec; e++) v += t.Prob[e] * Walk(t.Child[e], i, piI, piO * t.Prob[e], it); return v; }
            int s = t.Infoset[n]; var x = At(s);
            if (t.Player[n] != i)
            {
                if (piO == 0 && piI == 0) return 0;
                for (int a = 0; a < ec; a++) if (x.X[a] != 0 || piI != 0) v += x.X[a] * Walk(t.Child[e0 + a], i, piI, piO * x.X[a], it);
                return v;
            }
            Span<double> u = stackalloc double[ec];
            for (int a = 0; a < ec; a++) { u[a] = Walk(t.Child[e0 + a], i, piI * x.X[a], piO, it); v += x.X[a] * u[a]; }
            if (Fixed(s)) return v;
            double pay = 0;
            if (o.Pull > 0)
                for (int a = 0; a < ec; a++)
                {
                    double g = o.Pull * Math.Log(Math.Max(x.X[a], 1e-4) / Math.Max(h.bp[t.IsActionOffset[s] + a], 1e-4));
                    u[a] -= g; pay += x.X[a] * g;
                }
            for (int a = 0; a < ec; a++) { x.R[a] += piO * (u[a] - (v - pay)); x.S[a] += it * piI * x.X[a]; }
            return v - pay;
        }

        public void Run(double[] res)
        {
            int op = 1 - me; double sg = op == 0 ? 1 : -1;
            // the gadget: an opponent hand's blueprint value, summed over my hands, against what it gets by entering
            var alt = new Dictionary<int, double>(); var gate = new Dictionary<int, double[]>();   // gate: regret stay-out, regret enter, entering value
            if (o.Safe)
                for (int k = 0; k < roots.Count; k++)
                {
                    int b = h.state[op][roots[k]]; alt[b] = alt.GetValueOrDefault(b) + h.rc[roots[k]] * w[k][me] * sg * h.nodeV[roots[k]];
                    gate[b] = [0, 0, 0];
                }
            for (int it = 1; it <= o.Iters; it++)
                for (int i = 0; i < 2; i++)
                {
                    foreach (var (s, x) in info) if (!Fixed(s)) Match(x);
                    foreach (var x in cont.Values) { for (int k = 0; k < x.R.Length; k++) x.R[k] = Math.Max(x.R[k], 0); Match(x); }
                    foreach (var g in gate.Values) g[2] = 0;
                    for (int k = 0; k < roots.Count; k++)
                    {
                        int r = roots[k], b = h.state[op][r]; double c = h.rc[r], enter = 1;
                        if (o.Safe) { var g = gate[b]; enter = g[0] + g[1] > 0 ? g[1] / (g[0] + g[1]) : 0.5; }
                        double oppW = w[k][op] * enter;
                        if (i == me) Walk(r, i, w[k][me], c * oppW, it);
                        else { double u = Walk(r, i, oppW, c * w[k][me], it); if (o.Safe) gate[b][2] += c * w[k][me] * u; }
                    }
                    if (o.Safe && i == op)
                        foreach (var (b, g) in gate)
                        {
                            double p = g[0] + g[1] > 0 ? g[1] / (g[0] + g[1]) : 0.5, v = p * g[2] + (1 - p) * alt[b];
                            g[0] = Math.Max(g[0] + alt[b] - v, 0); g[1] = Math.Max(g[1] + g[2] - v, 0);
                        }
                    foreach (var (s, x) in info) if (t.IsPlayer[s] == i) for (int a = 0; a < x.R.Length; a++) x.R[a] = Math.Max(x.R[a], 0);
                }
            // keep my mixes that belong to my real hand: every info set of mine below the roots where I hold it
            var mineSets = new HashSet<int>(); var st = new Stack<int>();
            foreach (int r in roots) if (h.state[me][r] == mine) st.Push(r);
            while (st.Count > 0)
            {
                int n = st.Pop(); if (t.Type[n] == GameTree.Terminal || t.Type[n] == GameTree.Decision && h.turn[n] > T0) continue;
                if (t.Type[n] == GameTree.Decision && t.Player[n] == me) mineSets.Add(t.Infoset[n]);
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) st.Push(t.Child[e]);
            }
            foreach (int s in mineSets)
            {
                if (Fixed(s) || !info.TryGetValue(s, out var x)) continue;
                double z = x.S.Sum(); if (z <= 0) continue;
                for (int a = 0; a < x.S.Length; a++) res[t.IsActionOffset[s] + a] = x.S[a] / z;
            }
        }
    }

    /// <summary>Value to a player using pol against one using the blueprint, averaged over the two seats.</summary>
    public double Versus(double[] pol)
    {
        double v = 0;
        for (int me = 0; me < 2; me++)
        {
            var mix = (double[])bp.Clone();
            for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == me) for (int a = 0; a < t.IsActionCount[s]; a++) mix[t.IsActionOffset[s] + a] = pol[t.IsActionOffset[s] + a];
            v += (me == 0 ? 1 : -1) * Eval.NodeValues(t, mix)[0] / 2;
        }
        return v;
    }
}
