using System.Globalization;

namespace Yomi.Mini;

/// <summary>
/// Range-conditioned value function for depth-limited search (DeepStack / ReBeL style), built and graded on the
/// mini-game. A query is (public state at the start of a turn, P0's range over dealt hands, P1's range over dealt
/// hands); the answer is, for every dealt hand of each player, the value that hand gets in an equilibrium of the
/// rest of the game started from those ranges (a counterfactual best-response value against the opponent's
/// equilibrium strategy, so hands outside the range get a value too).
///
/// The two decks are dealt independently and uniformly (draw 0), so a player's range is a function of that player's
/// own reach alone. A player's private state at a turn start is the dealt hand plus which combos they declined;
/// declines do not change the rest of the game, so ranges and values are kept per dealt hand.
/// </summary>
public static class ValueNet
{
    public const int Turns = 3;      // turns encoded in the public features
    public const int Cards = 7;

    public sealed class TurnIndex
    {
        public readonly int[] Parent, Turn;
        public readonly string[] PubOf;
        /// <summary>Turn-start public state -> the decision nodes that start that turn.</summary>
        public readonly Dictionary<string, List<int>> Groups = new();
        /// <summary>[player][node]: dealt-hand slot of that player at the node, -1 before the deal is known.</summary>
        public readonly int[][] HandOf;
        public readonly Dictionary<string, int> HandSlot = new();
        public readonly List<string> Hands = new();
        public readonly string CardOrder;

        public TurnIndex(GameTree t)
        {
            int N = t.Nodes;
            Parent = new int[N]; Array.Fill(Parent, -1);
            Turn = new int[N]; PubOf = new string[N];
            for (int n = 0; n < N; n++)
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) Parent[t.Child[e]] = n;
            var cards = new SortedSet<char>();
            for (int n = 0; n < N; n++)
            {
                if (t.Type[n] == GameTree.Decision)
                {
                    string key = t.Key[t.Infoset[n]];
                    string pub = key[(key.IndexOf('|', 2) + 1)..];
                    int cut = pub.LastIndexOf(';');
                    PubOf[n] = cut >= 0 ? pub[..(cut + 1)] : "";
                    Turn[n] = PubOf[n].Count(c => c == ';');
                    foreach (char c in Hand(key)) cards.Add(c);
                }
                else { Turn[n] = Parent[n] >= 0 ? Turn[Parent[n]] : 0; PubOf[n] = Parent[n] >= 0 ? PubOf[Parent[n]] : ""; }
            }
            CardOrder = new string(cards.ToArray());
            for (int n = 0; n < N; n++)
            {
                if (t.Type[n] != GameTree.Decision) continue;
                int a = Parent[n];
                while (a >= 0 && t.Type[a] != GameTree.Decision) a = Parent[a];
                if (a >= 0 && Turn[a] == Turn[n]) continue;
                if (!Groups.TryGetValue(PubOf[n], out var l)) Groups[PubOf[n]] = l = new List<int>();
                l.Add(n);
            }
            HandOf = new[] { new int[N], new int[N] };
            for (int j = 0; j < 2; j++)
            {
                Array.Fill(HandOf[j], -1);
                for (int n = 0; n < N; n++)
                {
                    if (t.Type[n] == GameTree.Decision && t.Player[n] == j) HandOf[j][n] = Slot(Hand(t.Key[t.Infoset[n]]));
                    for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) HandOf[j][t.Child[e]] = HandOf[j][n];
                }
            }
        }

        int Slot(string h)
        {
            if (!HandSlot.TryGetValue(h, out int s)) { HandSlot[h] = s = Hands.Count; Hands.Add(h); }
            return s;
        }

        static string Hand(string key)
        {
            int a = key.IndexOf('|') + 1, b = key.IndexOf('|', a);
            string priv = key[a..b];   // d<hand>[k-]...
            int k = priv.IndexOf('k');
            return k < 0 ? priv[1..] : priv[1..k];
        }

        /// <summary>Public features: per turn, one-hot of P0's card, P1's card and the combo card; then the turn.</summary>
        public float[] PubFeatures(string pub)
        {
            var f = new float[Turns * 3 * Cards + Turns];
            var parts = pub.Split(';', StringSplitOptions.RemoveEmptyEntries);
            for (int tt = 0; tt < parts.Length && tt < Turns; tt++)
            {
                string p = parts[tt];   // r<c0><c1>[k<c>]
                int b = tt * 3 * Cards;
                f[b + CardOrder.IndexOf(p[1])] = 1;
                f[b + Cards + CardOrder.IndexOf(p[2])] = 1;
                if (p.Length >= 5 && p[3] == 'k') f[b + 2 * Cards + CardOrder.IndexOf(p[4])] = 1;
            }
            f[Turns * 3 * Cards + Math.Min(parts.Length, Turns - 1)] = 1;
            return f;
        }
    }

    /// <summary>
    /// Solve the rest of the game from the roots of one turn-start public state, with each root's reach for each
    /// player given, by CFR+; return each player's counterfactual best-response value (against the other's average
    /// strategy) at every root. Not thread-safe per buffer: pass one Buffers per thread.
    /// </summary>
    public sealed class Buffers
    {
        public readonly double[] Regret, Ssum, Cur, Avg;
        public Buffers(int na) { Regret = new double[na]; Ssum = new double[na]; Cur = new double[na]; Avg = new double[na]; }
    }

    public static double[][] RangeSolve(GameTree t, List<int> roots, double[][] rootReach, int iters, Buffers buf)
    {
        var infos = new List<int>(); var seen = new HashSet<int>();
        var nodes = new List<int>();
        var st = new Stack<int>();
        foreach (int r in roots) st.Push(r);
        while (st.Count > 0)
        {
            int n = st.Pop(); nodes.Add(n);
            if (t.Type[n] == GameTree.Terminal) continue;
            if (t.Type[n] == GameTree.Decision && seen.Add(t.Infoset[n])) infos.Add(t.Infoset[n]);
            for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) st.Push(t.Child[e]);
        }
        var regret = buf.Regret; var ssum = buf.Ssum; var cur = buf.Cur; var avg = buf.Avg;
        foreach (int s in infos)
            for (int a = 0; a < t.IsActionCount[s]; a++) { regret[t.IsActionOffset[s] + a] = 0; ssum[t.IsActionOffset[s] + a] = 0; }

        double Sub(int n, int i, double piI, double piO, int it)
        {
            if (t.Type[n] == GameTree.Terminal) return i == 0 ? t.Value[n] : -t.Value[n];
            int e0 = t.EdgeStart[n], ec = t.EdgeCount[n];
            if (t.Type[n] == GameTree.ChanceNode)
            {
                double v = 0;
                for (int e = e0; e < e0 + ec; e++) v += t.Prob[e] * Sub(t.Child[e], i, piI, piO * t.Prob[e], it);
                return v;
            }
            int s = t.Infoset[n], o = t.IsActionOffset[s];
            if (t.Player[n] == i)
            {
                Span<double> u = stackalloc double[ec];
                double v = 0;
                for (int a = 0; a < ec; a++) { u[a] = Sub(t.Child[e0 + a], i, piI * cur[o + a], piO, it); v += cur[o + a] * u[a]; }
                for (int a = 0; a < ec; a++) { regret[o + a] += piO * (u[a] - v); ssum[o + a] += it * piI * cur[o + a]; }
                return v;
            }
            if (piO == 0 && piI == 0) return 0;
            double w = 0;
            for (int a = 0; a < ec; a++)
            {
                double p = cur[o + a];
                if (p == 0 && piI == 0) continue;
                w += p * Sub(t.Child[e0 + a], i, piI, piO * p, it);
            }
            return w;
        }

        for (int it = 1; it <= iters; it++)
            for (int i = 0; i < 2; i++)
            {
                foreach (int s in infos)
                {
                    int o = t.IsActionOffset[s], na = t.IsActionCount[s];
                    double z = 0;
                    for (int a = 0; a < na; a++) z += Math.Max(regret[o + a], 0);
                    for (int a = 0; a < na; a++) cur[o + a] = z > 0 ? Math.Max(regret[o + a], 0) / z : 1.0 / na;
                }
                for (int k = 0; k < roots.Count; k++)
                {
                    double pi = rootReach[i][k], po = rootReach[1 - i][k];
                    if (pi == 0 && po == 0) continue;
                    Sub(roots[k], i, pi, po, it);
                }
                foreach (int s in infos)
                    if (t.IsPlayer[s] == i)
                        for (int a = 0; a < t.IsActionCount[s]; a++) regret[t.IsActionOffset[s] + a] = Math.Max(regret[t.IsActionOffset[s] + a], 0);
            }
        foreach (int s in infos)
        {
            int o = t.IsActionOffset[s], na = t.IsActionCount[s];
            double z = 0;
            for (int a = 0; a < na; a++) z += ssum[o + a];
            for (int a = 0; a < na; a++) avg[o + a] = z > 0 ? ssum[o + a] / z : cur[o + a];
        }

        // Counterfactual best response of player j to the other's average strategy, from these roots.
        var res = new double[2][];
        for (int j = 0; j < 2; j++)
        {
            var piO = new Dictionary<int, double>();
            for (int k = 0; k < roots.Count; k++) piO[roots[k]] = rootReach[1 - j][k];
            foreach (int n in nodes)   // nodes are in DFS preorder: parents first
            {
                if (t.Type[n] == GameTree.Terminal) continue;
                double p = piO[n];
                for (int a = 0; a < t.EdgeCount[n]; a++)
                {
                    int e = t.EdgeStart[n] + a;
                    double q = t.Type[n] == GameTree.ChanceNode ? t.Prob[e] : t.Player[n] == j ? 1 : avg[t.IsActionOffset[t.Infoset[n]] + a];
                    piO[t.Child[e]] = p * q;
                }
            }
            var memo = new Dictionary<int, double>();
            var act = new Dictionary<int, int>();
            double V(int n)
            {
                if (memo.TryGetValue(n, out double m)) return m;
                double v;
                if (t.Type[n] == GameTree.Terminal) v = j == 0 ? t.Value[n] : -t.Value[n];
                else if (t.Type[n] == GameTree.ChanceNode)
                {
                    v = 0;
                    for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) v += t.Prob[e] * V(t.Child[e]);
                }
                else if (t.Player[n] != j)
                {
                    v = 0; int o = t.IsActionOffset[t.Infoset[n]];
                    for (int a = 0; a < t.EdgeCount[n]; a++) { double p = avg[o + a]; if (p > 0) v += p * V(t.Child[t.EdgeStart[n] + a]); }
                }
                else v = V(t.Child[t.EdgeStart[n] + Act(t.Infoset[n])]);
                memo[n] = v;
                return v;
            }
            int Act(int s)
            {
                if (act.TryGetValue(s, out int b)) return b;
                int best = 0; double bv = double.NegativeInfinity;
                for (int a = 0; a < t.IsActionCount[s]; a++)
                {
                    double v = 0;
                    foreach (int m in t.IsNodes[s]) { double w = piO.GetValueOrDefault(m); if (w > 0) v += w * V(t.Child[t.EdgeStart[m] + a]); }
                    if (v > bv + 1e-12) { bv = v; best = a; }
                }
                act[s] = best;
                return best;
            }
            res[j] = roots.Select(V).ToArray();
        }
        return res;
    }

    // ---------------------------------------------------------------------------------------------------------
    // Training data

    /// <summary>
    /// vdata: for every turn-start public state of the given turns, draw ranges for both players (from blueprint
    /// ranges with noise, or random), solve the rest of the game from them and record each dealt hand's value.
    /// Writes X (features: public, r0, r1), Y (v0, v1), M (valid-hand masks), pubs.txt and meta.json.
    /// </summary>
    public static int DataCommand(GameTree t, Dictionary<string, string> opts)
    {
        var ti = new TurnIndex(t);
        int H = ti.Hands.Count;
        var policies = opts["policies"].Split(',').Select(p => Eval.ReadPolicy(t, p).sigma).ToArray();
        var turns = opts.GetValueOrDefault("turns", "1,2").Split(',').Select(int.Parse).ToHashSet();
        int samples = int.Parse(opts.GetValueOrDefault("samples", "100"));
        int iters = int.Parse(opts.GetValueOrDefault("iters", "300"));
        int seed = int.Parse(opts.GetValueOrDefault("seed", "1"));
        string outDir = Path.GetFullPath(opts["out"]);
        Directory.CreateDirectory(outDir);

        // Blueprint own-reach of every node, per policy and player.
        var reach = policies.Select(pol => OwnReach(t, pol)).ToArray();
        var groups = ti.Groups.Where(g => turns.Contains(ti.Turn[g.Value[0]])).Select(g => (pub: g.Key, roots: g.Value)).ToArray();
        int nf = ti.PubFeatures("").Length, nx = nf + 2 * H, ny = 2 * H;
        int rows = groups.Length * samples;
        var X = new float[rows * nx]; var Y = new float[rows * ny]; var M = new float[rows * ny];
        var bufs = new ThreadLocal<Buffers>(() => new Buffers(t.NumActionsTotal));
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int done = 0;
        Console.WriteLine($"{groups.Length} public states x {samples} samples, {H} hands, {iters} CFR+ iterations each");
        Parallel.For(0, rows, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, row =>
        {
            var (pub, roots) = groups[row / samples];
            var rng = new Random(seed * 1_000_003 + row);
            // Distinct private states (first info set this turn) per player and hand, for splitting a hand's weight.
            var range = new double[2][];
            var valid = new bool[2][];
            var rootReach = new[] { new double[roots.Count], new double[roots.Count] };
            int src = rng.NextDouble() < 0.75 ? rng.Next(policies.Length) : -1;
            double sigmaN = rng.NextDouble() * 2;
            for (int j = 0; j < 2; j++)
            {
                range[j] = new double[H]; valid[j] = new bool[H];
                var priv = new Dictionary<int, HashSet<string>>();
                for (int k = 0; k < roots.Count; k++)
                {
                    int h = roots[k], hs = ti.HandOf[j][h];
                    valid[j][hs] = true;
                    if (!priv.TryGetValue(hs, out var set)) priv[hs] = set = new HashSet<string>();
                    set.Add(PrivKey(t, ti, h, j));
                    if (src >= 0) range[j][hs] += reach[src][j][h];
                }
                for (int s = 0; s < H; s++)
                {
                    if (!valid[j][s]) { range[j][s] = 0; continue; }
                    double b = src >= 0 ? range[j][s] : 1;
                    range[j][s] = b * Math.Exp(sigmaN * Normal(rng));
                    if (rng.NextDouble() < 0.15) range[j][s] = 0;
                }
                double z = range[j].Sum();
                if (z <= 0) { for (int s = 0; s < H; s++) range[j][s] = valid[j][s] ? 1 : 0; z = range[j].Sum(); }
                for (int s = 0; s < H; s++) range[j][s] /= z;
                for (int k = 0; k < roots.Count; k++)
                {
                    int hs = ti.HandOf[j][roots[k]];
                    rootReach[j][k] = range[j][hs] / priv[hs].Count;
                }
            }
            // Root reach above counts each private state once per root; the other player's private states multiply the
            // roots, which is the same factor for every hand, so ranges stay consistent.
            var cbv = RangeSolve(t, roots, rootReach, iters, bufs.Value);
            var f = ti.PubFeatures(pub);
            int xo = row * nx, yo = row * ny;
            for (int q = 0; q < nf; q++) X[xo + q] = f[q];
            for (int j = 0; j < 2; j++)
            {
                var num = new double[H]; var den = new double[H];
                for (int k = 0; k < roots.Count; k++)
                {
                    int hs = ti.HandOf[j][roots[k]];
                    double w = rootReach[1 - j][k];
                    num[hs] += w * cbv[j][k]; den[hs] += w;
                }
                for (int s = 0; s < H; s++)
                {
                    X[xo + nf + j * H + s] = (float)range[j][s];
                    if (!valid[j][s]) continue;
                    M[yo + j * H + s] = 1;
                    Y[yo + j * H + s] = den[s] > 0 ? (float)(num[s] / den[s]) : 0;
                }
            }
            int d = Interlocked.Increment(ref done);
            if (d % 2000 == 0) Console.WriteLine($"  {d:N0}/{rows:N0}  {sw.Elapsed.TotalSeconds:F0}s");
        });
        Npy.Write(Path.Combine(outDir, "X.npy"), X, rows, nx);
        Npy.Write(Path.Combine(outDir, "Y.npy"), Y, rows, ny);
        Npy.Write(Path.Combine(outDir, "M.npy"), M, rows, ny);
        File.WriteAllLines(Path.Combine(outDir, "pubs.txt"), Enumerable.Range(0, rows).Select(r => groups[r / samples].pub));
        File.WriteAllText(Path.Combine(outDir, "meta.json"),
            $"{{\"rows\": {rows}, \"features\": {nf}, \"hands\": {H}, \"hand_names\": [{string.Join(",", ti.Hands.Select(h => $"\"{h}\""))}], " +
            $"\"card_order\": \"{ti.CardOrder}\", \"iters\": {iters}, \"samples\": {samples}, \"turns\": [{string.Join(",", turns)}]}}");
        Console.WriteLine($"wrote {rows:N0} rows to {outDir} in {sw.Elapsed.TotalSeconds:F0}s");
        return 0;
    }

    /// <summary>Exact per-hand values for one turn-start public state and given ranges (the oracle the net imitates).</summary>
    public static double[][] ExactValues(GameTree t, TurnIndex ti, string pub, double[][] range, int iters, Buffers buf)
    {
        var roots = ti.Groups[pub];
        int H = range[0].Length;
        var rootReach = new[] { new double[roots.Count], new double[roots.Count] };
        for (int j = 0; j < 2; j++)
        {
            var priv = new Dictionary<int, HashSet<string>>();
            foreach (int h in roots)
            {
                int hs = ti.HandOf[j][h];
                if (!priv.TryGetValue(hs, out var set)) priv[hs] = set = new HashSet<string>();
                set.Add(PrivKey(t, ti, h, j));
            }
            for (int k = 0; k < roots.Count; k++) { int hs = ti.HandOf[j][roots[k]]; rootReach[j][k] = range[j][hs] / priv[hs].Count; }
        }
        var cbv = RangeSolve(t, roots, rootReach, iters, buf);
        var v = new[] { new double[H], new double[H] };
        for (int j = 0; j < 2; j++)
        {
            var den = new double[H];
            for (int k = 0; k < roots.Count; k++)
            {
                int hs = ti.HandOf[j][roots[k]]; double w = rootReach[1 - j][k];
                v[j][hs] += w * cbv[j][k]; den[hs] += w;
            }
            for (int s2 = 0; s2 < H; s2++) v[j][s2] = den[s2] > 0 ? v[j][s2] / den[s2] : 0;
        }
        return v;
    }

    /// <summary>A player's private state at a turn-start node: their first info set this turn (or their hand).</summary>
    static string PrivKey(GameTree t, TurnIndex ti, int root, int j)
    {
        var st = new Stack<int>(); st.Push(root);
        while (st.Count > 0)
        {
            int n = st.Pop();
            if (t.Type[n] == GameTree.Terminal) continue;
            if (t.Type[n] == GameTree.Decision)
            {
                if (ti.Turn[n] != ti.Turn[root]) continue;
                if (t.Player[n] == j) return t.Key[t.Infoset[n]];
            }
            for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) st.Push(t.Child[e]);
        }
        return "hand" + ti.HandOf[j][root];
    }

    public static double[][] OwnReach(GameTree t, double[] pol)
    {
        var r = new[] { new double[t.Nodes], new double[t.Nodes] };
        r[0][0] = r[1][0] = 1;
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] == GameTree.Terminal) continue;
            for (int a = 0; a < t.EdgeCount[n]; a++)
            {
                int c = t.Child[t.EdgeStart[n] + a];
                r[0][c] = r[0][n]; r[1][c] = r[1][n];
                if (t.Type[n] == GameTree.Decision) r[t.Player[n]][c] *= pol[t.IsActionOffset[t.Infoset[n]] + a];
            }
        }
        return r;
    }

    static double Normal(Random r) => Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());

    // ---------------------------------------------------------------------------------------------------------
    // Network (weights exported by python/mini_value.py) and queries

    public sealed class Mlp
    {
        readonly List<(int rows, int cols, float[] w, float[] b)> layers = new();
        public int Hands;

        /// <summary>Text format: line 1 "layers hands"; per layer "rows cols", then rows*cols weights, then rows biases.</summary>
        public static Mlp Load(string path)
        {
            var tok = File.ReadAllText(path).Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
            int p = 0;
            var m = new Mlp();
            int nl = int.Parse(tok[p++]); m.Hands = int.Parse(tok[p++]);
            for (int l = 0; l < nl; l++)
            {
                int r = int.Parse(tok[p++]), c = int.Parse(tok[p++]);
                var w = new float[r * c]; var b = new float[r];
                for (int i = 0; i < w.Length; i++) w[i] = float.Parse(tok[p++], CultureInfo.InvariantCulture);
                for (int i = 0; i < r; i++) b[i] = float.Parse(tok[p++], CultureInfo.InvariantCulture);
                m.layers.Add((r, c, w, b));
            }
            return m;
        }

        public float[] Forward(float[] x)
        {
            var h = x;
            for (int l = 0; l < layers.Count; l++)
            {
                var (r, c, w, b) = layers[l];
                var o = new float[r];
                for (int i = 0; i < r; i++)
                {
                    float s = b[i]; int off = i * c;
                    for (int k = 0; k < c; k++) s += w[off + k] * h[k];
                    o[i] = l < layers.Count - 1 ? Math.Max(s, 0) : s;
                }
                h = o;
            }
            return h;
        }

        /// <summary>Per-hand values for both players, with the zero-sum correction (r0.v0 + r1.v1 = 0).</summary>
        public double[][] Values(TurnIndex ti, string pub, double[] r0, double[] r1, bool[] valid0, bool[] valid1)
        {
            int H = Hands;
            var f = ti.PubFeatures(pub);
            var x = new float[f.Length + 2 * H];
            Array.Copy(f, x, f.Length);
            for (int s = 0; s < H; s++) { x[f.Length + s] = (float)r0[s]; x[f.Length + H + s] = (float)r1[s]; }
            var y = Forward(x);
            var v = new[] { new double[H], new double[H] };
            double err = 0;
            for (int s = 0; s < H; s++) { v[0][s] = y[s]; v[1][s] = y[H + s]; err += r0[s] * y[s] + r1[s] * y[H + s]; }
            for (int s = 0; s < H; s++) { if (valid0[s]) v[0][s] -= err / 2; if (valid1[s]) v[1][s] -= err / 2; }
            return v;
        }
    }
}
