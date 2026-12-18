using System.Globalization;
using System.Text;

namespace Yomi.Mini;

/// <summary>
/// Tabular CFR+ (alternating updates, regret floor at zero, linearly weighted average strategy) over an
/// explicit <see cref="GameTree"/>, plus exact best response, exploitability and policy evaluation.
/// Payoffs are to P0 in [-1, 1]; exploitability is reported as NashConv / 2 in the same units, so the
/// payoff range is 2.
/// </summary>
public sealed class Cfr
{
    readonly GameTree t;
    public readonly double[] Regret, StratSum, Sigma;
    public int Iteration;
    public bool Vanilla;
    public Action<int, double[]> OnSigma;   // called with the profile each player's traversal uses (checks)
    public double[] Frozen; public int FrozenPlayer = -1;   // optional fixed strategy for one player (checks)   // plain CFR: no regret floor, uniform averaging (for checks)

    public Cfr(GameTree tree)
    {
        t = tree;
        Regret = new double[t.NumActionsTotal];
        StratSum = new double[t.NumActionsTotal];
        Sigma = new double[t.NumActionsTotal];
    }

    void ComputeSigma()
    {
        for (int i = 0; i < t.Infosets; i++)
        {
            int o = t.IsActionOffset[i], n = t.IsActionCount[i];
            double s = 0;
            for (int a = 0; a < n; a++) s += Math.Max(Regret[o + a], 0);
            for (int a = 0; a < n; a++) Sigma[o + a] = s > 0 ? Math.Max(Regret[o + a], 0) / s : 1.0 / n;
            if (t.IsPlayer[i] == FrozenPlayer) for (int a = 0; a < n; a++) Sigma[o + a] = Frozen[o + a];
        }
    }

    public void Iterate()
    {
        Iteration++;
        for (int i = 0; i < 2; i++)
        {
            ComputeSigma();
            OnSigma?.Invoke(i, Sigma);
            Walk(0, i, 1, 1);
            if (!Vanilla)
            for (int s = 0; s < t.Infosets; s++)
                if (t.IsPlayer[s] == i)
                {
                    int o = t.IsActionOffset[s];
                    for (int a = 0; a < t.IsActionCount[s]; a++) Regret[o + a] = Math.Max(Regret[o + a], 0);
                }
        }
    }

    double Walk(int n, int i, double piI, double piO)
    {
        switch (t.Type[n])
        {
            case GameTree.Terminal:
                return i == 0 ? t.Value[n] : -t.Value[n];
            case GameTree.ChanceNode:
            {
                double v = 0;
                int e0 = t.EdgeStart[n], ec = t.EdgeCount[n];
                for (int e = e0; e < e0 + ec; e++) v += t.Prob[e] * Walk(t.Child[e], i, piI, piO * t.Prob[e]);
                return v;
            }
            default:
            {
                int s = t.Infoset[n], o = t.IsActionOffset[s], na = t.IsActionCount[s], e0 = t.EdgeStart[n];
                if (t.Player[n] == i)
                {
                    Span<double> u = stackalloc double[na];
                    double v = 0;
                    for (int a = 0; a < na; a++)
                    {
                        u[a] = Walk(t.Child[e0 + a], i, piI * Sigma[o + a], piO);
                        v += Sigma[o + a] * u[a];
                    }
                    double w = Vanilla ? 1 : Iteration;     // linear averaging
                    for (int a = 0; a < na; a++)
                    {
                        Regret[o + a] += piO * (u[a] - v);
                        StratSum[o + a] += w * piI * Sigma[o + a];
                    }
                    return v;
                }
                else
                {
                    if (piO == 0 && piI == 0) return 0;
                    double v = 0;
                    for (int a = 0; a < na; a++)
                    {
                        double p = Sigma[o + a];
                        // A zero-probability opponent action contributes no regret, but its subtree must still be
                        // walked while player i can reach it: the average strategy adds piI * sigma at every node of an
                        // info set, so all of an info set's nodes must be visited every iteration or its weight drifts.
                        if (p == 0 && piI == 0) continue;
                        v += p * Walk(t.Child[e0 + a], i, piI, piO * p);
                    }
                    return v;
                }
            }
        }
    }

    /// <summary>Value to P0 of a profile as computed by the CFR traversal (for checks; mutates regrets).</summary>
    public double WalkValue(double[] sigma) { Array.Copy(sigma, Sigma, Sigma.Length); return Walk(0, 0, 1, 1); }

    public double[] AverageStrategy()
    {
        var avg = new double[t.NumActionsTotal];
        for (int i = 0; i < t.Infosets; i++)
        {
            int o = t.IsActionOffset[i], n = t.IsActionCount[i];
            double s = 0;
            for (int a = 0; a < n; a++) s += StratSum[o + a];
            for (int a = 0; a < n; a++) avg[o + a] = s > 0 ? StratSum[o + a] / s : 1.0 / n;
        }
        return avg;
    }
}

public static class Eval
{
    /// <summary>Expected payoff to P0 when both players follow <paramref name="sigma"/>.</summary>
    public static double Value(GameTree t, double[] sigma) => Ev(t, sigma, 0);

    static double Ev(GameTree t, double[] sigma, int n)
    {
        switch (t.Type[n])
        {
            case GameTree.Terminal: return t.Value[n];
            case GameTree.ChanceNode:
            {
                double v = 0;
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) v += t.Prob[e] * Ev(t, sigma, t.Child[e]);
                return v;
            }
            default:
            {
                int s = t.Infoset[n], o = t.IsActionOffset[s], e0 = t.EdgeStart[n];
                double v = 0;
                for (int a = 0; a < t.IsActionCount[s]; a++)
                    if (sigma[o + a] > 0) v += sigma[o + a] * Ev(t, sigma, t.Child[e0 + a]);
                return v;
            }
        }
    }

    /// <summary>Value to player <paramref name="br"/> of an exact best response to the other player's part of
    /// <paramref name="sigma"/>, and the best-response action per info set of <paramref name="br"/>.</summary>
    public static (double value, int[] action) BestResponse(GameTree t, double[] sigma, int br)
    {
        var q = new double[t.Nodes];
        Reach(t, sigma, br, 0, 1, q);
        var memo = new double[t.Nodes];
        Array.Fill(memo, double.NaN);
        var act = new int[t.Infosets];
        Array.Fill(act, -1);

        double V(int n)
        {
            if (!double.IsNaN(memo[n])) return memo[n];
            double v;
            switch (t.Type[n])
            {
                case GameTree.Terminal: v = br == 0 ? t.Value[n] : -t.Value[n]; break;
                case GameTree.ChanceNode:
                    v = 0;
                    for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) v += t.Prob[e] * V(t.Child[e]);
                    break;
                default:
                {
                    int s = t.Infoset[n], o = t.IsActionOffset[s], e0 = t.EdgeStart[n];
                    if (t.Player[n] == br) v = V(t.Child[e0 + Act(s)]);
                    else
                    {
                        v = 0;
                        for (int a = 0; a < t.IsActionCount[s]; a++)
                            if (sigma[o + a] > 0) v += sigma[o + a] * V(t.Child[e0 + a]);
                    }
                    break;
                }
            }
            return memo[n] = v;
        }

        int Act(int s)
        {
            if (act[s] >= 0) return act[s];
            int na = t.IsActionCount[s];
            var sum = new double[na];
            foreach (int h in t.IsNodes[s])
            {
                if (q[h] == 0) continue;
                int e0 = t.EdgeStart[h];
                for (int a = 0; a < na; a++) sum[a] += q[h] * V(t.Child[e0 + a]);
            }
            int best = 0;
            for (int a = 1; a < na; a++) if (sum[a] > sum[best] + 1e-12) best = a;
            return act[s] = best;
        }

        double root = V(0);
        for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == br && act[s] < 0) Act(s);
        return (root, act);
    }

    /// <summary>Chance-and-opponent reach of every node, with player <paramref name="br"/>'s own probabilities left out.</summary>
    static void Reach(GameTree t, double[] sigma, int br, int n, double r, double[] q)
    {
        q[n] = r;
        switch (t.Type[n])
        {
            case GameTree.Terminal: return;
            case GameTree.ChanceNode:
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) Reach(t, sigma, br, t.Child[e], r * t.Prob[e], q);
                return;
            default:
            {
                int s = t.Infoset[n], o = t.IsActionOffset[s], e0 = t.EdgeStart[n];
                for (int a = 0; a < t.IsActionCount[s]; a++)
                    Reach(t, sigma, br, t.Child[e0 + a], t.Player[n] == br ? r : r * sigma[o + a], q);
                return;
            }
        }
    }

    /// <summary>
    /// For each info set, the expected payoff to its acting player under <paramref name="sigma"/>, conditional on
    /// reaching it: sum over its nodes of (chance and opponent reach) x node value, divided by that reach.
    /// Also returns the total chance-and-opponent reach (0 = unreachable whatever the player does).
    /// </summary>
    public static (double[] value, double[] reach) InfosetValues(GameTree t, double[] sigma)
    {
        var nodeV = new double[t.Nodes];
        Array.Fill(nodeV, double.NaN);
        double V(int n)
        {
            if (!double.IsNaN(nodeV[n])) return nodeV[n];
            double v = 0;
            if (t.Type[n] == GameTree.Terminal) v = t.Value[n];
            else if (t.Type[n] == GameTree.ChanceNode)
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) v += t.Prob[e] * V(t.Child[e]);
            else
            {
                int s = t.Infoset[n], o = t.IsActionOffset[s];
                for (int a = 0; a < t.IsActionCount[s]; a++) v += sigma[o + a] * V(t.Child[t.EdgeStart[n] + a]);
            }
            return nodeV[n] = v;
        }
        V(0);
        var value = new double[t.Infosets];
        var reach = new double[t.Infosets];
        for (int p = 0; p < 2; p++)
        {
            var q = new double[t.Nodes];
            Reach(t, sigma, p, 0, 1, q);
            for (int s = 0; s < t.Infosets; s++)
            {
                if (t.IsPlayer[s] != p) continue;
                double num = 0, den = 0;
                foreach (int h in t.IsNodes[s]) { double vh = double.IsNaN(nodeV[h]) ? V(h) : nodeV[h]; num += q[h] * vh; den += q[h]; }
                reach[s] = den;
                value[s] = den > 0 ? (p == 0 ? 1 : -1) * num / den : 0;
            }
        }
        return (value, reach);
    }

    /// <summary>Value to P0 of every node under <paramref name="sigma"/>.</summary>
    public static double[] NodeValues(GameTree t, double[] sigma)
    {
        var v = new double[t.Nodes];
        // Children always have larger indices than their parent (nodes are created parent-first), so a
        // reverse sweep sees every child before its parent.
        for (int n = t.Nodes - 1; n >= 0; n--)
        {
            if (t.Type[n] == GameTree.Terminal) { v[n] = t.Value[n]; continue; }
            double x = 0;
            int e0 = t.EdgeStart[n], ec = t.EdgeCount[n];
            if (t.Type[n] == GameTree.ChanceNode) for (int e = e0; e < e0 + ec; e++) x += t.Prob[e] * v[t.Child[e]];
            else { int s = t.Infoset[n], o = t.IsActionOffset[s]; for (int a = 0; a < ec; a++) x += sigma[o + a] * v[t.Child[e0 + a]]; }
            v[n] = x;
        }
        return v;
    }

    /// <summary>Plays from node n to the end with both players following sigma; returns the payoff to P0.</summary>
    public static double Rollout(GameTree t, double[] sigma, int n, Random rng)
    {
        while (t.Type[n] != GameTree.Terminal)
        {
            int e0 = t.EdgeStart[n], ec = t.EdgeCount[n];
            double u = rng.NextDouble(), c = 0;
            int pick = ec - 1;
            for (int j = 0; j < ec; j++)
            {
                c += t.Type[n] == GameTree.ChanceNode ? t.Prob[e0 + j] : sigma[t.IsActionOffset[t.Infoset[n]] + j];
                if (u < c) { pick = j; break; }
            }
            n = t.Child[e0 + pick];
        }
        return t.Value[n];
    }

    /// <summary>
    /// Decision-time search, Ataraxos style, applied at every info set of both players. The belief over the
    /// info set's histories is the blueprint-consistent posterior (chance x opponent reach under sigma), i.e.
    /// what a perfect generative belief model would sample. Each action's value Q(a) assumes both players follow
    /// the blueprint afterwards. The searched policy is one mirror-descent step from the blueprint:
    /// pi'(a) proportional to pi(a) * exp(eta * Q(a)).
    /// With samples > 0, Q is estimated from that many sampled histories and rollouts per (history, action),
    /// as a real agent would; otherwise Q is exact.
    /// </summary>
    public static double[] SearchStep(GameTree t, double[] sigma, double eta, int samples = 0, int rollouts = 1, int seed = 1)
    {
        var res = (double[])sigma.Clone();
        var nodeV = samples > 0 ? null : NodeValues(t, sigma);
        for (int p = 0; p < 2; p++)
        {
            var q = new double[t.Nodes];
            Reach(t, sigma, p, 0, 1, q);
            double sign = p == 0 ? 1 : -1;
            System.Threading.Tasks.Parallel.For(0, t.Infosets, () => new Random(seed * 7919 + p + Environment.CurrentManagedThreadId), (s, _, rng) =>
            {
                if (t.IsPlayer[s] != p) return rng;
                int na = t.IsActionCount[s], o = t.IsActionOffset[s];
                var nodes = t.IsNodes[s];
                double tot = 0;
                foreach (int h in nodes) tot += q[h];
                if (tot <= 0) return rng;
                var Q = new double[na];
                if (samples <= 0)
                {
                    foreach (int h in nodes)
                        for (int a = 0; a < na; a++) Q[a] += q[h] / tot * sign * nodeV[t.Child[t.EdgeStart[h] + a]];
                }
                else
                {
                    for (int k = 0; k < samples; k++)
                    {
                        double u = rng.NextDouble() * tot, c = 0;
                        int h = nodes[^1];
                        foreach (int x in nodes) { c += q[x]; if (u < c) { h = x; break; } }
                        for (int a = 0; a < na; a++)
                            for (int r = 0; r < rollouts; r++)
                                Q[a] += sign * Rollout(t, sigma, t.Child[t.EdgeStart[h] + a], rng) / (samples * rollouts);
                    }
                }
                double mx = Q.Max(), z = 0;
                for (int a = 0; a < na; a++) z += res[o + a] = sigma[o + a] * Math.Exp(eta * (Q[a] - mx));
                if (z > 0) for (int a = 0; a < na; a++) res[o + a] /= z;
                else for (int a = 0; a < na; a++) res[o + a] = sigma[o + a];
                return rng;
            }, _ => { });
        }
        return res;
    }

    /// <summary>
    /// Per-turn subgame solving. For every public state at the start of a turn, take every history in it (all
    /// hand combinations), weighted by the blueprint's reach, and re-solve that turn (opener picks and combo
    /// decisions) with CFR+, valuing the start of the next turn with the blueprint.
    /// Unsafe (safe = false): both players' ranges are fixed to the blueprint's and one solve gives both strategies.
    /// Safe (safe = true): solved once per target player with a re-solve gadget (Burch et al. / Brown and
    /// Sandholm): at each of the opponent's info sets at the start of the subgame the opponent may take its
    /// blueprint value instead of entering, so the target's new strategy cannot do worse against any opponent hand
    /// than the blueprint did. floor gives every opponent hand at least that much weight in the gadget.
    /// handAveraged: each player's opener strategy is one mix over card names shared by every hand in the subgame
    /// (renormalized over the cards actually held), the "matrix averaged over hands" shortcut.
    /// </summary>
    public static double[] SubgameSolve(GameTree t, double[] sigma, int iters, bool handAveraged = false, bool safe = false, double floor = 0, int depth = 1, bool nested = true, bool multiLeaf = false, double bias = 5, int[] onlyTurns = null, bool cbv = false, ValueNet.Mlp net = null)
    {
        var res = (double[])sigma.Clone();
        var nodeV = NodeValues(t, sigma);
        int[] turn = new int[t.Nodes];
        string[] pubOf = new string[t.Nodes];
        int[] parent = new int[t.Nodes];
        Array.Fill(parent, -1);
        for (int n = 0; n < t.Nodes; n++)
            for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) parent[t.Child[e]] = n;
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] == GameTree.Decision)
            {
                string key = t.Key[t.Infoset[n]];
                string pub = key[(key.IndexOf('|', 2) + 1)..];
                int cut = pub.LastIndexOf(';');
                pubOf[n] = cut >= 0 ? pub[..(cut + 1)] : "";
                turn[n] = pubOf[n].Count(c => c == ';');
            }
            else turn[n] = parent[n] >= 0 ? turn[parent[n]] : 0;
        }
        var rc = new double[t.Nodes]; var rp = new[] { new double[t.Nodes], new double[t.Nodes] };
        void Reaches(double[] pol)
        {
        rc[0] = rp[0][0] = rp[1][0] = 1;
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] == GameTree.Terminal) continue;
            int e0 = t.EdgeStart[n];
            for (int j = 0; j < t.EdgeCount[n]; j++)
            {
                int c = t.Child[e0 + j];
                rc[c] = rc[n]; rp[0][c] = rp[0][n]; rp[1][c] = rp[1][n];
                if (t.Type[n] == GameTree.ChanceNode) rc[c] *= t.Prob[e0 + j];
                else rp[t.Player[n]][c] *= pol[t.IsActionOffset[t.Infoset[n]] + j];
            }
        }
        }
        Reaches(sigma);
        var groups = new Dictionary<string, List<int>>();
        for (int n = 0; n < t.Nodes; n++)
        {
            if (t.Type[n] != GameTree.Decision) continue;
            int a = parent[n];
            while (a >= 0 && t.Type[a] != GameTree.Decision) a = parent[a];
            if (a >= 0 && turn[a] == turn[n]) continue;
            if (!groups.TryGetValue(pubOf[n], out var l)) groups[pubOf[n]] = l = new List<int>();
            l.Add(n);
        }
        int NA = t.NumActionsTotal;
        var slot = new int[NA];
        var regret = new double[NA + 4096];
        var ssum = new double[NA + 4096];
        var cur = new double[NA];
        // Multi-valued leaves (Brown, Sandholm and Amos 2018): at the search horizon the opponent of the target
        // player picks, per info set, one continuation strategy for the rest of the game; the target plays the
        // blueprint. leafOpts[q][k][node] = value to P0 with q on the blueprint and the opponent on option k.
        double[][][] leafOpts = null;
        if (multiLeaf)
        {
            leafOpts = new double[2][][];
            var labels = t.IsActions.SelectMany(a => a).Distinct().OrderBy(x => x).ToArray();
            for (int q = 0; q < 2; q++)
            {
                int op = 1 - q;
                var list = new List<double[]> { nodeV };
                var (_, bra) = BestResponse(t, sigma, op);
                var pol = (double[])sigma.Clone();
                for (int s = 0; s < t.Infosets; s++)
                    if (t.IsPlayer[s] == op && bra[s] >= 0)
                        for (int a = 0; a < t.IsActionCount[s]; a++) pol[t.IsActionOffset[s] + a] = a == bra[s] ? 1 : 0;
                list.Add(NodeValues(t, pol));
                foreach (var lab in labels)
                {
                    pol = (double[])sigma.Clone();
                    for (int s = 0; s < t.Infosets; s++)
                    {
                        if (t.IsPlayer[s] != op) continue;
                        int o = t.IsActionOffset[s]; double z = 0;
                        for (int a = 0; a < t.IsActionCount[s]; a++) { if (t.IsActions[s][a] == lab) pol[o + a] *= bias; z += pol[o + a]; }
                        if (z > 0) for (int a = 0; a < t.IsActionCount[s]; a++) pol[o + a] /= z;
                    }
                    list.Add(NodeValues(t, pol));
                }
                leafOpts[q] = list.ToArray();
            }
        }
        var leafInfo = new[] { new Dictionary<int, int>(), new Dictionary<int, int>() };
        int LeafInfo(int n, int o)
        {
            if (leafInfo[o].TryGetValue(n, out int r)) return r;
            r = -1;
            var st = new Stack<int>(); st.Push(n);
            while (st.Count > 0 && r < 0)
            {
                int m = st.Pop();
                if (t.Type[m] == GameTree.Terminal) continue;
                if (t.Type[m] == GameTree.Decision && t.Player[m] == o) { r = t.Infoset[m]; break; }
                for (int e = t.EdgeStart[m]; e < t.EdgeStart[m] + t.EdgeCount[m]; e++) st.Push(t.Child[e]);
            }
            return leafInfo[o][n] = r;
        }
        int curQ = -1;
        var ti = net != null ? new ValueNet.TurnIndex(t) : null;
        bool oracle = Environment.GetEnvironmentVariable("YOMI_ORACLE") != null;   // exact leaf values instead of the net
        var oracleBuf = new ThreadLocal<ValueNet.Buffers>(() => new ValueNet.Buffers(t.NumActionsTotal));
        int netEvery = int.Parse(Environment.GetEnvironmentVariable("YOMI_NETEVERY") ?? "10");   // re-query the net every k iterations
        var diag = new List<(int q, int b, int h)>();
        var synth = new Dictionary<string, int>();
        // Gadget alternative values: the opponent's value at each subgame root. cbv = true uses the opponent's
        // best response to the blueprint (counterfactual best-response values, the Resolve gadget's requirement);
        // false uses the blueprint's own value.
        var altV = new double[2][];
        for (int q = 0; q < 2; q++)
        {
            if (!cbv) { altV[q] = nodeV; continue; }
            int op = 1 - q;
            var (_, bra) = BestResponse(t, sigma, op);
            var pol = (double[])sigma.Clone();
            for (int s = 0; s < t.Infosets; s++)
                if (t.IsPlayer[s] == op && bra[s] >= 0)
                    for (int a = 0; a < t.IsActionCount[s]; a++) pol[t.IsActionOffset[s] + a] = a == bra[s] ? 1 : 0;
            altV[q] = NodeValues(t, pol);
        }
        var regL = new Dictionary<int, double[]>();
        var curL = new Dictionary<int, double[]>();
        var infoTurn = new int[t.Key.Length];
        for (int n = 0; n < t.Nodes; n++) if (t.Type[n] == GameTree.Decision) infoTurn[t.Infoset[n]] = turn[n];
        int lastTurn = 0;
        foreach (var (pub, roots) in groups.OrderBy(g => turn[g.Value[0]]))
        {
            int T0 = turn[roots[0]];
            if (onlyTurns != null && !onlyTurns.Contains(T0)) continue;
            // Nested: ranges entering this turn come from the already re-solved earlier turns.
            if (nested && T0 != lastTurn) { Reaches(res); lastTurn = T0; }
            var infos = new List<int>();
            var seen = new HashSet<int>();
            var leaves = new List<int>();
            void Collect(int n)
            {
                if (t.Type[n] == GameTree.Terminal) return;
                if (t.Type[n] == GameTree.Decision) { if (turn[n] >= T0 + depth) { leaves.Add(n); return; } if (seen.Add(t.Infoset[n])) infos.Add(t.Infoset[n]); }
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) Collect(t.Child[e]);
            }
            foreach (int r in roots) Collect(r);
            // Value-net leaves: one query per horizon public state, from both players' current ranges there.
            var leafP = new Dictionary<int, int>(); var leafPubs = new List<string>();
            var leafValid = new List<bool[][]>(); double[][][] leafVal = null; double[][][] leafRange = null;
            if (net != null)
            {
                foreach (int n in leaves)
                {
                    string lp = ti.PubOf[n];
                    int ix = leafPubs.IndexOf(lp);
                    if (ix < 0) { ix = leafPubs.Count; leafPubs.Add(lp); leafValid.Add(new[] { new bool[net.Hands], new bool[net.Hands] }); }
                    leafP[n] = ix;
                    for (int j = 0; j < 2; j++) if (ti.HandOf[j][n] >= 0) leafValid[ix][j][ti.HandOf[j][n]] = true;
                }
                leafVal = new double[leafPubs.Count][][];
                leafRange = new double[leafPubs.Count][][];
            }
            void Forward(int n, double p0, double p1, double c)
            {
                if (t.Type[n] == GameTree.Terminal || (p0 == 0 && p1 == 0)) return;
                if (t.Type[n] == GameTree.Decision && turn[n] >= T0 + depth)
                {
                    var rr = leafRange[leafP[n]];
                    rr[0][ti.HandOf[0][n]] += p0 * c; rr[1][ti.HandOf[1][n]] += p1 * c;
                    return;
                }
                int e0 = t.EdgeStart[n];
                for (int a = 0; a < t.EdgeCount[n]; a++)
                {
                    int ch = t.Child[e0 + a];
                    if (t.Type[n] == GameTree.ChanceNode) Forward(ch, p0, p1, c * t.Prob[e0 + a]);
                    else
                    {
                        double pa = cur[t.IsActionOffset[t.Infoset[n]] + a];
                        if (t.Player[n] == 0) Forward(ch, p0 * pa, p1, c); else Forward(ch, p0, p1 * pa, c);
                    }
                }
            }
            var labelSlot = new Dictionary<string, int>();
            int next = NA;
            foreach (int s in infos)
            {
                bool tie = handAveraged && !t.Key[s].EndsWith("c");
                for (int a = 0; a < t.IsActionCount[s]; a++)
                {
                    int o = t.IsActionOffset[s] + a;
                    if (!tie) { slot[o] = o; continue; }
                    string k = $"{t.IsPlayer[s]}:{t.IsActions[s][a]}";
                    if (!labelSlot.TryGetValue(k, out int sl)) labelSlot[k] = sl = next++;
                    slot[o] = sl;
                }
            }
            int[] firstOpp(int r, int o)
            {
                // The opponent's first info set in this subgame below root r (-1 if it never chooses this turn).
                var st = new Stack<int>(); st.Push(r);
                while (st.Count > 0)
                {
                    int n = st.Pop();
                    if (t.Type[n] == GameTree.Terminal) continue;
                    if (t.Type[n] == GameTree.Decision) { if (turn[n] != T0) continue; if (t.Player[n] == o) return new[] { t.Infoset[n] }; }
                    for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) st.Push(t.Child[e]);
                }
                return new[] { -1 };
            }

            double Sub(int n, int i, double piI, double piO, int it)
            {
                if (t.Type[n] == GameTree.Terminal) return i == 0 ? t.Value[n] : -t.Value[n];
                if (t.Type[n] == GameTree.Decision && turn[n] >= T0 + depth)
                {
                    double sg = i == 0 ? 1 : -1;
                    if (net != null) return leafVal[leafP[n]][i][ti.HandOf[i][n]];
                    if (leafOpts == null || curQ < 0) return sg * nodeV[n];
                    int L = LeafInfo(n, 1 - curQ);
                    if (L < 0) return sg * nodeV[n];
                    var lo = leafOpts[curQ];
                    if (!curL.TryGetValue(L, out var pk))
                    {
                        curL[L] = pk = Enumerable.Repeat(1.0 / lo.Length, lo.Length).ToArray();
                        regL[L] = new double[lo.Length];
                    }
                    double lv = 0;
                    for (int k = 0; k < lo.Length; k++) lv += pk[k] * lo[k][n];
                    if (i == 1 - curQ) { var rg = regL[L]; for (int k = 0; k < lo.Length; k++) rg[k] += piO * sg * (lo[k][n] - lv); }
                    return sg * lv;
                }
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
                    for (int a = 0; a < ec; a++) { regret[slot[o + a]] += piO * (u[a] - v); ssum[slot[o + a]] += it * piI * cur[o + a]; }
                    return v;
                }
                else
                {
                    if (piO == 0 && piI == 0) return 0;
                    double v = 0;
                    for (int a = 0; a < ec; a++)
                    {
                        double p = cur[o + a];
                        if (p == 0 && piI == 0) continue;
                        v += p * Sub(t.Child[e0 + a], i, piI, piO * p, it);
                    }
                    return v;
                }
            }

            // With value-net (or exact) leaves, the earlier turn's re-solve promised each opponent hand the horizon
            // value at this public state given the ranges reaching it; the gadget holds the opponent to those
            // values (DeepStack's continual re-solving) instead of the blueprint's.
            double[][] netAlt = null;
            if (net != null && T0 > 0 && Environment.GetEnvironmentVariable("YOMI_BPALT") == null)
            {
                var rr = new[] { new double[net.Hands], new double[net.Hands] };
                var vd = new[] { new bool[net.Hands], new bool[net.Hands] };
                foreach (int h in roots)
                    for (int j = 0; j < 2; j++) { int hs = ti.HandOf[j][h]; rr[j][hs] += rp[j][h] * rc[h]; vd[j][hs] = true; }
                for (int j = 0; j < 2; j++)
                {
                    double z = rr[j].Sum();
                    if (z <= 0) { for (int hs = 0; hs < net.Hands; hs++) rr[j][hs] = vd[j][hs] ? 1 : 0; z = rr[j].Sum(); }
                    for (int hs = 0; hs < net.Hands; hs++) rr[j][hs] /= z;
                }
                netAlt = oracle ? ValueNet.ExactValues(t, ti, pub, rr, 200, oracleBuf.Value) : net.Values(ti, pub, rr[0], rr[1], vd[0], vd[1]);
            }
            foreach (int q in safe ? (Environment.GetEnvironmentVariable("YOMI_TARGET") is string tg ? new[] { int.Parse(tg) } : new[] { 0, 1 }) : new[] { -1 })
            {
                foreach (int s in infos)
                    for (int a = 0; a < t.IsActionCount[s]; a++) { regret[slot[t.IsActionOffset[s] + a]] = 0; ssum[slot[t.IsActionOffset[s] + a]] = 0; }
                int op = 1 - q;
                curQ = q; regL.Clear(); curL.Clear();
                int[] bucket = roots.Select(r => q < 0 ? -1 : firstOpp(r, op)[0]).ToArray();
                // An opponent with no choice this turn still has an information state at the root: its last info
                // set, the action it took there, and the public history since. Give those their own gadget bucket.
                if (q >= 0)
                    for (int k = 0; k < roots.Count; k++)
                    {
                        if (bucket[k] >= 0) continue;
                        int c = roots[k], a = parent[c];
                        while (a >= 0 && !(t.Type[a] == GameTree.Decision && t.Player[a] == op)) { c = a; a = parent[a]; }
                        if (a < 0) continue;
                        int act = 0;
                        for (int e = t.EdgeStart[a]; e < t.EdgeStart[a] + t.EdgeCount[a]; e++) if (t.Child[e] == c) act = e - t.EdgeStart[a];
                        string sk = $"{t.Infoset[a]}:{act}:{pub}";
                        if (!synth.TryGetValue(sk, out int id)) synth[sk] = id = -2 - synth.Count;
                        bucket[k] = id;
                    }
                if (q >= 0) for (int k = 0; k < roots.Count; k++) if (bucket[k] != -1) diag.Add((q, bucket[k], roots[k]));
                var alt = new Dictionary<int, double>(); var w = new Dictionary<int, double>();
                var gT = new Dictionary<int, double>(); var gF = new Dictionary<int, double>(); var uF = new Dictionary<int, double>();
                var gate = new Dictionary<int, double>();
                for (int k = 0; k < roots.Count; k++)
                {
                    int b = bucket[k]; if (b == -1) continue;
                    int h = roots[k];
                    double vo = netAlt != null ? netAlt[op][ti.HandOf[op][h]] : op == 0 ? altV[q][h] : -altV[q][h];
                    alt[b] = alt.GetValueOrDefault(b) + rc[h] * rp[q][h] * vo;
                    w[b] = Math.Max(rp[op][h], floor);
                    gT[b] = 0; gF[b] = 0;
                }
                for (int it = 1; it <= iters; it++)
                    for (int i = 0; i < 2; i++)
                    {
                        foreach (int s in infos)
                        {
                            int o = t.IsActionOffset[s], na = t.IsActionCount[s];
                            double z = 0;
                            for (int a = 0; a < na; a++) z += Math.Max(regret[slot[o + a]], 0);
                            for (int a = 0; a < na; a++) cur[o + a] = z > 0 ? Math.Max(regret[slot[o + a]], 0) / z : 1.0 / na;
                        }
                        foreach (var (L, rg) in regL)
                        {
                            var pk = curL[L]; double z = 0;
                            for (int k = 0; k < rg.Length; k++) { rg[k] = Math.Max(rg[k], 0); z += rg[k]; }
                            for (int k = 0; k < rg.Length; k++) pk[k] = z > 0 ? rg[k] / z : 1.0 / rg.Length;
                        }
                        foreach (var b in alt.Keys)
                        {
                            double z = gT[b] + gF[b];
                            gate[b] = z > 0 ? gF[b] / z : 0.5;
                            uF[b] = 0;
                        }
                        if (net != null && leafPubs.Count > 0 && (it - 1) % netEvery == 0)
                        {
                            for (int x = 0; x < leafPubs.Count; x++) leafRange[x] = new[] { new double[net.Hands], new double[net.Hands] };
                            for (int k = 0; k < roots.Count; k++)
                            {
                                int h = roots[k], b = bucket[k];
                                double[] pr = { rp[0][h], rp[1][h] };
                                if (q >= 0) pr[op] = b != -1 ? w[b] * gate[b] : rp[op][h];
                                Forward(h, pr[0], pr[1], rc[h]);
                            }
                            Parallel.For(0, leafPubs.Count, x =>
                            {
                                var rr = leafRange[x];
                                for (int j = 0; j < 2; j++)
                                {
                                    double z = rr[j].Sum();
                                    if (z <= 0) { for (int hs = 0; hs < net.Hands; hs++) rr[j][hs] = leafValid[x][j][hs] ? 1 : 0; z = rr[j].Sum(); }
                                    for (int hs = 0; hs < net.Hands; hs++) rr[j][hs] /= z;
                                }
                                leafVal[x] = oracle ? ValueNet.ExactValues(t, ti, leafPubs[x], rr, 200, oracleBuf.Value)
                                                    : net.Values(ti, leafPubs[x], rr[0], rr[1], leafValid[x][0], leafValid[x][1]);
                            });
                        }
                        for (int k = 0; k < roots.Count; k++)
                        {
                            int h = roots[k], b = bucket[k];
                            if (q < 0)
                            {
                                double pi = rp[i][h], po = rc[h] * rp[1 - i][h];
                                if (pi == 0 && po == 0) continue;
                                Sub(h, i, pi, po, it);
                                continue;
                            }
                            double oppReach = b != -1 ? w[b] * gate[b] : rp[op][h];
                            if (i == q) { if (oppReach > 0 || rp[q][h] > 0) Sub(h, i, rp[q][h], rc[h] * oppReach, it); }
                            else
                            {
                                double cf = rc[h] * rp[q][h];
                                if (cf == 0 && oppReach == 0) continue;
                                double u = Sub(h, i, oppReach, cf, it);
                                if (b != -1) uF[b] += cf * u;
                            }
                        }
                        if (q >= 0 && i == op)
                            foreach (var b in alt.Keys)
                            {
                                double v = gate[b] * uF[b] + (1 - gate[b]) * alt[b];
                                gF[b] = Math.Max(gF[b] + uF[b] - v, 0);
                                gT[b] = Math.Max(gT[b] + alt[b] - v, 0);
                            }
                        foreach (int s in infos)
                            if (t.IsPlayer[s] == i)
                                for (int a = 0; a < t.IsActionCount[s]; a++) regret[slot[t.IsActionOffset[s] + a]] = Math.Max(regret[slot[t.IsActionOffset[s] + a]], 0);
                    }

                foreach (int s in infos)
                {
                    if (q >= 0 && t.IsPlayer[s] != q) continue;
                    if (infoTurn[s] != T0) continue;   // deeper turns are only lookahead: re-solved when reached
                    int o = t.IsActionOffset[s], na = t.IsActionCount[s];
                    double z = 0;
                    for (int a = 0; a < na; a++) z += ssum[slot[o + a]];
                    if (z <= 0) continue;   // never reached in this subgame: keep the blueprint
                    for (int a = 0; a < na; a++) res[o + a] = ssum[slot[o + a]] / z;
                }
            }
        }
        if (Environment.GetEnvironmentVariable("YOMI_DIAG") != null)
        {
            // Opponent counterfactual best-response value per subgame-root info set, before (blueprint) and after.
            foreach (int q in diag.Select(d => d.q).Distinct())
            {
                int op = 1 - q;
                double[] BrVals(double[] pol0)
                {
                    var (_, bra) = BestResponse(t, pol0, op);
                    var pol = (double[])pol0.Clone();
                    for (int s = 0; s < t.Infosets; s++)
                        if (t.IsPlayer[s] == op && bra[s] >= 0)
                            for (int a = 0; a < t.IsActionCount[s]; a++) pol[t.IsActionOffset[s] + a] = a == bra[s] ? 1 : 0;
                    return NodeValues(t, pol);
                }
                var vOld = BrVals(sigma); var vNew = BrVals(res);
                var bpOld = nodeV; var bpNew = NodeValues(t, res);
                var agg = new Dictionary<int, double[]>();
                foreach (var (qq, b, h) in diag.Where(d => d.q == q))
                {
                    double sg = op == 0 ? 1 : -1, cf = rc[h] * rp[q][h];
                    if (!agg.TryGetValue(b, out var x)) agg[b] = x = new double[5];
                    x[0] += cf * sg * vOld[h]; x[1] += cf * sg * vNew[h]; x[2] = rp[op][h]; x[3] += cf * sg * bpOld[h]; x[4] += cf * sg * bpNew[h];
                }
                double tot = agg.Values.Sum(x => x[2] * (x[1] - x[0]));
                Console.WriteLine($"diag target {q}: {agg.Count} opponent root info sets, reach-weighted CBV change {tot:F5}; " +
                                  $"increased {agg.Values.Count(x => x[1] > x[0] + 1e-9)} (reached {agg.Values.Count(x => x[1] > x[0] + 1e-9 && x[2] > 0)})");
                foreach (var (b, x) in agg.OrderByDescending(kv => kv.Value[1] - kv.Value[0]).Take(8))
                    Console.WriteLine($"  {(b >= 0 ? t.Key[b] : synth.First(kv => kv.Value == b).Key),-24} reach {x[2]:F4}  BR value {x[0]:F5} -> {x[1]:F5}  blueprint-play value {x[3]:F5} -> {x[4]:F5}");
            }
        }
        return res;
    }

    public sealed record Report(double Value, double Br0, double Br1, double NashConv, double Exploitability);

    public static Report Exploitability(GameTree t, double[] sigma)
    {
        double v = Value(t, sigma);
        double b0 = BestResponse(t, sigma, 0).value;
        double b1 = BestResponse(t, sigma, 1).value;
        return new Report(v, b0, b1, b0 + b1, (b0 + b1) / 2);
    }

    // ---- policy files ------------------------------------------------------------------------------
    // One line per info set: key \t actions (comma-separated) \t probabilities (comma-separated).

    public static void WritePolicy(GameTree t, double[] sigma, string path)
    {
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.WriteLine("# key\tactions\tprobs");
        for (int s = 0; s < t.Infosets; s++)
        {
            int o = t.IsActionOffset[s];
            w.Write(t.Key[s]); w.Write('\t');
            w.Write(string.Join(",", t.IsActions[s])); w.Write('\t');
            for (int a = 0; a < t.IsActionCount[s]; a++)
            {
                if (a > 0) w.Write(',');
                w.Write(sigma[o + a].ToString("G6", CultureInfo.InvariantCulture));
            }
            w.WriteLine();
        }
    }

    /// <summary>Reads a policy file; info sets it does not list play uniformly. Returns the strategy and the number missing.</summary>
    public static (double[] sigma, int missing, int unknown) ReadPolicy(GameTree t, string path)
    {
        var sigma = new double[t.NumActionsTotal];
        var seen = new bool[t.Infosets];
        int unknown = 0;
        foreach (var line in File.ReadLines(path))
        {
            if (line.Length == 0 || line[0] == '#') continue;
            var f = line.Split('\t');
            if (!t.KeyIndex.TryGetValue(f[0], out int s)) { unknown++; continue; }
            var acts = f[1].Split(',');
            var probs = f[2].Split(',').Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            int o = t.IsActionOffset[s];
            double sum = probs.Sum();
            for (int j = 0; j < acts.Length; j++)
            {
                int a = Array.IndexOf(t.IsActions[s], acts[j]);
                if (a < 0) throw new FormatException($"{f[0]}: unknown action {acts[j]}");
                sigma[o + a] = sum > 0 ? probs[j] / sum : 1.0 / acts.Length;
            }
            seen[s] = true;
        }
        int missing = 0;
        for (int s = 0; s < t.Infosets; s++)
            if (!seen[s])
            {
                missing++;
                for (int a = 0; a < t.IsActionCount[s]; a++) sigma[t.IsActionOffset[s] + a] = 1.0 / t.IsActionCount[s];
            }
        return (sigma, missing, unknown);
    }

    public static double[] Uniform(GameTree t)
    {
        var u = new double[t.NumActionsTotal];
        for (int s = 0; s < t.Infosets; s++)
            for (int a = 0; a < t.IsActionCount[s]; a++) u[t.IsActionOffset[s] + a] = 1.0 / t.IsActionCount[s];
        return u;
    }
}
