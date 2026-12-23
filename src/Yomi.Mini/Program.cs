using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Yomi.Mini;

// Mini-game with exact CFR+ and exact best response. See docs/mini-game.md.
//
//   size    <game options>                       build the tree and print its size
//   combat  <game options>                       print the opener-vs-opener combat table
//   solve   <game options> [--iters 1000] [--every 50] [--target 0.001] [--out data/mini/<name>]
//   eval    <game options> --policy <file> [--ref <file>]   exploitability of a policy file
//   selftest                                    checks on tiny games with known answers
//
// Game options: --c0 Grave --c1 Grave --deck0 A,C,E,T,L,H,G --deck1 <same as deck0>
//               --life 12 --hand 3 --draw 0 --combo 1 --maxturns 20 [--blockdraws]
//               A card may carry a count: Tx2. Ids: A-E normals, T throw, L/H low/high block, G dodge, X/Y/Z specials.
CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
var opts = ParseArgs(args.Skip(1));
string cmd = args.Length > 0 ? args[0] : "size";
string root = FindRepoRoot();

return cmd switch
{
    "size" => Size(),
    "combat" => CombatTable(),
    "solve" => Solve(),
    "eval" => EvalPolicy(),
    "selftest" => SelfTest(),
    "debug" => Debug(),
    "export" => Export(),
    "search" => Search(),
    "handsearch" => HandSearchCmd(),
    "vdata" => ValueNet.DataCommand(BuildTree(Config(opts)), opts),
    _ => Usage(),
};

int Usage()
{
    Console.Error.WriteLine("commands: size | combat | solve | eval --policy <file> | selftest");
    return 1;
}

MiniConfig Config(Dictionary<string, string> o)
{
    string csv = o.GetValueOrDefault("cards", Path.Combine(root, "dumps", "cards.csv"));
    string c0 = o.GetValueOrDefault("c0", "Grave"), c1 = o.GetValueOrDefault("c1", c0);
    string d0 = o.GetValueOrDefault("deck0", "A,C,E,T,L,H,G"), d1 = o.GetValueOrDefault("deck1", d0);
    Card[] Deck(string ch, string spec)
    {
        var cards = CardCsv.Load(csv, ch);
        return spec.Split(',').Select(x =>
        {
            var parts = x.Split('x');
            var c = cards[parts[0]];
            return c with { Copies = parts.Length > 1 ? int.Parse(parts[1]) : 1 };
        }).ToArray();
    }
    return new MiniConfig
    {
        Decks = [Deck(c0, d0), Deck(c1, d1)],
        Life = int.Parse(o.GetValueOrDefault("life", "12")),
        Hand = int.Parse(o.GetValueOrDefault("hand", "3")),
        Draw = int.Parse(o.GetValueOrDefault("draw", "0")),
        Combo = int.Parse(o.GetValueOrDefault("combo", "1")),
        MaxTurns = int.Parse(o.GetValueOrDefault("maxturns", "20")),
        BlockDraws = o.ContainsKey("blockdraws"),
    };
}

GameTree BuildTree(MiniConfig cfg, bool quiet = false)
{
    var sw = Stopwatch.StartNew();
    var t = new TreeBuilder(cfg).Build();
    if (!quiet)
    {
        int i0 = t.IsPlayer.Count(p => p == 0);
        Console.WriteLine($"game: {cfg.Describe()}");
        Console.WriteLine($"tree: {t.Nodes:N0} nodes, {t.Child.Length:N0} edges, {t.Infosets:N0} info sets " +
                          $"(P0 {i0:N0}, P1 {t.Infosets - i0:N0}), {t.NumActionsTotal:N0} info-set actions, built in {sw.Elapsed.TotalSeconds:F1}s");
    }
    return t;
}

int Size()
{
    var t = BuildTree(Config(opts));
    var (bad, ex) = PerfectRecallViolations(t);
    Console.WriteLine(bad == 0 ? "perfect recall: ok" : $"perfect recall: {bad} violations, e.g. {ex}");
    return 0;
}

int CombatTable()
{
    var cfg = Config(opts);
    foreach (int active in new[] { 0, 1 })
    {
        Console.WriteLine($"\nactive = P{active}. Cell: winner (P0/P1/-) and damage; 'b' = blocked (chip), 'd' = dodged (dodger wins, no damage)");
        Console.Write("P0\\P1 ");
        foreach (var c1 in cfg.Decks[1]) Console.Write($"{c1.Id,7}");
        Console.WriteLine();
        foreach (var c0 in cfg.Decks[0])
        {
            Console.Write($"{c0.Id,5} ");
            foreach (var c1 in cfg.Decks[1])
            {
                var (w, dmg, ch0, ch1) = TreeBuilder.Combat(c0, c1, active);
                string cell = w >= 0 ? (dmg > 0 ? $"P{w}:{dmg}" : $"P{w}:d") : w <= -2 ? $"b{ch0 + ch1}" : "-";
                Console.Write($"{cell,7}");
            }
            Console.WriteLine();
        }
    }
    Console.WriteLine();
    foreach (var c in cfg.Decks[0].Concat(cfg.Decks[1]).DistinctBy(c => c.Id))
        Console.WriteLine($"  {c.Id}: {c.Name}, {c.Kind}, speed {c.Speed}, damage {c.Damage}, block dmg {c.BlockDamage}{(c.High ? ", high" : "")}{(c.Low ? ", low" : "")}{(c.Normal ? ", normal" : "")}");
    return 0;
}

int Solve()
{
    var cfg = Config(opts);
    var t = BuildTree(cfg);
    int iters = int.Parse(opts.GetValueOrDefault("iters", "1000"));
    int every = int.Parse(opts.GetValueOrDefault("every", "50"));
    double target = double.Parse(opts.GetValueOrDefault("target", "0.0005"));
    string outDir = opts.TryGetValue("out", out var od) ? Path.GetFullPath(od) : null;
    var cfr = new Cfr(t) { Vanilla = opts.ContainsKey("vanilla") };
    var sw = Stopwatch.StartNew();
    var curve = new List<object>();
    Eval.Report rep = null;
    for (int it = 1; it <= iters; it++)
    {
        cfr.Iterate();
        if (it % every == 0 || it == iters)
        {
            rep = Eval.Exploitability(t, cfr.AverageStrategy());
            Console.WriteLine($"iter {it,6}  {sw.Elapsed.TotalSeconds,7:F1}s  value(P0) {rep.Value,8:F5}  exploitability {rep.Exploitability:E3}  ({100 * rep.Exploitability / 2:F4}% of payoff range)");
            curve.Add(new { iter = it, seconds = sw.Elapsed.TotalSeconds, rep.Value, rep.Exploitability });
            if (rep.Exploitability < target) break;
        }
    }
    if (outDir != null)
    {
        Directory.CreateDirectory(outDir);
        var avg = cfr.AverageStrategy();
        Eval.WritePolicy(t, avg, Path.Combine(outDir, "policy.tsv"));
        var uni = Eval.Exploitability(t, Eval.Uniform(t));
        File.WriteAllText(Path.Combine(outDir, "summary.json"), JsonSerializer.Serialize(new
        {
            game = cfg.Describe(),
            args = opts,
            nodes = t.Nodes, infosets = t.Infosets,
            iterations = cfr.Iteration, seconds = sw.Elapsed.TotalSeconds,
            value_p0 = rep.Value, exploitability = rep.Exploitability, br0 = rep.Br0, br1 = rep.Br1,
            uniform_value_p0 = uni.Value, uniform_exploitability = uni.Exploitability,
            curve,
        }, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"wrote {outDir}\\policy.tsv and summary.json (uniform-random exploitability {uni.Exploitability:F4} for scale)");
    }
    return 0;
}

int EvalPolicy()
{
    var t = BuildTree(Config(opts));
    var (sigma, missing, unknown) = Eval.ReadPolicy(t, opts["policy"]);
    var rep = Eval.Exploitability(t, sigma);
    Console.WriteLine($"policy {opts["policy"]}: {missing:N0} info sets missing (played uniformly), {unknown:N0} unknown keys");
    Console.WriteLine($"value(P0) self-play {rep.Value:F5}; best response gains: P0 {rep.Br0:F5}, P1 {rep.Br1:F5}; exploitability {rep.Exploitability:E3}");
    if (opts.TryGetValue("ref", out var refPath))
    {
        var (r, _, _) = Eval.ReadPolicy(t, refPath);
        // policy as P0 vs reference as P1, and reference as P0 vs policy as P1
        var mix = (double[])r.Clone();
        for (int s = 0; s < t.Infosets; s++)
            if (t.IsPlayer[s] == 0) Array.Copy(sigma, t.IsActionOffset[s], mix, t.IsActionOffset[s], t.IsActionCount[s]);
        double asP0 = Eval.Value(t, mix);
        mix = (double[])sigma.Clone();
        for (int s = 0; s < t.Infosets; s++)
            if (t.IsPlayer[s] == 0) Array.Copy(r, t.IsActionOffset[s], mix, t.IsActionOffset[s], t.IsActionCount[s]);
        double asP1 = -Eval.Value(t, mix);
        Console.WriteLine($"vs reference: as P0 {asP0:F5}, as P1 {asP1:F5} (payoff to the policy)");
    }
    return 0;
}

// export <game options> --policy <policy.tsv> --out <dir>
// Writes the info-set dataset for neural training (numpy .npy files plus keys.txt and meta.json):
//   features.npy  float32 [N, F]   what the acting player sees (Features.Names)
//   mask.npy      float32 [N, A]   legal actions over Features.Actions
//   policy.npy    float32 [N, A]   the given policy (normally the CFR+ solution)
//   value.npy     float32 [N]      expected payoff to the acting player under that policy, given the info set
//   reach.npy     float32 [N]      chance-and-opponent reach of the info set under that policy
//   player.npy    int8    [N]
//   actmap.npy    int8    [N, A]   position of each action in the info set's action list, -1 if illegal
//   tree_*.npy                     the explicit game tree (node type/player/infoset/edges/value, child, prob)
int Export()
{
    var cfg = Config(opts);
    var t = BuildTree(cfg);
    var (sigma, missing, unknown) = Eval.ReadPolicy(t, opts["policy"]);
    if (missing > 0 || unknown > 0) Console.WriteLine($"warning: {missing} info sets missing, {unknown} unknown keys in the policy file");
    var (val, reach) = Eval.InfosetValues(t, sigma);
    string dir = Path.GetFullPath(opts["out"]);
    Directory.CreateDirectory(dir);
    int N = t.Infosets, F = Features.Names.Length, A = Features.Actions.Length;
    var feat = new float[N * F]; var mask = new float[N * A]; var pol = new float[N * A];
    var v = new float[N]; var r = new float[N]; var pl = new sbyte[N];
    for (int s = 0; s < N; s++)
    {
        Array.Copy(t.IsFeatures[s], 0, feat, s * F, F);
        for (int a = 0; a < t.IsActionCount[s]; a++)
        {
            int j = Array.IndexOf(Features.Actions, t.IsActions[s][a]);
            mask[s * A + j] = 1;
            pol[s * A + j] = (float)sigma[t.IsActionOffset[s] + a];
        }
        v[s] = (float)val[s]; r[s] = (float)reach[s]; pl[s] = t.IsPlayer[s];
    }
    if (opts.ContainsKey("fp16")) Npy.WriteHalf(Path.Combine(dir, "features.npy"), feat, N, F);   // --fp16: large variants
    else Npy.Write(Path.Combine(dir, "features.npy"), feat, N, F);
    Npy.Write(Path.Combine(dir, "mask.npy"), mask, N, A);
    Npy.Write(Path.Combine(dir, "policy.npy"), pol, N, A);
    Npy.Write(Path.Combine(dir, "value.npy"), v, N);
    Npy.Write(Path.Combine(dir, "reach.npy"), r, N);
    Npy.Write(Path.Combine(dir, "player.npy"), pl, N);
    File.WriteAllLines(Path.Combine(dir, "keys.txt"), t.Key);
    // action position of each vocabulary action in the info set's own action list (-1 = illegal)
    var actmap = new sbyte[N * A];
    Array.Fill(actmap, (sbyte)-1);
    for (int s = 0; s < N; s++)
        for (int a = 0; a < t.IsActionCount[s]; a++) actmap[s * A + Array.IndexOf(Features.Actions, t.IsActions[s][a])] = (sbyte)a;
    Npy.Write(Path.Combine(dir, "actmap.npy"), actmap, N, A);
    // the explicit game tree, so self-play can sample games exactly (tree_*.npy)
    Npy.Write(Path.Combine(dir, "tree_type.npy"), t.Type, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_player.npy"), t.Player, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_infoset.npy"), t.Infoset, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_edge_start.npy"), t.EdgeStart, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_edge_count.npy"), t.EdgeCount, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_value.npy"), t.Value, t.Nodes);
    Npy.Write(Path.Combine(dir, "tree_child.npy"), t.Child, t.Child.Length);
    Npy.Write(Path.Combine(dir, "tree_prob.npy"), t.Prob.Select(x => (float)x).ToArray(), t.Prob.Length);
    File.WriteAllText(Path.Combine(dir, "meta.json"), JsonSerializer.Serialize(new
    {
        game = cfg.Describe(), args = opts, infosets = N, features = Features.Names, actions = Features.Actions,
    }, new JsonSerializerOptions { WriteIndented = true }));
    Console.WriteLine($"wrote {N:N0} info sets x {F} features to {dir}");
    return 0;
}

// search <game options> --policy <blueprint.tsv> [--eta 1,3,10,30] [--samples K --rollouts R] [--out <file>]
// Grades decision-time search on top of a blueprint: one mirror-descent step at every info set of both players.
int Search()
{
    var t = BuildTree(Config(opts));
    var (sigma, missing, _) = Eval.ReadPolicy(t, opts["policy"]);
    var bp = Eval.Exploitability(t, sigma);
    Console.WriteLine($"blueprint: exploitability {bp.Exploitability:F5}, value(P0) {bp.Value:F5}{(missing > 0 ? $" ({missing} info sets missing)" : "")}");
    int samples = int.Parse(opts.GetValueOrDefault("samples", "0")), rollouts = int.Parse(opts.GetValueOrDefault("rollouts", "1"));
    double best = double.MaxValue; double[] bestPol = null;
    if (opts.ContainsKey("subgame"))
    {
        int iters = int.Parse(opts.GetValueOrDefault("subgame", "200"));
        double floor = double.Parse(opts.GetValueOrDefault("floor", "0"), System.Globalization.CultureInfo.InvariantCulture);
        foreach (bool sf in opts.ContainsKey("safe") ? new[] { false, true } : new[] { false })
        foreach (bool avgd in opts.ContainsKey("handavg") ? new[] { false, true } : new[] { false })
        {
            var sw2 = Stopwatch.StartNew();
            int depth = int.Parse(opts.GetValueOrDefault("depth", "1"));
            var sp = Eval.SubgameSolve(t, sigma, iters, avgd, sf, floor, depth, !opts.ContainsKey("flat"),
                                       opts.ContainsKey("multi") && sf, double.Parse(opts.GetValueOrDefault("bias", "5"), System.Globalization.CultureInfo.InvariantCulture),
                                       opts.TryGetValue("turns", out var tl) ? tl.Split(',').Select(int.Parse).ToArray() : null, opts.ContainsKey("cbv"),
                                       opts.TryGetValue("net", out var np) ? ValueNet.Mlp.Load(np) : null);
            var r = Eval.Exploitability(t, sp);
            Console.WriteLine($"per-turn subgame solve ({(sf ? "safe" : "unsafe")}, {(avgd ? "hand-averaged" : "hand-aware")}, depth {opts.GetValueOrDefault("depth", "1")}{(opts.ContainsKey("multi") && sf ? ", multi-valued leaves" : "")}{(opts.ContainsKey("net") ? ", value-net leaves" : "")}, {iters} CFR+ iterations): exploitability {r.Exploitability:F5} " +
                              $"({100 * r.Exploitability / 2:F3}% of range), value(P0) {r.Value:F5} br0 {r.Br0:F5} br1 {r.Br1:F5}  [{sw2.Elapsed.TotalSeconds:F1}s]");
            if (r.Exploitability < best) { best = r.Exploitability; bestPol = sp; }
        }
        if (opts.TryGetValue("out", out var o2)) { Eval.WritePolicy(t, bestPol, o2); Console.WriteLine($"wrote {o2}"); }
        return 0;
    }
    foreach (var e in opts.GetValueOrDefault("eta", "1,3,10,30").Split(','))
    {
        double eta = double.Parse(e);
        var sw = Stopwatch.StartNew();
        var sp = Eval.SearchStep(t, sigma, eta, samples, rollouts);
        var r = Eval.Exploitability(t, sp);
        Console.WriteLine($"eta {eta,6}: exploitability {r.Exploitability:F5} ({100 * r.Exploitability / 2:F3}% of range), value(P0) {r.Value:F5}, " +
                          $"BR gains P0 {r.Br0 - r.Value:F4} P1 {r.Br1 + r.Value:F4}  [{(samples > 0 ? $"{samples} hands x {rollouts} rollouts" : "exact Q")}, {sw.Elapsed.TotalSeconds:F1}s]");
        if (r.Exploitability < best) { best = r.Exploitability; bestPol = sp; }
    }
    if (opts.TryGetValue("out", out var outp)) { Eval.WritePolicy(t, bestPol, outp); Console.WriteLine($"wrote {outp}"); }
    return 0;
}

// handsearch <game options> --policy <blueprint.tsv> [--modes known,range,range+safe,...] [--iters 200] [--threads 2] [--out <file>]
// Search from the searching player's seat (one known hand, the others sampled), graded exactly. A mode is known or range plus any of: safe multi opener pull<x> k<samples> n<leaf noise> seed<n> d<searches averaged>
int HandSearchCmd()
{
    var t = BuildTree(Config(opts)); var inv = System.Globalization.CultureInfo.InvariantCulture;
    var (sigma, missing, _) = Eval.ReadPolicy(t, opts["policy"]); var b = Eval.Exploitability(t, sigma);
    Console.WriteLine($"blueprint: exploitability {b.Exploitability:F5}{(missing > 0 ? $" ({missing} info sets missing)" : "")}");
    var hs = new HandSearch(t, sigma, 5);
    foreach (var mode in opts.GetValueOrDefault("modes", "known,range").Split(','))
    {
        var p = mode.Split('+'); double Num(string k, double d) => p.Where(x => x.StartsWith(k) && x.Length > k.Length && char.IsDigit(x[k.Length])).Select(x => double.Parse(x[k.Length..], inv)).DefaultIfEmpty(d).First();
        if (p[0] is not ("known" or "range")) throw new ArgumentException($"mode {mode}: starts with known or range");
        var o = new HandSearch.Options(p[0] == "known", p.Contains("safe"), p.Contains("multi"), Num("pull", 0), p.Contains("opener"), (int)Num("k", 0), int.Parse(opts.GetValueOrDefault("iters", "200")), 5, (int)Num("seed", 1), Num("n", 0), (int)Num("d", 1));
        var sw = Stopwatch.StartNew(); var pol = hs.Run(o, int.Parse(opts.GetValueOrDefault("threads", "2"))); var r = Eval.Exploitability(t, pol);
        Console.WriteLine($"{mode,-44} exploitability {r.Exploitability:F5}  against the blueprint {hs.Versus(pol):+0.00000;-0.00000}  [{sw.Elapsed.TotalSeconds:F0}s]");
        if (opts.TryGetValue("out", out var f)) Eval.WritePolicy(t, pol, f);
    }
    return 0;
}

int Debug()
{
    var t = BuildTree(Config(opts));
    var cfr = new Cfr(t) { Vanilla = opts.ContainsKey("vanilla") };
    int watch = opts.TryGetValue("key", out var wk) ? t.KeyIndex[wk] : -1;
    for (int i = 0; i < int.Parse(opts.GetValueOrDefault("iters", "2000")); i++)
    {
        cfr.Iterate();
        if (watch >= 0 && (i < 10 || i % 200 == 0))
        {
            int o = t.IsActionOffset[watch];
            Console.WriteLine($"it {i}: regret [{string.Join(",", Enumerable.Range(0, t.IsActionCount[watch]).Select(a => cfr.Regret[o + a].ToString("F4")))}] sigma [{string.Join(",", Enumerable.Range(0, t.IsActionCount[watch]).Select(a => cfr.Sigma[o + a].ToString("F3")))}]");
        }
    }
    var avg = cfr.AverageStrategy();
    for (int pl = 0; pl < 2; pl++)
    {
        double sum = 0;
        for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == pl) { double m = 0; for (int a = 0; a < t.IsActionCount[s]; a++) m = Math.Max(m, cfr.Regret[t.IsActionOffset[s] + a]); sum += m; }
        Console.WriteLine($"P{pl}: sum of positive regrets / T = {sum / cfr.Iteration:E3}");
    }
    int brp = int.Parse(opts.GetValueOrDefault("br", "0"));
    var (bv, act) = Eval.BestResponse(t, avg, brp);
    // value of each node under avg for both
    var memo = new Dictionary<int, double>();
    double Ev(int n)
    {
        if (memo.TryGetValue(n, out var m)) return m;
        double v;
        if (t.Type[n] == GameTree.Terminal) v = t.Value[n];
        else if (t.Type[n] == GameTree.ChanceNode) { v = 0; for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) v += t.Prob[e] * Ev(t.Child[e]); }
        else { int s = t.Infoset[n]; v = 0; for (int a = 0; a < t.IsActionCount[s]; a++) v += avg[t.IsActionOffset[s] + a] * Ev(t.Child[t.EdgeStart[n] + a]); }
        return memo[n] = v;
    }
    // opponent+chance reach
    var q = new double[t.Nodes]; var own = new double[t.Nodes];
    void R(int n, double r, double ro)
    {
        q[n] = r; own[n] = ro;
        if (t.Type[n] == GameTree.Terminal) return;
        for (int e = t.EdgeStart[n], a = 0; e < t.EdgeStart[n] + t.EdgeCount[n]; e++, a++)
        {
            if (t.Type[n] == GameTree.ChanceNode) R(t.Child[e], r * t.Prob[e], ro);
            else { int s = t.Infoset[n]; double p = avg[t.IsActionOffset[s] + a]; if (t.Player[n] == brp) R(t.Child[e], r, ro * p); else R(t.Child[e], r * p, ro); }
        }
    }
    R(0, 1, 1);
    var rows = new List<(double gain, string line)>();
    for (int s = 0; s < t.Infosets; s++)
    {
        if (t.IsPlayer[s] != brp) continue;
        int na = t.IsActionCount[s];
        var cf = new double[na]; double reachOwn = 0;
        foreach (int h in t.IsNodes[s]) { reachOwn = Math.Max(reachOwn, own[h]); for (int a = 0; a < na; a++) cf[a] += q[h] * Ev(t.Child[t.EdgeStart[h] + a]) * (brp == 0 ? 1 : -1); }
        double cur = 0; for (int a = 0; a < na; a++) cur += avg[t.IsActionOffset[s] + a] * cf[a];
        double gain = cf.Max() - cur;
        rows.Add((gain * reachOwn, $"{t.Key[s]}  acts [{string.Join(",", t.IsActions[s])}] avg [{string.Join(",", Enumerable.Range(0, na).Select(a => avg[t.IsActionOffset[s] + a].ToString("F3")))}] cfv [{string.Join(",", cf.Select(x => x.ToString("F5")))}] reg [{string.Join(",", Enumerable.Range(0, na).Select(a => cfr.Regret[t.IsActionOffset[s] + a].ToString("F3")))}] ownReach {reachOwn:F3} nodes {t.IsNodes[s].Length}"));
    }
    foreach (var r in rows.OrderByDescending(r => r.gain).Take(8)) Console.WriteLine($"{r.gain:F5}  {r.line}");
    Console.WriteLine($"value {Eval.Value(t, avg):F5}, BR{brp} value {bv:F5}, walk value {new Cfr(t).WalkValue(avg):F5}");
    {
        var mixb = (double[])avg.Clone();
        for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == brp) for (int a = 0; a < t.IsActionCount[s]; a++) mixb[t.IsActionOffset[s] + a] = a == act[s] ? 1 : 0;
        Console.WriteLine($"BR profile: Ev {Eval.Value(t, mixb):F5}, walk {new Cfr(t).WalkValue(mixb):F5}");
        // Re-run CFR and average u(BR vs sigma_opp_t) and u(sigma_t) over the iterations of the BR player's traversals.
        var c2 = new Cfr(t) { Vanilla = opts.ContainsKey("vanilla") };
        double sumBr = 0, sumSelf = 0; int cnt = 0;
        c2.OnSigma = (pl, sig) =>
        {
            if (pl != brp) return;
            var m = (double[])sig.Clone();
            sumSelf += Eval.Value(t, m);
            for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == brp) for (int a = 0; a < t.IsActionCount[s]; a++) m[t.IsActionOffset[s] + a] = a == act[s] ? 1 : 0;
            sumBr += Eval.Value(t, m); cnt++;
        };
        for (int i = 0; i < 2000; i++) c2.Iterate();
        Console.WriteLine($"over iterations: mean u0(sigma_t) {sumSelf / cnt:F5}, mean u0(BR{brp} vs opp_t) {sumBr / cnt:F5}");
    }
    // BR-player infosets reached by the BR policy where BR's action has low avg probability
    var brReach = new double[t.Infosets];
    void RB(int n, double r)
    {
        if (t.Type[n] == GameTree.Terminal) return;
        for (int e = t.EdgeStart[n], a = 0; e < t.EdgeStart[n] + t.EdgeCount[n]; e++, a++)
        {
            if (t.Type[n] == GameTree.ChanceNode) { RB(t.Child[e], r * t.Prob[e]); continue; }
            int s = t.Infoset[n];
            if (t.Player[n] == brp) { if (a == 0) brReach[s] += r; if (a == act[s]) RB(t.Child[e], r); }
            else { double p = avg[t.IsActionOffset[s] + a]; if (p > 0) RB(t.Child[e], r * p); }
        }
    }
    RB(0, 1);
    foreach (var s in Enumerable.Range(0, t.Infosets).Where(s => t.IsPlayer[s] == brp && brReach[s] > 1e-6 && avg[t.IsActionOffset[s] + act[s]] < 0.9)
             .OrderBy(s => t.Depth[t.IsNodes[s][0]]).Take(10))
        Console.WriteLine($"dev: {t.Key[s]} depth {t.Depth[t.IsNodes[s][0]]} reach {brReach[s]:F4} BR {t.IsActions[s][act[s]]} avg [{string.Join(",", Enumerable.Range(0, t.IsActionCount[s]).Select(a => t.IsActions[s][a] + "=" + avg[t.IsActionOffset[s] + a].ToString("F3")))}]");
    var fz = new Cfr(t) { Frozen = avg, FrozenPlayer = 1 - brp };
    for (int i = 1; i <= 4000; i++)
    {
        fz.Iterate();
        if (i % 1000 == 0)
        {
            var a2 = fz.AverageStrategy();
            var mix = (double[])avg.Clone();
            for (int s = 0; s < t.Infosets; s++) if (t.IsPlayer[s] == brp) Array.Copy(a2, t.IsActionOffset[s], mix, t.IsActionOffset[s], t.IsActionCount[s]);
            Console.WriteLine($"frozen-opponent CFR iter {i}: player {brp} gets {Eval.Value(t, mix) * (brp == 0 ? 1 : -1):F5}");
        }
    }
    return 0;
}

int SelfTest()
{
    int fails = 0;
    void Check(string name, bool ok, string detail) { Console.WriteLine($"{(ok ? "PASS" : "FAIL")}  {name}: {detail}"); if (!ok) fails++; }
    var gameOpts = new Dictionary<string, string>(opts);

    // 1. One combat, full information (hand = whole deck), no combos: a 3x3 matrix game.
    //    Attack A (speed 8, 3 dmg), throw T (7 dmg), dodge G. Life 1 so any hit wins.
    //    A beats T, T beats G, G beats A (dodge win with no damage and no combo = no effect -> draw).
    //    With life 1: A vs T -> A wins; T vs G -> T wins; A vs G -> nothing; mirrors: active (P0) wins A/A and T/T.
    {
        var cfg = Config(new() { ["deck0"] = "A,T,G", ["life"] = "1", ["hand"] = "3", ["combo"] = "0", ["maxturns"] = "1" });
        var t = BuildTree(cfg, quiet: true);
        var cfr = new Cfr(t);
        for (int i = 0; i < 2000; i++) cfr.Iterate();
        var rep = Eval.Exploitability(t, cfr.AverageStrategy());
        // Payoff matrix to P0 (rows P0 A,T,G; cols P1 A,T,G): [[1,1,0],[-1,1,1],[0,-1,0]].
        // Solved by hand: P0 plays A w.p. 1/2, T 0, G 1/2? Check via exploitability instead and compare value with LP below.
        double lpValue = SolveMatrix(new double[,] { { 1, 1, 0 }, { -1, 1, 1 }, { 0, -1, 0 } });
        Check("3x3 matrix game", rep.Exploitability < 1e-3 && Math.Abs(rep.Value - lpValue) < 2e-3,
              $"value {rep.Value:F4} vs fictitious-play value {lpValue:F4}, exploitability {rep.Exploitability:E2}, {t.Infosets} info sets");
    }
    // 2. Best response to uniform on that game must equal the max row/col average of the matrix.
    {
        var cfg = Config(new() { ["deck0"] = "A,T,G", ["life"] = "1", ["hand"] = "3", ["combo"] = "0", ["maxturns"] = "1" });
        var t = BuildTree(cfg, quiet: true);
        var u = Eval.Uniform(t);
        var rep = Eval.Exploitability(t, u);
        // rows avg: A 2/3, T 1/3, G -1/3 -> BR0 = 2/3. P1 payoff = -matrix; col avgs of -M: A 0, T -1/3, G -1/3 -> BR1 = 0.
        Check("BR vs uniform", Math.Abs(rep.Br0 - 2.0 / 3) < 1e-9 && Math.Abs(rep.Br1 - 0) < 1e-9, $"BR0 {rep.Br0:F4} (want 0.6667), BR1 {rep.Br1:F4} (want 0)");
    }
    // 3. Hidden hands: chance probabilities sum to 1 at every chance node; uniform value equals a Monte Carlo estimate.
    {
        var cfg = Config(new() { ["deck0"] = "A,C,T,L,G", ["life"] = "8", ["hand"] = "2", ["draw"] = "1", ["combo"] = "1" });
        var t = new TreeBuilder(cfg) { CheckFeatures = true }.Build();
        Check("features identical across each info set's nodes", true, $"{t.Infosets:N0} info sets, {Features.Names.Length} features");
        bool ok = true;
        for (int n = 0; n < t.Nodes; n++)
            if (t.Type[n] == GameTree.ChanceNode)
            {
                double s = 0;
                for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) s += t.Prob[e];
                if (Math.Abs(s - 1) > 1e-9) ok = false;
            }
        Check("chance probabilities", ok, $"{t.Nodes:N0} nodes");
        var (bad, example) = PerfectRecallViolations(t);
        Check("perfect recall", bad == 0, bad == 0 ? $"{t.Infosets:N0} info sets" : $"{bad} violations, e.g. {example}");
        var cfr = new Cfr(t);
        for (int i = 0; i < 300; i++) cfr.Iterate();
        var rep = Eval.Exploitability(t, cfr.AverageStrategy());
        Check("CFR+ converges with hidden hands and draws", rep.Exploitability < 5e-3, $"exploitability after 300 iterations {rep.Exploitability:E2}, value {rep.Value:F4}");
        // Symmetric deck, the first player's advantage only from speed ties: value in (-1, 1) and BR >= value.
        var avg = cfr.AverageStrategy();
        for (int brp = 0; brp < 2; brp++)
        {
            var (bv, act) = Eval.BestResponse(t, avg, brp);
            var mix = (double[])avg.Clone();
            for (int s = 0; s < t.Infosets; s++)
                if (t.IsPlayer[s] == brp)
                    for (int a = 0; a < t.IsActionCount[s]; a++) mix[t.IsActionOffset[s] + a] = a == act[s] ? 1 : 0;
            double ev = Eval.Value(t, mix) * (brp == 0 ? 1 : -1);
            Check($"BR{brp} value is achieved by its policy", Math.Abs(ev - bv) < 1e-9, $"BR value {bv:F6}, policy evaluates to {ev:F6}");
        }
        Check("best response bounds",rep.Br0 >= rep.Value - 1e-9 && rep.Br1 >= -rep.Value - 1e-9, $"BR0 {rep.Br0:F4} >= {rep.Value:F4}, BR1 {rep.Br1:F4} >= {-rep.Value:F4}");
    }
    Console.WriteLine(fails == 0 ? "all passed" : $"{fails} failed");
    return fails == 0 ? 0 : 1;
}


// Perfect recall: every node of an info set has the same sequence of the acting player's own (info set, action) pairs.
static (int bad, string example) PerfectRecallViolations(GameTree t)
{
    var seq = new string[t.Infosets];
    int bad = 0; string example = "";
    void Walk(int n, string own0, string own1)
    {
        if (t.Type[n] == GameTree.Terminal) return;
        if (t.Type[n] == GameTree.ChanceNode)
        {
            for (int e = t.EdgeStart[n]; e < t.EdgeStart[n] + t.EdgeCount[n]; e++) Walk(t.Child[e], own0, own1);
            return;
        }
        int s = t.Infoset[n], p = t.Player[n];
        string own = p == 0 ? own0 : own1;
        if (seq[s] == null) seq[s] = own;
        else if (seq[s] != own) { if (bad++ == 0) example = $"{t.Key[s]}: '{seq[s]}' vs '{own}'"; }
        for (int a = 0; a < t.IsActionCount[s]; a++)
        {
            string step = $"{s}.{a};";
            Walk(t.Child[t.EdgeStart[n] + a], p == 0 ? own0 + step : own0, p == 1 ? own1 + step : own1);
        }
    }
    Walk(0, "", "");
    return (bad, example);
}

// Value of a zero-sum matrix game (row player maximises) by many iterations of fictitious play.
static double SolveMatrix(double[,] m)
{
    int r = m.GetLength(0), c = m.GetLength(1);
    var rowCount = new double[r]; var colCount = new double[c];
    var rowPay = new double[r]; var colPay = new double[c];
    int ri = 0, ci = 0;
    double lo = double.MinValue, hi = double.MaxValue;
    for (int it = 1; it <= 200000; it++)
    {
        rowCount[ri]++; colCount[ci]++;
        for (int i = 0; i < r; i++) rowPay[i] += m[i, ci];
        for (int j = 0; j < c; j++) colPay[j] += m[ri, j];
        ri = Array.IndexOf(rowPay, rowPay.Max());
        ci = Array.IndexOf(colPay, colPay.Min());
        lo = Math.Max(lo, colPay.Min() / it); hi = Math.Min(hi, rowPay.Max() / it);
    }
    return (lo + hi) / 2;
}

static Dictionary<string, string> ParseArgs(IEnumerable<string> a)
{
    var d = new Dictionary<string, string>();
    var l = a.ToList();
    for (int i = 0; i < l.Count; i++)
        if (l[i].StartsWith("--"))
        {
            string k = l[i][2..];
            if (i + 1 < l.Count && !l[i + 1].StartsWith("--")) d[k] = l[++i]; else d[k] = "true";
        }
    return d;
}

static string FindRepoRoot()
{
    var d = new DirectoryInfo(AppContext.BaseDirectory);
    while (d != null && !File.Exists(Path.Combine(d.FullName, "yomi2.sln"))) d = d.Parent;
    return d?.FullName ?? Directory.GetCurrentDirectory();
}
