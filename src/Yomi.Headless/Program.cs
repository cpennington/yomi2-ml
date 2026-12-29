using System.Diagnostics;
using Yomi.Headless;

// Usage:
//   play     [--data dumps] [--c0 Grave] [--g0 Red] [--c1 Jaina] [--g1 Blue] [--ai0 Hard] [--ai1 Hard]
//            [--seed 1] [--games 1] [--moves]
//   selftest [--data dumps] [--games 20]
if (args.Length > 0 && args[0] == "sampleproc") return Sampler.RunChild(args);   // started by Sampler
if (args.Contains("--sample")) Sampler.Listen();
var opts = ParseArgs(args.Skip(1));
string cmd = args.Length > 0 ? args[0] : "play";
string data = opts.GetValueOrDefault("data", Path.Combine(FindRepoRoot(), "dumps"));
Engine.Init(data);

return cmd switch
{
    "play" => Play(),
    "selftest" => SelfTest(),
    "coverage" => Coverage(),
    "randomtest" => RandomTest(),
    "hiddeninfo" => HiddenInfo(),
    "obs" => ShowObservation(),
    "logdump" => LogDump(),
    "replaycheck" => ReplayCheck.Run(args[1], opts.ContainsKey("verbose"), opts.ContainsKey("continue")),
    "ailog" => AILog(),
    "batch" => RunBatch(),
    "interleave" => Interleave.Run(opts, SetupFor),
    "vocab" => Vocab.Run(opts, SetupFor, FindRepoRoot()),
    "selfplay-serve" => SelfPlayServer.Run(opts, o => seed => SetupWith(seed, o), FindRepoRoot()),
    "enginebench" => EngineBench.Run(opts, SetupFor),
    "selfplay-hub" => SelfPlayHub.Run(opts, FindRepoRoot()),
    "remote-workers" => RemoteWorkers.Run(opts, FindRepoRoot()),   // game workers for a hub on another PC
    "encbench" => EncBench.Run(opts, SetupFor, FindRepoRoot()),
    "loopbench" => LoopBench.Run(opts, SetupFor, FindRepoRoot()),
    "enginetrace" => EngineTrace.Run(opts, FindRepoRoot()),   // decisions of random games, to check another engine against this one
    "copybench" => CopyBench.Run(opts, SetupFor),
    "counterfactual" => Counterfactual.Run(opts, SetupFor),
    "aicheck" => Yomi.Headless.FastAI.AICheck.Run(opts, SetupFor),
            "aiprof" => Yomi.Headless.FastAI.AIProf.Run(opts, SetupFor),
    "imitate-dump" => ImitateDump.Run(opts, SetupFor, FindRepoRoot()),
    "action-table" => ActionTableDump(),
    "replay-openers" => ReplayOpeners(),
    "batchdigest" => BatchDigest(args[1]),
    "batchdiff" => BatchDiff(args[1], args[2]),
    // serve: JSON-lines worker on stdin/stdout for external drivers (see Worker.cs, python/yomi2_env.py).
    "serve" => new Worker((seed, req) => SetupWith(seed, req
        .Where(kv => kv.Key is "c0" or "g0" or "c1" or "g1" or "ai0" or "ai1" && kv.Value != null)
        .ToDictionary(kv => kv.Key, kv => kv.Value.ToString()))).Run(Console.In, Console.Out),
    _ => Usage(),
};

// action-table --out path: the card-feature table for the move-feature head (int32 nc, ng, nr, k; float32 data)
int ActionTableDump()
{
    var enc = new FullEncoder(Path.Combine(FindRepoRoot(), "data", "full", "vocab.json"));
    var t = enc.ActionTable(); var (nc, ng) = enc.CharGemCounts;
    using var w = new BinaryWriter(File.Create(opts["out"]));
    foreach (var v in new[] { nc, ng, FullEncoder.NR, FullEncoder.ActFeatures }) w.Write(v);
    foreach (var v in t) w.Write(v);
    int filled = 0; for (int i = 0; i < t.Length; i += FullEncoder.ActFeatures) filled += t[i] > 0 ? 1 : 0;
    Console.WriteLine($"{nc} characters x {ng} gems x {FullEncoder.NR} ranks x {FullEncoder.ActFeatures} features; {filled} cards");
    return 0;
}

// replay-openers --dir <folder of .replay files> --out rows.bin: encoder rows (YOMI_ORACLE=1 for the hidden hand)
// at every combat opener in client replays, from the actor's seat, when the opponent is a human (not Yomibot).
// Output: int32 n, nf; then per row int32 file index, float32[nf]. Prints one line per replay.
int ReplayOpeners()
{
    var enc = new FullEncoder(Path.Combine(FindRepoRoot(), "data", "full", "vocab.json"));
    var files = Directory.GetFiles(opts["dir"], "*.replay").OrderBy(f => f, StringComparer.Ordinal).ToArray();
    var rows = new List<(int file, float[] x)>();
    for (int fi = 0; fi < files.Length; fi++)
    {
        List<YRulesGame> steps; string[] header;
        try { steps = ReplayCheck.Load(files[fi], out header); }
        catch (Exception e) { Console.WriteLine($"{Path.GetFileName(files[fi])}: unreadable ({e.GetType().Name})"); continue; }
        var seen = new HashSet<string>(); int n0 = rows.Count;
        foreach (var g in steps)
        {
            Actions.Decision d;
            try { d = Actions.Legal(g); } catch { continue; }
            if (d == null || (d.Phase != OpenerSearch.FirstOpener && d.Phase != OpenerSearch.SecondOpener)) continue;
            int me = d.Actor;
            if (header[2 - me].Contains(":Yomibot")) continue;   // header lines 1, 2 are seats 0, 1: skip a bot opponent
            if (!seen.Add($"{g.turnNumber}/{d.Phase}/{me}")) continue;
            var x = new float[enc.Features];
            enc.Encode(g, me, d, x);
            rows.Add((fi, x));
        }
        Console.WriteLine($"{Path.GetFileName(files[fi])}: {steps.Count} states, {rows.Count - n0} opener rows");
    }
    using var w = new BinaryWriter(File.Create(opts["out"]));
    w.Write(rows.Count); w.Write(enc.Features);
    foreach (var (fi, x) in rows) { w.Write(fi); foreach (var v in x) w.Write(v); }
    Console.WriteLine($"{rows.Count} rows from {files.Length} replays");
    return 0;
}

int Usage()
{
    Console.Error.WriteLine("commands: play | selftest | coverage | randomtest | hiddeninfo | obs | replaycheck <file> | ailog <file> --step N | batch | batchdigest <dir>");
    return 1;
}

// batch --games N [--seed 1] [--procs <cores>] [--out data/<run>] [--record none|obs|state]
//       [--agent0 builtin|random] [--agent1 builtin|random] (+ setup options as for play)
//       [--schedule random|balanced [--schedule-base 1]]  balanced: equal games per character pair x gems x seat
// Parallelism is by worker PROCESSES (one game at a time each). The rules DLL has static scratch
// buffers (YPhase_Injunction.valueForRank_cached, YPlayer.dataAndBottomData_cached,
// YPhase_Gimme_A_Jackpot.possibleTypes), so games on several threads of one process can race and
// diverge. --threads N (in-process) exists only for measurement and is not deterministic.
int RunBatch()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "1000"));
    int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
    int threads = int.Parse(opts.GetValueOrDefault("threads", "1"));
    int procs = opts.ContainsKey("worker") ? 1 : int.Parse(opts.GetValueOrDefault("procs", Environment.ProcessorCount.ToString()));
    string outDir = Path.GetFullPath(opts.GetValueOrDefault("out", Path.Combine(FindRepoRoot(), "data", $"run-{DateTime.Now:yyyyMMdd-HHmmss}")));
    if (!opts.ContainsKey("worker") && Directory.Exists(outDir) && Directory.EnumerateFileSystemEntries(outDir).Any())
    {
        Console.Error.WriteLine($"{outDir} is not empty");
        return 1;
    }
    var sw = Stopwatch.StartNew();
    long decisions = 0;
    if (procs <= 1)
    {
        var o = new Batch.Options(games, seed0, threads, outDir, opts.GetValueOrDefault("record", "none"),
                                  opts.GetValueOrDefault("agent0", "builtin"), opts.GetValueOrDefault("agent1", "builtin"), SetupFor);
        decisions = Batch.Run(o).decisions;
        if (opts.ContainsKey("worker")) { Console.WriteLine($"decisions {decisions}"); return 0; }
    }
    else
    {
        // Contiguous seed ranges, one worker process each; every worker writes its own shard.
        string exe = Environment.ProcessPath;
        var passThrough = opts.Where(kv => kv.Key is not ("games" or "seed" or "procs" or "out" or "threads"))
                              .SelectMany(kv => kv.Value == "true" ? new[] { "--" + kv.Key } : new[] { "--" + kv.Key, kv.Value });
        var workers = new List<Process>();
        for (int k = 0; k < procs; k++)
        {
            int lo = (int)((long)games * k / procs), hi = (int)((long)games * (k + 1) / procs);
            if (hi <= lo) continue;
            var psi = new ProcessStartInfo(exe) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
            foreach (var a in new[] { "batch", "--worker", "--games", (hi - lo).ToString(), "--seed", (seed0 + lo).ToString(),
                                      "--out", outDir, "--data", data }.Concat(passThrough))
                psi.ArgumentList.Add(a);
            var p = Process.Start(psi);
            p.ErrorDataReceived += (_, e) => { };
            p.BeginErrorReadLine();
            workers.Add(p);
        }
        foreach (var p in workers)
        {
            string outText = p.StandardOutput.ReadToEnd();
            p.WaitForExit();
            if (p.ExitCode != 0) { Console.Error.WriteLine($"worker failed ({p.ExitCode}): {outText}"); return 1; }
            var line = outText.Split('\n').FirstOrDefault(l => l.StartsWith("decisions "));
            if (line != null) decisions += long.Parse(line[10..].Trim());
        }
    }
    double secs = sw.Elapsed.TotalSeconds;
    long bytes = Directory.GetFiles(outDir).Sum(f => new FileInfo(f).Length);
    Console.WriteLine($"{games} games, {decisions} decisions, {(procs > 1 ? $"{procs} processes" : $"{threads} threads")}, {secs:F1}s: " +
                      $"{games / secs:F1} games/s, {decisions / secs:F0} decisions/s; {bytes / 1e6:F1} MB in {outDir}");
    return 0;
}

static Dictionary<int, string> ReadBatch(string dir)
{
    var d = new Dictionary<int, string>();
    foreach (var f in Directory.GetFiles(dir, "*.jsonl.gz"))
    {
        using var sr = new StreamReader(new System.IO.Compression.GZipStream(File.OpenRead(f), System.IO.Compression.CompressionMode.Decompress));
        for (string l; (l = sr.ReadLine()) != null;)
            if (l.Length > 0) d[System.Text.Json.JsonDocument.Parse(l).RootElement.GetProperty("seed").GetInt32()] = l;
    }
    return d;
}

// Lists games whose records differ between two batch directories, with the first differing decision.
int BatchDiff(string a, string b)
{
    var A = ReadBatch(a); var B = ReadBatch(b);
    int diffs = 0;
    foreach (var seed in A.Keys.Order())
    {
        if (!B.TryGetValue(seed, out var lb) || lb == A[seed]) continue;
        diffs++;
        var da = System.Text.Json.JsonDocument.Parse(A[seed]).RootElement.GetProperty("decisions");
        var db = System.Text.Json.JsonDocument.Parse(lb).RootElement.GetProperty("decisions");
        int i = 0;
        while (i < da.GetArrayLength() && i < db.GetArrayLength() && da[i].GetRawText() == db[i].GetRawText()) i++;
        Console.WriteLine($"seed {seed}: first difference at decision {i}");
        if (i < da.GetArrayLength()) Console.WriteLine($"  {a}: {da[i].GetRawText()}");
        if (i < db.GetArrayLength()) Console.WriteLine($"  {b}: {db[i].GetRawText()}");
    }
    Console.WriteLine($"{diffs} differing games of {A.Count}");
    return diffs == 0 ? 0 : 2;
}

// Order-independent digest of a batch directory: SHA-256 over game lines sorted by seed.
int BatchDigest(string dir)
{
    var lines = new List<(int seed, string line)>();
    int errors = 0;
    foreach (var f in Directory.GetFiles(dir, "*.jsonl.gz"))
    {
        using var sr = new StreamReader(new System.IO.Compression.GZipStream(File.OpenRead(f), System.IO.Compression.CompressionMode.Decompress));
        for (string l; (l = sr.ReadLine()) != null;)
        {
            if (l.Length == 0) continue;
            using var doc = System.Text.Json.JsonDocument.Parse(l);
            if (doc.RootElement.TryGetProperty("error", out _)) errors++;
            lines.Add((doc.RootElement.GetProperty("seed").GetInt32(), l));
        }
    }
    lines.Sort((a, b) => a.seed.CompareTo(b.seed));
    using var sha = System.Security.Cryptography.SHA256.Create();
    foreach (var (_, l) in lines) { var b = System.Text.Encoding.UTF8.GetBytes(l + "\n"); sha.TransformBlock(b, 0, b.Length, null, 0); }
    sha.TransformFinalBlock([], 0, 0);
    Console.WriteLine($"{lines.Count} games, {errors} with errors, digest {Convert.ToHexString(sha.Hash)[..16]}");
    return 0;
}

int Play()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "1"));
    int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
    var sw = Stopwatch.StartNew();
    int[] wins = new int[3];
    long moves = 0;
    for (int i = 0; i < games; i++)
    {
        var setup = SetupFor(seed0 + i);
        var r = Match.PlayAI(setup);
        wins[r.Winner is 0 or 1 ? r.Winner : 2]++;
        moves += r.Moves;
        Console.WriteLine($"seed {setup.Seed}: {setup.C0}/{setup.G0} ({setup.Ai0}) vs {setup.C1}/{setup.G1} ({setup.Ai1}) " +
                          $"-> winner P{r.Winner}, life {r.Life0}-{r.Life1}, turns {r.Turns}, moves {r.Moves}");
        if (opts.ContainsKey("moves"))
            foreach (var (p, m) in r.MoveLog) Console.WriteLine($"  P{p}: {m}");
    }
    sw.Stop();
    Console.WriteLine($"{games} games, P0 {wins[0]} / P1 {wins[1]} / other {wins[2]}, {moves} moves, " +
                      $"{sw.Elapsed.TotalSeconds:F1}s ({games / sw.Elapsed.TotalSeconds:F1} games/s, {moves / sw.Elapsed.TotalSeconds:F0} moves/s)");
    return 0;
}

// Determinism (same seed -> same final state) and serialize/deserialize round-trips at every step.
int SelfTest()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "20"));
    int failures = 0;
    for (int seed = 1; seed <= games; seed++)
    {
        var setup = SetupFor(seed);
        int roundTripFails = 0, steps = 0;
        var a = Match.PlayAI(setup, onStep: (g, p, m) =>
        {
            steps++;
            string s1 = g.Serialize();
            var copy = new YRulesGame();
            copy.DeserializeFrom(s1);
            if (copy.Serialize() != s1) roundTripFails++;
        });
        var b = Match.PlayAI(setup);
        bool deterministic = a.FinalState == b.FinalState;
        // Replaying the recorded moves from a fresh game must reach the same state.
        var replay = Match.Create(setup);
        foreach (var (p, m) in a.MoveLog) replay.HandleMove(m, p, false, out _);
        bool replayOk = replay.Serialize() == a.FinalState;
        bool ok = deterministic && replayOk && roundTripFails == 0 && a.Winner is 0 or 1;
        if (!ok) failures++;
        Console.WriteLine($"seed {seed} {setup.C0} vs {setup.C1}: winner P{a.Winner}, {steps} steps, " +
                          $"deterministic={deterministic}, replay={replayOk}, roundTripFails={roundTripFails} {(ok ? "OK" : "FAIL")}");
    }
    Console.WriteLine(failures == 0 ? "selftest passed" : $"selftest: {failures} failing games");
    return failures == 0 ? 0 : 2;
}

// Every move the built-in AI makes must appear in Actions.Legal, for the right actor.
int Coverage()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "100"));
    var misses = new Dictionary<string, int>();
    long steps = 0;
    for (int seed = 1; seed <= games; seed++)
    {
        Match.PlayAI(SetupFor(seed), onStep: (g, p, m) =>
        {
            steps++;
            var d = Actions.Legal(g);
            // Target lists hold one card per rank; another copy of the same rank is an equivalent action.
            static string Rank(string mv) => mv.Length >= 2 && char.IsDigit(mv[^1]) ? mv[..^1] : mv;
            if (d == null || d.Actor != p || !(d.Moves.Contains(m) || d.Moves.Any(x => x.StartsWith("click ") && Rank(x) == Rank(m))))
            {
                bool raw = opts.ContainsKey("raw");
                string mm = raw ? m : System.Text.RegularExpressions.Regex.Replace(m, @" \S\d$", " XY");
                string key = $"{d?.Phase ?? "--"} actor={d?.Actor}/{p} move={mm} legal=[{string.Join(",", d?.Moves.Take(raw ? 40 : 6) ?? [])}]";
                if (raw) key += $" target={d?.Target} hand{p}=[{string.Join(",", g.players[p].Hand.Select(c => c.RankSuit()))}] discard{p}=[{string.Join(",", g.players[p].Discard.Select(c => c.RankSuit()))}]";
                misses[key] = misses.GetValueOrDefault(key) + 1;
            }
        });
    }
    Console.WriteLine($"{games} games, {steps} AI moves, {misses.Values.Sum()} not in legal set");
    foreach (var kv in misses.OrderByDescending(k => k.Value).Take(40)) Console.WriteLine($"  {kv.Value,5}  {kv.Key}");
    return misses.Count == 0 ? 0 : 2;
}

// Uniform-random players over Actions.Legal must finish every game, and every chosen move must
// change the game state (a move the engine silently ignores counts as illegal).
int RandomTest()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "1000"));
    int maxMoves = int.Parse(opts.GetValueOrDefault("maxmoves", "5000"));
    int unfinished = 0, noops = 0, errors = 0; long moves = 0;
    var noopKinds = new Dictionary<string, int>();
    var wins = new int[2];
    var sw = Stopwatch.StartNew();
    for (int seed = 1; seed <= games; seed++)
    {
        var rng = new Random(seed);
        var g = Match.Create(SetupFor(seed));
        bool done = false;
        try
        {
            for (int i = 0; i < maxMoves; i++)
            {
                var d = Actions.Legal(g);
                if (d == null) { done = true; break; }
                if (d.Moves.Count == 0) { noopKinds[$"{d.Phase}: no legal moves"] = noopKinds.GetValueOrDefault($"{d.Phase}: no legal moves") + 1; break; }
                string m = d.Moves[rng.Next(d.Moves.Count)];
                string before = g.Serialize();
                g.HandleMove(m, d.Actor, false, out _);
                moves++;
                if (g.Serialize() == before)
                {
                    noops++;
                    string k = $"{d.Phase}: {System.Text.RegularExpressions.Regex.Replace(m, @" \S\d$", " XY")}";
                    noopKinds[k] = noopKinds.GetValueOrDefault(k) + 1;
                }
            }
        }
        catch (Exception ex)
        {
            errors++;
            Console.WriteLine($"seed {seed}: {ex.GetType().Name}: {ex.Message}");
        }
        if (!done) unfinished++;
        else { int w = g.GetWinnerPlayerIdx(); if (w is 0 or 1) wins[w]++; }
    }
    Console.WriteLine($"{games} random games in {sw.Elapsed.TotalSeconds:F1}s: {moves} moves, unfinished {unfinished}, " +
                      $"exceptions {errors}, no-op moves {noops}, wins P0 {wins[0]} / P1 {wins[1]}");
    foreach (var kv in noopKinds.OrderByDescending(k => k.Value).Take(30)) Console.WriteLine($"  {kv.Value,6}  {kv.Key}");
    return unfinished == 0 && noops == 0 && errors == 0 ? 0 : 2;
}

// Does the built-in AI's move depend on information it should not have? At each AI decision, re-deal
// the opponent's unseen cards between hand and deck (keeping revealed cards), or reshuffle the AI's own
// deck, and ask again. A fair AI must give the same move. Skips Mistress Command states (the controller
// legitimately sees the controlled player's hand).
int HiddenInfo()
{
    int games = int.Parse(opts.GetValueOrDefault("games", "100"));
    string ai = opts.GetValueOrDefault("ai0", "Hard");
    long checks = 0; int oppDiff = 0, ownDiff = 0;
    var byPhase = new Dictionary<string, int>();
    for (int seed = 1; seed <= games; seed++)
    {
        var rng = new Random(seed);
        Match.PlayAI(SetupFor(seed), onStep: (g, p, m) =>
        {
            if (g.IsControlledByOpponentMistressCommand(p) || g.IsControlledByOpponentMistressCommand(1 - p)) return;
            checks++;
            var a = new YRulesGame(g, false, false);
            Shuffle(a.players[1 - p], includeHand: true, rng);
            string ma = Match.AIMove(a, p);
            if (opts.ContainsKey("raw") && ma != m) Console.WriteLine($"  opp-hidden diff seed {seed} turn {g.turnNumber} phase {g.phaseStack[^1].Id()} P{p} {g.players[p].character} vs {g.players[1-p].character}/{g.players[1-p].gemColor}: {m} -> {ma}; opp effects [{string.Join(",", g.players[1-p].effects)}] my effects [{string.Join(",", g.players[p].effects)}]");
            if (ma != m) { oppDiff++; byPhase[$"opp {g.phaseStack[^1].Id()}"] = byPhase.GetValueOrDefault($"opp {g.phaseStack[^1].Id()}") + 1; }
            var b = new YRulesGame(g, false, false);
            Shuffle(b.players[p], includeHand: false, rng);
            string mb = Match.AIMove(b, p);
            if (opts.ContainsKey("raw") && mb != m) Console.WriteLine($"  own-deck diff seed {seed} turn {g.turnNumber} phase {g.phaseStack[^1].Id()} P{p} {g.players[p].character}/{g.players[p].gemColor} vs {g.players[1-p].character}: {m} -> {mb}; effects [{string.Join(",", g.players[p].effects)}] deck top [{string.Join(",", g.players[p].Deck.TakeLast(3).Select(c => c.RankSuit()))}]");
            if (mb != m) { ownDiff++; byPhase[$"own {g.phaseStack[^1].Id()}"] = byPhase.GetValueOrDefault($"own {g.phaseStack[^1].Id()}") + 1; }
        });
    }
    Console.WriteLine($"{games} games ({ai}), {checks} decisions: move changed after re-dealing opponent's hidden cards {oppDiff} times, " +
                      $"after reshuffling own deck {ownDiff} times");
    foreach (var kv in byPhase.OrderByDescending(k => k.Value)) Console.WriteLine($"  {kv.Value,5}  {kv.Key}");
    return 0;

    static void Shuffle(YPlayer pl, bool includeHand, Random rng)
    {
        var known = new HashSet<string>(pl.revealedHandCards.Select(c => c.RankSuit()));
        var handSlots = includeHand
            ? Enumerable.Range(0, pl.Hand.Count).Where(i => !known.Contains(pl.Hand[i].RankSuit())).ToList()
            : new List<int>();
        var pool = handSlots.Select(i => pl.Hand[i]).Concat(pl.Deck).ToList();
        for (int i = pool.Count - 1; i > 0; i--) { int j = rng.Next(i + 1); (pool[i], pool[j]) = (pool[j], pool[i]); }
        int k = 0;
        foreach (int i in handSlots) pl.Hand[i] = pool[k++];
        for (int i = 0; i < pl.Deck.Count; i++) pl.Deck[i] = pool[k++];
    }
}

// Print the built-in AI's own debug log for one recorded replay step: ailog <file.replay> --step N
int AILog()
{
    var steps = ReplayCheck.Load(args[1], out _);
    var g = new YRulesGame(steps[int.Parse(opts["step"])], includingPreviousComboGameStates: true);
    int p = Match.Actor(g);
    YRulesGame.allowLog = true; YRulesGame.allowAILog = true;
    YRulesGame.OnLogAI = Console.WriteLine;
    var g0 = new YRulesGame(g, includingPreviousComboGameStates: true);
    Console.WriteLine($"AI move for P{p}: {Match.AIMoveLikeClient(g, p)}; effects now [{string.Join(",", g.players[p].effects)}]");
    if (opts.ContainsKey("rngscan"))
    {
        // Is the AI's decision here sensitive to the RNG position? Shift the RNG by -N..N steps.
        YRulesGame.allowAILog = false;
        int n = int.Parse(opts["rngscan"]);
        var tally = new Dictionary<string, List<long>>();
        for (long k = -n; k <= n; k++)
        {
            var h = new YRulesGame(g0, includingPreviousComboGameStates: true);
            h.randomGen._rng.Advance(unchecked((ulong)k));
            string m = Match.AIMoveLikeClient(h, p);
            string key = $"{m} [{string.Join(",", h.players[p].effects.Where(e => e.StartsWith("AI")))}]";
            if (!tally.TryGetValue(key, out var l)) tally[key] = l = new List<long>();
            l.Add(k);
        }
        foreach (var kv in tally.OrderByDescending(k => k.Value.Count))
            Console.WriteLine($"  {kv.Value.Count,4}x {kv.Key}  shifts e.g. {string.Join(",", kv.Value.Take(8))}");
    }
    return 0;
}

// Debug: one Hard vs Hard game; prints each new log event with knockdown / edge state before the move that made it.
int LogDump()
{
    var g = Match.Create(SetupFor(int.Parse(opts.GetValueOrDefault("seed", "1"))));
    for (int i = 0; i < 5000; i++)
    {
        int p = Match.Actor(g); if (p < 0) break;
        string pre = $"kd {(g.players[0].isKnockedDown ? 1 : 0)}{(g.players[1].isKnockedDown ? 1 : 0)} edge {g.players[0].hasTheEdgeForCombats}{g.players[1].hasTheEdgeForCombats}";
        int n = g.log.Count;
        g.HandleMove(Match.AIMove(g, p), p, false, out _);
        for (int k = n; k < g.log.Count; k++)
        {
            var e = g.log[k];
            if (e.type is LogEventType.Draw or LogEventType.Turn or LogEventType.StartingHand) continue;
            Console.WriteLine($"{pre} | {e.type} p{e.playerIdx} kd={e.endsWithKnockdown} edge={e.endsWithEdge} cards={string.Join(",", (e.cards ?? new()).Select(c => c == null ? "-" : c.RankSuit()))}");
        }
        if (opts.ContainsKey("summary") && g.log.Count > n && g.log.Skip(n).Any(e => e.type == LogEventType.Combat))
        {
            var enc = new FullEncoder(Path.Combine(FindRepoRoot(), "data", "full", "vocab.json"));
            var x = new float[enc.Features];
            enc.Encode(g, 0, null, x);
            Console.WriteLine("   summary p0: " + string.Join(" ", x[^90..^45].Select(v => v.ToString("0.##"))));
        }
    }
    return 0;
}

int ShowObservation()
{
    var setup = SetupFor(int.Parse(opts.GetValueOrDefault("seed", "1")));
    var g = Match.Create(setup);
    int steps = int.Parse(opts.GetValueOrDefault("steps", "10"));
    for (int i = 0; i < steps; i++) { int p = Match.Actor(g); if (p < 0) break; g.HandleMove(Match.AIMove(g, p), p, false, out _); }
    int me = int.Parse(opts.GetValueOrDefault("me", "0"));
    Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(Observation.For(g, me), new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
    return 0;
}

MatchSetup SetupFor(int seed) => SetupWith(seed, opts);

MatchSetup SetupWith(int seed, IReadOnlyDictionary<string, string> opts) => ForceChar(SetupDealt(seed, opts), seed, opts);

// YOMI_FORCE_CHAR=Gwen (specialist experiments): one seat plays that character. Against the built-in AI it is the
// other seat (the net's); otherwise the seat alternates with the seed. The opponent's character is dealt as usual.
static MatchSetup ForceChar(MatchSetup s, int seed, IReadOnlyDictionary<string, string> opts)
{
    var fc = Environment.GetEnvironmentVariable("YOMI_FORCE_CHAR");
    var fo = Environment.GetEnvironmentVariable("YOMI_FORCE_OPP_CHAR");   // matchup specialists (2026-12-18): the other seat plays this character
    if (string.IsNullOrEmpty(fc)) return s;
    var c = Enum.Parse<YCharacter>(fc, true);
    bool b0 = opts.GetValueOrDefault("agent0", "") == "builtin", b1 = opts.GetValueOrDefault("agent1", "") == "builtin";
    int seat = b0 != b1 ? (b0 ? 1 : 0) : (seed & 1);
    s = seat == 0 ? s with { C0 = c } : s with { C1 = c };
    if (!string.IsNullOrEmpty(fo))
    {
        var o = Enum.Parse<YCharacter>(fo, true);
        s = seat == 0 ? s with { C1 = o } : s with { C0 = o };
    }
    return s;
}

MatchSetup SetupDealt(int seed, IReadOnlyDictionary<string, string> opts)
{
    // Unspecified characters/gems are picked from a seed-derived RNG so runs are reproducible.
    // (Seeds are hashed first: System.Random's first outputs are correlated for consecutive seeds.)
    ulong h = (ulong)seed * 0x9E3779B97F4A7C15UL; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9UL; h ^= h >> 29;
    var rng = new Random((int)(h & 0x7FFFFFFF));
    var chars = YRulesGame.validCharactersForRandomSelect;
    var gems = YRulesGame.validGemsForRandomSelect;
    AIDifficulty A(string k) => Enum.Parse<AIDifficulty>(opts.GetValueOrDefault(k, "Hard"), true);
    if (opts.GetValueOrDefault("schedule", "random") == "balanced")
    {
        // Balanced schedule: game i = seed - base walks every (c0, c1, g0, g1) combination exactly once per
        // C^2 * G^2 games, so character pairs, both seat orders and gems are equally represented. Within a
        // cycle, each block of C^2 games covers every ordered character pair once, and gems advance by a
        // stride coprime to G^2 so a partial cycle still spreads gems evenly.
        var (c0, g0, c1, g1) = Balanced(seed - int.Parse(opts.GetValueOrDefault("schedule-base", "1")), chars, gems);
        YCharacter Cf(string k, YCharacter d) => opts.TryGetValue(k, out var v) ? Enum.Parse<YCharacter>(v, true) : d;
        YGemColor Gf(string k, YGemColor d) => opts.TryGetValue(k, out var v) ? Enum.Parse<YGemColor>(v, true) : d;
        return new MatchSetup(Cf("c0", c0), Gf("g0", g0), Cf("c1", c1), Gf("g1", g1), A("ai0"), A("ai1"), seed);
    }
    YCharacter C(string k) => opts.TryGetValue(k, out var v) ? Enum.Parse<YCharacter>(v, true) : chars[rng.Next(chars.Count)];
    YGemColor G(string k) => opts.TryGetValue(k, out var v) ? Enum.Parse<YGemColor>(v, true) : gems[rng.Next(gems.Count)];
    return new MatchSetup(C("c0"), G("g0"), C("c1"), G("g1"), A("ai0"), A("ai1"), seed);
}

static (YCharacter c0, YGemColor g0, YCharacter c1, YGemColor g1) Balanced(int i, IList<YCharacter> chars, IList<YGemColor> gems)
{
    int C = chars.Count, G = gems.Count, CC = C * C, GG = G * G;
    int k = ((i % (CC * GG)) + CC * GG) % (CC * GG);
    int p = k % CC, r = k / CC;
    int m = CC + 1;
    while (Gcd(m, GG) != 1) m++;
    int gi = (int)(((long)r * m + p) % GG);
    return (chars[p % C], gems[gi % G], chars[p / C], gems[gi / G]);
    static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
}

static Dictionary<string, string> ParseArgs(IEnumerable<string> a)
{
    var d = new Dictionary<string, string>();
    var list = a.ToList();
    for (int i = 0; i < list.Count; i++)
    {
        if (!list[i].StartsWith("--")) continue;
        string k = list[i][2..];
        d[k] = i + 1 < list.Count && !list[i + 1].StartsWith("--") ? list[++i] : "true";
    }
    return d;
}

static string FindRepoRoot()
{
    for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
        if (File.Exists(Path.Combine(dir.FullName, "yomi2.sln"))) return dir.FullName;
    return Directory.GetCurrentDirectory();
}
