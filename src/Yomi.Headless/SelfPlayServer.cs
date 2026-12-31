namespace Yomi.Headless;

/// <summary>
/// selfplay-serve: binary batched game worker for a network driven from outside: the hub's game workers (SelfPlayHub,
/// RemoteWorkers). (Its first driver, python/full_bridge.py, was removed 2026-12-09.)
/// Keeps K games in flight on one thread (see Interleave). Seats played by "net" are decided by the driver;
/// other seats (builtin, random, scripted styles) are played here. Little-endian frames on stdin/stdout:
///
///   header (once):   int32 magic 0x59324E54, int32 features, int32 actions
///   (v2) header magic 0x59324E55; frame out adds int32 nEval after nRes, and after the results
///                    nEval x float32[features] + nEval x uint8[actions] (search positions to value); frame in
///                    adds int32 nEval, nEval x float32 value (for the player to move there).
///   frame out:       int32 nDec, int32 nRes
///                    nDec x (int32 slot, int32 game, int32 actor)
///                    nDec x float32[features]
///                    nDec x uint8[actions]          legal-action mask
///                    nRes x int32[8]                game, seed, winner (-1 none, 2 draw), turns, c0, c1, g0, g1
///                    nDec = -1 means the worker is finished (results still follow).
///   frame in:        int32 n (= nDec), n x int32 action id
///                    n = -1 (and nothing else) abandons the job: the worker answers with the final frame
///                    (nDec = -1, no results) and, with --persistent, waits for the next job.
///   (v3) header magic 0x59324E56; the nDec x float32[features] block is sparse instead: nDec x int32 nnz, then
///                    sum(nnz) x uint16 column, then sum(nnz) x float32 value (about 56 of 1,413 are nonzero).
///   Net seats never see a move that only opens a sub-phase whose sole options are cancel/undo (they would loop).
///   --profile prints a time split to stderr; --trace-at N prints 40 moves of any game reaching N moves.
///
///   selfplay-serve --k 64 --games 1000 --seed 1 [--schedule balanced] --agent0 net --agent1 net|builtin|random
/// </summary>
public static class SelfPlayServer
{
    sealed class Slot
    {
        public int Game; public MatchSetup Setup; public YRulesGame G; public Random Rng; public int Moves;
        public YRulesGame Snap;   // the game just before the last first-opener move (for the defender's search)
        // Moves that only open a sub-phase whose sole options are cancel/undo (e.g. Healing Touch with nothing to
        // fetch). A net can pick such a move forever, since the position never changes; they are dropped from the
        // net's legal set for the rest of the turn.
        public HashSet<string> Dead = []; public int DeadTurn = -1; public string PrevKey; public int PrevActor = -1;
        // Bare Your Soul's top/bottom toggles this turn: a net can flip them forever (a game to the move cap), so after
        // maxToggles in a turn they leave its legal set.
        public int Toggles;
        // moves this turn: past turnBudget a net seat's decisions are made by the builtin AI for the rest of the turn
        // (a net can wander a sub-phase forever, e.g. Bare Your Soul's select/cancel), and they are not net rows
        public int TurnMoves; public bool Rescued;
        // augmented start (--aug-frac): until the game reaches this turn the builtin AI plays both seats (no net rows), then the net
        // takes over; 0 = a normal game or the hand-over has happened
        public int AugTurn;
        // the last moves, printed ("capped ...", to stderr) when the game reaches the move cap: such a game is taken
        // to be a loop in the rules or the action guards until shown otherwise
        public readonly (int turn, int actor, string phase, List<string> moves, string m)[] Last = new (int, int, string, List<string>, string)[40];
        public MainAgent.NetPlan Plan; public Copy Sim;   // the plan this game waits for; what this slot is a copy for
        public FullEncoder.SetPrior Set; public int InSet;   // set play: earlier games' totals, and this game's index in the set
    }

    /// <summary>A copy of a game that a planned decision (MainAgent.NetPlan) plays on: its game state as a slot, the slot it belongs to, and the combat openers so far.</summary>
    sealed class Copy { public Slot S, Root; public int Cell, Openers; public bool Stopped; }
    const int CopyMoves = 400;   // a copy that long has no score

    static int sampleJobs;

    // every way a human has to cancel, undo or re-choose: c_cancel, c_cancel_to_main_phase, c_undo (opp_ prefixed under Mistress Command too)
    static bool IsBackOut(string m) => m.Contains("c_cancel") || m.EndsWith("c_undo");

    static bool OnlyBackOut(List<string> moves) =>
        moves.Count > 0 && moves.All(m => m.EndsWith("c_cancel") || m.EndsWith("c_undo"));

    /// <summary>
    /// With --persistent the process stays up after a batch: once the final frame (nDec = -1) is out it reads a job,
    /// int32 byte length + UTF-8 arguments ("--games 128 --seed 5 --agent1 builtin ..."), each overriding the
    /// starting ones, and plays it with the same frames; length 0 or end of input exits. This saves process start
    /// and JIT (about 0.7 s of CPU per process) on every batch.
    /// </summary>
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<IReadOnlyDictionary<string, string>, Func<int, MatchSetup>> setupFor,
                          string repoRoot)
    {
        var enc = new FullEncoder(opts.GetValueOrDefault("vocab", Path.Combine(repoRoot, "data", "full", "vocab.json")));
        var stdout = new BinaryWriter(new BufferedStream(Console.OpenStandardOutput(), 1 << 20));
        Console.SetOut(Console.Error);   // anything else that prints must not corrupt the frames
        var stdin = new BinaryReader(new BufferedStream(Console.OpenStandardInput(), 1 << 16));
        stdout.Write(0x59324E56); stdout.Write(enc.Features); stdout.Write(enc.Actions); stdout.Flush();
        var cur = opts;
        while (true)
        {
            // YOMI_SAMPLE_DIR: a sampling profile of each job (see Sampler), written there as w<pid>-<n>.txt
            string sdir = Environment.GetEnvironmentVariable("YOMI_SAMPLE_DIR");
            var sampler = sdir != null ? new Sampler() : null;
            try { RunJob(cur, setupFor(cur), enc, stdout, stdin); }
            catch (EndOfStreamException) when (opts.ContainsKey("persistent")) { return 0; }   // the hub closed in the middle of a job (its engine check does at the end): not a crash for Windows to report
            if (sampler != null)
            {
                sampler.Dispose();
                File.WriteAllLines(Path.Combine(sdir, $"w{Environment.ProcessId}-{sampleJobs++}.txt"), sampler.Report(80));
            }
            if (!opts.ContainsKey("persistent")) return 0;
            int len;
            try { len = stdin.ReadInt32(); } catch (EndOfStreamException) { return 0; }
            if (len <= 0) return 0;
            var job = new Dictionary<string, string>(opts);
            var a = System.Text.Encoding.UTF8.GetString(stdin.ReadBytes(len)).Split(' ', StringSplitOptions.RemoveEmptyEntries);
            for (int i = 0; i < a.Length; i++)
                if (a[i].StartsWith("--"))
                    job[a[i][2..]] = i + 1 < a.Length && !a[i + 1].StartsWith("--") ? a[++i] : "true";
            cur = job;
        }
    }

    static void RunJob(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup, FullEncoder enc,
                       BinaryWriter stdout, BinaryReader stdin)
    {
        int k = int.Parse(opts.GetValueOrDefault("k", "64"));
        int games = int.Parse(opts.GetValueOrDefault("games", "1000"));
        int seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        string[] agentNames = [opts.GetValueOrDefault("agent0", "net"), opts.GetValueOrDefault("agent1", "net")];
        var agents = agentNames.Select(a => a == "net" ? null : Batch.AgentFor(a)).ToArray();
        int maxMoves = int.Parse(opts.GetValueOrDefault("max-moves", "1000"));   // a game reaching it ends with no winner (normal games: under ~400)
        int turnBudget = int.Parse(opts.GetValueOrDefault("turn-budget", "200"));
        var rescue = Batch.AgentFor("builtin");
        int maxToggles = int.Parse(opts.GetValueOrDefault("max-toggles", "8"));
        // --no-backout (2026-12-13): a net seat never sees c_cancel, c_cancel_to_main_phase or c_undo while any other move is legal, so it has to commit
        // (entering an exchange, power-up, ability or gem-storm sub-phase is then a commitment too)
        // (it had learned to toggle confirm/cancel until the move cap). A decision whose only moves are back-outs keeps them.
        bool noBackout = opts.ContainsKey("no-backout");
        double augFrac = double.Parse(opts.GetValueOrDefault("aug-frac", "0"), System.Globalization.CultureInfo.InvariantCulture);
        int augTurns = int.Parse(opts.GetValueOrDefault("aug-turns", "12"));   // the hand-over turn is uniform in 2 .. augTurns + 1
        int traceAt = int.Parse(opts.GetValueOrDefault("trace-at", "0"));
        bool prof = opts.ContainsKey("profile");
        var sw = new System.Diagnostics.Stopwatch(); var tAll = System.Diagnostics.Stopwatch.StartNew();
        double tAdvance = 0, tEncode = 0, tWrite = 0, tWait = 0, tApply = 0;
        double Lap() { double e = sw.Elapsed.TotalSeconds; sw.Restart(); return e; }
        int[] searchN = [int.Parse(opts.GetValueOrDefault("search0", "0")), int.Parse(opts.GetValueOrDefault("search1", "0"))];
        var search = new OpenerSearch(enc);
        // --cf-out file --cf-p 0.03 --cf-reps 6 [--cf-eps 0.1]: at a share of the net seats' in-between decisions, play every option forward to the next combat with the builtin AI
        // (Counterfactual.Branch) and write the rows, with the move the net chose, to <file>.<pid>. The games themselves are unchanged.
        string gameEndOut = Environment.GetEnvironmentVariable("YOMI_GAMEEND_OUT") is { Length: > 0 } ge ? $"{ge}.{Environment.ProcessId}" : null;
        string cfOut = opts.GetValueOrDefault("cf-out", null);
        double cfP = double.Parse(opts.GetValueOrDefault("cf-p", "0.03"), System.Globalization.CultureInfo.InvariantCulture);
        int cfReps = int.Parse(opts.GetValueOrDefault("cf-reps", "6"));
        double cfEps = double.Parse(opts.GetValueOrDefault("cf-eps", "0.1"), System.Globalization.CultureInfo.InvariantCulture);
        StreamWriter cfW = cfOut == null ? null : Counterfactual.Writer(cfOut + "." + Environment.ProcessId);
        // --cf-data file: also one line per branched decision (game, phase, chosen action, action:3-combat score ..., sparse features) to <file>.<pid>, a training set for the cf heads (python/cf_aux.py)
        string cfData = opts.GetValueOrDefault("cf-data", null);
        StreamWriter cfD = cfData == null ? null : Counterfactual.Writer(cfData + "." + Environment.ProcessId);
        var cfRng = new Random(seed0 ^ 0xCF);
        var cfAgent = Batch.AgentFor("builtin");
        bool anySearch = searchN[0] > 0 || searchN[1] > 0;
        // search-margin m: the policy still picks; the search only overrides it when its best opener is worth more
        // than m above the policy's pick (values in [-1, 1]). Unset: play the search's mix, as before.
        double margin = opts.TryGetValue("search-margin", out var ms) ? double.Parse(ms, System.Globalization.CultureInfo.InvariantCulture) : double.NaN;
        var policyPick = new Dictionary<Slot, string>();
        int overridden = 0;
        var jobs = new List<(Slot s, Actions.Decision d, OpenerSearch.Job job)>();
        int searched = 0;

        int next = 0, illegal = 0;
        var live = new List<Slot>();
        var results = new List<int[]>();
        var pending = new List<(Slot s, Actions.Decision d)>();
        var feat = new float[enc.Features];
        var nnz = new List<int>(); var idx = new List<ushort>(); var val = new List<float>();
        var mask = new byte[enc.Actions];

        // set-len N: games come in sets of N between the same characters and gems (games set*N .. set*N+N-1, each
        // its own shuffle); a slot plays its set's games in order, and the encoder sees the earlier games' totals.
        int setLen = int.Parse(opts.GetValueOrDefault("set-len", "1"));
        Slot NewSlot()
        {
            var s = setup(seed0 + next);
            var slot = new Slot { Game = next, Setup = s, G = Match.Create(s), Rng = new Random(s.Seed ^ 0x5EED) };
            if (augFrac > 0) { var ar = new Random(s.Seed ^ 0xA46); if (ar.NextDouble() < augFrac) slot.AugTurn = 2 + ar.Next(augTurns); }   // its own generator: other games are unchanged
            if (setLen > 1) { slot.Set = new FullEncoder.SetPrior(); FullEncoder.AttachSet(slot.G, slot.Set.Clone()); next += setLen; }
            else next++;
            return slot;
        }
        Slot NextInSet(Slot prev, int winner)
        {
            FullEncoder.AddGame(prev.Set, prev.G, winner);
            var s = prev.Setup with { Seed = prev.Setup.Seed + 7919 * (prev.InSet + 1) };
            if (s.Seed == 0) s = s with { Seed = 1 };
            var slot = new Slot { Game = prev.Game + 1, Setup = s, G = Match.Create(s), Rng = new Random(s.Seed ^ 0x5EED),
                                  Set = prev.Set, InSet = prev.InSet + 1 };
            FullEncoder.AttachSet(slot.G, slot.Set.Clone());
            return slot;
        }
        int Finish(Slot s, bool error)
        {
            int winner = -1;
            if (!error) { try { winner = Actions.Legal(s.G) == null ? s.G.GetWinnerPlayerIdx() : -1; } catch { } }
            if (s.Moves >= maxMoves)
            {
                Console.Error.WriteLine($"capped game {s.Game} seed {s.Setup.Seed} {s.Setup.C0}/{s.Setup.G0} vs {s.Setup.C1}/{s.Setup.G1}: {s.Moves} moves, turn {s.G.turnNumber}, agents {agentNames[0]}/{agentNames[1]}; its last {s.Last.Length} moves:");
                for (int i = s.Moves - s.Last.Length; i < s.Moves; i++)
                {
                    var (t, a, ph, mv, x) = s.Last[(i % s.Last.Length + s.Last.Length) % s.Last.Length];
                    if (mv != null) Console.Error.WriteLine($"capped   move {i} turn {t} actor {a} phase {ph} [{string.Join(",", mv)}] -> {x}");
                }
            }
            results.Add([s.Game, s.Setup.Seed, winner, s.G.turnNumber, (int)s.Setup.C0, (int)s.Setup.C1, (int)s.Setup.G0, (int)s.Setup.G1]);
            if (gameEndOut != null)   // YOMI_GAMEEND_OUT (2026-12-20): how each game ended, for the time-over count: seed winner turn moves life0 life1 reshuffles0 reshuffles1 hand0 hand1 deck0 deck1
            {
                var p0 = s.G.players[0]; var p1 = s.G.players[1];
                var w = Counterfactual.Writer(gameEndOut);
                lock (w) w.WriteLine($"{s.Setup.Seed}\t{winner}\t{s.G.turnNumber}\t{s.Moves}\t{p0.life}\t{p1.life}\t{p0.reshuffledDeckTimes}\t{p1.reshuffledDeckTimes}\t{p0.Hand.Count}\t{p1.Hand.Count}\t{p0.Deck.Count}\t{p1.Deck.Count}");
            }
            return winner;
        }
        // YOMI_MAIN_PLANNER=net:<combats,repeats,z>[,1|2]: the nets play the copies. The game waits while its copies' decisions go out in the frames' free rows (at most k rows a frame, at most k copies at a time).
        // A fourth number: 1 = pick the move that looks worst (a control), 2 = the planning seat's own net plays both seats of the copies (the real opponent's net is not known to the planner),
        // 3 = the opponent's seat is played by one of the hub's "models" nets, a different one per repeat; a fifth number says how many there are (net:2,16,2,3,4).
        // A sixth: the prices of the state after the combats (StatePrices): 0 the ledger's, 1 refit with one price a card, 2 refit with a price per kind of card, first and further copies apart.
        double[] netPlan = Environment.GetEnvironmentVariable("YOMI_MAIN_PLANNER") is { Length: > 0 } nps && nps.StartsWith("net:")
            ? nps[4..].Split(',').Select(x => double.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray() : null;
        // Advance a game until a net seat must decide; returns that decision or null when the game is over.
        Actions.Decision Advance(Slot s)
        {
            while (true)
            {
                var d = Actions.Legal(s.G);
                bool net = d != null && (agents[d.Actor] == null || (s.Sim != null && netPlan.Length > 3 && netPlan[3] >= 2));   // in a plan's copies with stand-ins an agent (Hard) is played by a net too
                if (d == null || d.Moves.Count == 0 || s.Moves >= maxMoves) return null;
                if (s.Sim != null && s.Sim.Root.Plan.Stop(d, s.Sim.Openers)) { s.Sim.Stopped = true; return null; }
                if (s.DeadTurn != s.G.turnNumber) { s.Dead.Clear(); s.DeadTurn = s.G.turnNumber; s.Toggles = 0; s.TurnMoves = 0; }
                if (s.PrevKey != null && s.PrevActor == d.Actor && OnlyBackOut(d.Moves)) s.Dead.Add(s.PrevKey);
                if (s.AugTurn > 0)
                {
                    if (s.G.turnNumber >= s.AugTurn) s.AugTurn = 0;
                    else
                    {
                        string ma = rescue.Choose(s.G, d, s.Rng);
                        if (!Batch.IsLegal(d, ma)) ma = d.Moves.Contains("c_done") ? "c_done" : d.Moves[s.Rng.Next(d.Moves.Count)];
                        if (ma == "") return null;
                        Apply(s, d, ma); continue;
                    }
                }
                if (net && s.TurnMoves >= turnBudget)
                {
                    if (!s.Rescued)
                    {
                        s.Rescued = true;
                        Console.Error.WriteLine($"capped turn budget: game {s.Game} seed {s.Setup.Seed} {s.Setup.C0}/{s.Setup.G0} vs {s.Setup.C1}/{s.Setup.G1}, turn {s.G.turnNumber} past {turnBudget} moves (phase {d.Phase}): the builtin AI finishes the turn");
                    }
                    string mb = rescue.Choose(s.G, d, s.Rng);
                    if (!Batch.IsLegal(d, mb)) mb = d.Moves.Contains("c_done") ? "c_done" : d.Moves[s.Rng.Next(d.Moves.Count)];
                    if (mb == "") return null;
                    Apply(s, d, mb); continue;
                }
                if (net)
                {
                    bool noToggle = s.Toggles >= maxToggles;
                    if (s.Sim != null && d.Moves.Count == 1) { Apply(s, d, d.Moves[0]); continue; }
                    if (s.Dead.Count == 0 && !noToggle && !noBackout) return d;
                    var keep = d.Moves.Where(m => !s.Dead.Contains(d.Phase + "|" + m) && !(noToggle && m.StartsWith("c_toggle_"))
                                                  && !(noBackout && IsBackOut(m))).ToList();
                    return keep.Count == 0 || keep.Count == d.Moves.Count ? d : d with { Moves = keep };
                }
                string m = agents[d.Actor].Choose(s.G, d, s.Rng);
                if (!Batch.IsLegal(d, m)) m = d.Moves.Contains("c_done") ? "c_done" : d.Moves[s.Rng.Next(d.Moves.Count)];
                if (m == "") return null;
                Apply(s, d, m);
            }
        }
        // YOMI_COMBO_PLANNER=<prices> (2026-12-22, measurements only): the exact combo planner replaces the net's combo choices, on seat YOMI_COMBO_SEAT (default both net seats).
        var planner = Environment.GetEnvironmentVariable("YOMI_COMBO_PLANNER") is { Length: > 0 } cps ? ComboAgent.Parse(cps == "ledger" ? "combo" : "combo:" + cps, null) : null;
        int plannerSeat = int.Parse(Environment.GetEnvironmentVariable("YOMI_COMBO_SEAT") is { Length: > 0 } csv ? csv : "-1");
        // YOMI_MAIN_PLANNER=<combats,repeats,z> (2026-12-22, measurements only): the look-ahead planner for the choices between combats, on the same seat.
        var ahead = Environment.GetEnvironmentVariable("YOMI_MAIN_PLANNER") is { Length: > 0 } mps && !mps.StartsWith("net:") ? MainAgent.Parse("main:" + mps, null) : null;
        var copies = new List<Copy>();
        // The net that answers a decision: a seat (0, 1), or MainAgent.ModelBase + i for the hub's model i.
        int Player(Slot s, Actions.Decision d) => s.Sim == null || netPlan.Length <= 3 ? d.Actor
            : MainAgent.PlayerOf((int)netPlan[3], d.Actor, s.Sim.Root.Plan.D.Actor, s.Sim.Cell % (int)netPlan[1], netPlan.Length > 4 ? (int)netPlan[4] : 0);
        // Plays the open copies up to their next net decision (added to pending) or their end; starts new ones while there is room. A finished plan's move is made.
        void PlayCopies()
        {
            foreach (var root in live)
                while (root.Plan != null && copies.Count < k && root.Plan.Next(out var g, out int cell))
                {
                    var c = new Copy { Root = root, Cell = cell };
                    c.S = new Slot { Game = root.Game, Setup = root.Setup, G = g, Rng = new Random(unchecked(root.Setup.Seed * 31 + root.Moves * 7 + cell)), Moves = maxMoves - CopyMoves, Sim = c,
                                     Dead = [.. root.Dead], DeadTurn = root.DeadTurn, Toggles = root.Toggles, TurnMoves = root.TurnMoves };
                    copies.Add(c);
                }
            for (int i = 0; i < copies.Count && pending.Count < k; i++)
            {
                var c = copies[i]; double x = double.NaN;
                try
                {
                    var d = Advance(c.S);
                    if (d != null) { pending.Add((c.S, d)); continue; }
                    bool over = !c.Stopped && Actions.Legal(c.S.G) == null;
                    if (over || c.Stopped) x = c.Root.Plan.Value(c.S.G, over);
                }
                catch { }
                c.Root.Plan.Record(c.Cell, x);
                copies.RemoveAt(i--);
            }
            foreach (var root in live)
                if (root.Plan is { Done: true } p)
                {
                    root.Plan = null;
                    try { Apply(root, p.D, p.Choice()); } catch { root.Moves = maxMoves; }
                }
        }
        void Apply(Slot s, Actions.Decision d, string m)
        {
            if (s.Sim != null)
            {
                s.G.HandleMove(m, d.Actor, false, out _);
                s.Moves++; s.TurnMoves++; Interlocked.Increment(ref MainAgent.Steps);
                if (m.StartsWith("c_toggle_")) s.Toggles++;
                if (MainAgent.Opener(d.Phase)) s.Sim.Openers++;
                s.PrevKey = d.Phase + "|" + m; s.PrevActor = d.Actor;
                return;
            }
            if (ahead != null && agents[d.Actor] == null && (plannerSeat < 0 || plannerSeat == d.Actor)) m = ahead.Plan(s.G, d, m, new Random(unchecked(s.Setup.Seed * 31 + s.Moves)));
            if (planner != null && agents[d.Actor] == null && (plannerSeat < 0 || plannerSeat == d.Actor)) m = planner.Plan(s.G, d, m);
            if (cfW != null && agents[d.Actor] == null && Counterfactual.Eligible(d, d.Actor) && cfRng.NextDouble() < cfP)
                Counterfactual.Branch(s.G, d, d.Actor, s.Game, s.Setup.Seed, m, cfReps, cfEps, cfAgent, cfW, cfD, enc);
            if (anySearch && d.Phase == OpenerSearch.FirstOpener) s.Snap = s.G.Clone();   // only the search reads it
            s.G.HandleMove(m, d.Actor, false, out _);
            s.Last[s.Moves % s.Last.Length] = (s.G.turnNumber, d.Actor, d.Phase, d.Moves, m);
            s.Moves++; s.TurnMoves++;
            if (m.StartsWith("c_toggle_")) s.Toggles++;
            s.PrevKey = d.Phase + "|" + m; s.PrevActor = d.Actor;
            if (traceAt > 0 && s.Moves >= traceAt && s.Moves < traceAt + 40)
                Console.Error.WriteLine($"trace game {s.Game} move {s.Moves} turn {s.G.turnNumber} actor {d.Actor} phase {d.Phase} [{string.Join(",", d.Moves)}] -> {m}");
        }

        while (true)
        {
            while (live.Count < k && next < games) live.Add(NewSlot());
            pending.Clear(); jobs.Clear();
            if (prof) Lap();
            for (int i = 0; i < live.Count; i++)
            {
                if (live[i].Plan != null) continue;
                Actions.Decision d = null; bool err = false;
                try { d = Advance(live[i]); } catch { err = true; }
                if (d != null)
                {
                    OpenerSearch.Job job = null;
                    if (searchN[d.Actor] > 0)
                        try { job = search.Build(live[i].G, live[i].Snap, d, searchN[d.Actor], live[i].Rng); } catch { job = null; }
                    if (job != null) { jobs.Add((live[i], d, job)); if (!double.IsNaN(margin)) pending.Add((live[i], d)); }
                    else pending.Add((live[i], d));
                    continue;
                }
                if (live[i].AugTurn > 0 && !err)   // the game ended before its hand-over turn: play a normal game in its place
                {
                    var o = live[i];
                    live[i] = new Slot { Game = o.Game, Setup = o.Setup, G = Match.Create(o.Setup), Rng = new Random(o.Setup.Seed ^ 0x5EED) };
                    i--; continue;
                }
                int w = Finish(live[i], err);
                if (setLen > 1 && live[i].InSet + 1 < setLen && live[i].Game + 1 < games) { live[i] = NextInSet(live[i], w); i--; continue; }
                live[i] = null;
            }
            live.RemoveAll(s => s == null);
            if (netPlan != null && live.Count > 0)
            {
                PlayCopies();
                if (pending.Count == 0) continue;   // plans finished without a new question: go on with their games
            }
            if (pending.Count == 0 && jobs.Count == 0 && live.Count < k && next < games) continue;   // refill finished slots first

            if (prof) tAdvance += Lap();
            bool done = pending.Count == 0 && jobs.Count == 0 && live.Count == 0 && next >= games;
            int nEval = jobs.Sum(j => j.job.Rows.Count);
            stdout.Write(done ? -1 : pending.Count); stdout.Write(results.Count); stdout.Write(nEval);
            foreach (var (s, d) in pending) { stdout.Write(live.IndexOf(s.Sim?.Root ?? s)); stdout.Write(s.Game); stdout.Write(Player(s, d)); }
            // v3: features are sparse: nnz per row, then all column indices (uint16), then all values (float32).
            if (prof) tWrite += Lap();
            nnz.Clear(); idx.Clear(); val.Clear();
            foreach (var (s, d) in pending)
            {
                enc.Encode(s.G, d.Actor, d, feat);
                nnz.Add(Sparse.Append(feat, idx, val));
            }
            if (prof) tEncode += Lap();
            stdout.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(nnz)));
            stdout.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(idx)));
            stdout.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(val)));
            foreach (var (s, d) in pending)
            {
                Array.Clear(mask);
                foreach (var m in d.Moves) { int a = enc.ActionOf(m); if (a >= 0) mask[a] = 1; }
                stdout.Write(mask);
            }
            foreach (var r in results) foreach (var v in r) stdout.Write(v);
            foreach (var j in jobs) foreach (var f in j.job.Feats) stdout.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(f.AsSpan()));
            foreach (var j in jobs) foreach (var mk in j.job.Masks) stdout.Write(mk);
            stdout.Flush();
            results.Clear();
            if (done) break;
            if (prof) tWrite += Lap();

            int n = stdin.ReadInt32();
            if (prof) tWait += Lap();
            if (n < 0)
            {
                // abandon the job (selfplay-hub: another copy of it finished first): the final frame, no results
                stdout.Write(-1); stdout.Write(0); stdout.Write(0); stdout.Flush();
                break;
            }
            if (n != pending.Count) throw new InvalidDataException($"expected {pending.Count} actions, got {n}");
            for (int i = 0; i < n; i++)
            {
                int a = stdin.ReadInt32();
                var (s, d) = pending[i];
                string m = d.Moves.FirstOrDefault(x => enc.ActionOf(x) == a);
                if (m == null) { illegal++; m = d.Moves[s.Rng.Next(d.Moves.Count)]; }
                if (!double.IsNaN(margin) && jobs.Any(j => j.s == s)) { policyPick[s] = m; continue; }   // decided below
                if (netPlan != null && s.Sim == null && (plannerSeat < 0 || plannerSeat == d.Actor) && MainAgent.Plans(d, m))
                {
                    s.Plan = new MainAgent.NetPlan(s.G, d, m, (int)netPlan[0], (int)netPlan[1], netPlan[2], new Random(unchecked(s.Setup.Seed * 31 + s.Moves)).Next(), netPlan.Length > 3 && netPlan[3] == 1,
                        netPlan.Length > 5 ? (int)netPlan[5] : 0);
                    continue;
                }
                try { Apply(s, d, m); }
                catch { s.Moves = maxMoves; }
            }
            if (prof) tApply += Lap();
            int ne = stdin.ReadInt32();
            if (ne != nEval) throw new InvalidDataException($"expected {nEval} values, got {ne}");
            var vals = new float[ne];
            for (int i = 0; i < ne; i++) vals[i] = stdin.ReadSingle();
            int off = 0;
            foreach (var (s, d, job) in jobs)
            {
                var x = search.Solve(job, vals[off..(off + job.Rows.Count)], out var q);
                off += job.Rows.Count;
                if (!double.IsNaN(margin) && policyPick.Remove(s, out var pm))
                {
                    int pi = Array.IndexOf(job.MyActions, enc.ActionOf(pm)), best = 0;
                    for (int i = 1; i < q.Length; i++) if (q[i] > q[best]) best = i;
                    string mv = pm;
                    if (pi < 0 || q[best] - q[pi] > margin)
                    {
                        mv = d.Moves.FirstOrDefault(v => enc.ActionOf(v) == job.MyActions[best]) ?? pm;
                        if (mv != pm) overridden++;
                    }
                    searched++;
                    try { Apply(s, d, mv); }
                    catch { s.Moves = maxMoves; }
                    continue;
                }
                // Sample from the mix, dropping actions under 3% (noise in the solve).
                double z = 0; for (int i = 0; i < x.Length; i++) { if (x[i] < 0.03) x[i] = 0; z += x[i]; }
                double u = s.Rng.NextDouble() * z; int pick = x.Length - 1;
                for (int i = 0; i < x.Length; i++) { u -= x[i]; if (u <= 0) { pick = i; break; } }
                string m = d.Moves.FirstOrDefault(mv => enc.ActionOf(mv) == job.MyActions[pick]) ?? d.Moves[0];
                searched++;
                try { Apply(s, d, m); }
                catch { s.Moves = maxMoves; }
            }
        }
        if (prof)
            Console.Error.WriteLine($"profile: total {tAll.Elapsed.TotalSeconds:F2}s cpu {System.Diagnostics.Process.GetCurrentProcess().TotalProcessorTime.TotalSeconds:F2}s advance {tAdvance:F2} encode {tEncode:F2} write {tWrite:F2} wait {tWait:F2} apply {tApply:F2}");
        if (netPlan != null && MainAgent.Planned > 0) Console.Error.WriteLine($"main planner (nets): {MainAgent.Planned} decisions so far, {(double)MainAgent.Differ / MainAgent.Planned:P1} changed, {MainAgent.Steps / MainAgent.Planned} moves on copies each");
        Console.Error.WriteLine($"selfplay-serve: {games} games, {illegal} actions outside the legal set, {searched} searched decisions, {overridden} policy picks overridden");
    }
}
