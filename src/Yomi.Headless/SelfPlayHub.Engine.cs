using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// Games played inside the hub by the compact engine, instead of in selfplay-serve processes (2026-12-29, speed). The engine is a DLL of its own,
/// never part of this repository; without it, or without YOMI_ENGINE=1, every game is played as before. It plays the same games: the same deals, moves offered, inputs and results
/// for the same actions, in frames of the same rows in the same order. The Hard AI's moves (its seats, augmented starts, a turn over its budget) are made in the engine
/// too, the same as the old engine's. Seats of other players (random, scripted) stay with the worker processes.
///   YOMI_ENGINE=1            on
///   YOMI_ENGINE_DLL=path     the engine (default: the path in data/engine/yomi2_engine.txt; a loaded DLL cannot be replaced, so a new one gets a new name and that file is changed)
///   YOMI_ENGINE_CHECK=200    one game in so many is played again by the old engine, and any difference stops this one (SelfPlayHub.EngineCheck.cs)
///   YOMI_ENGINE_K=256        games in flight per job of the engine; YOMI_ENGINE_GATHER=1: the share of its workers a batch waits for (within gather_ms)
///   YOMI_ENGINE_HARD=0       the Hard AI's seats and augmented starts stay with the worker processes
///   YOMI_ENGINE_HARD_JOB=64  games with a Hard AI seat in one job of the engine (its moves take most of such a game's time, and a job is played by one thread)
///   YOMI_ENGINE_PROCS=6      worker processes for the games that stay, in jobs of YOMI_ENGINE_HARD_CHUNK=16 games
///   YOMI_WORKER_CORES=1      (as for the processes, python/cpu_share.py) its threads keep off the last quarter of the hardware threads
/// </summary>
public static unsafe partial class SelfPlayHub
{
    static int EnvInt(string name, int or) => int.TryParse(Environment.GetEnvironmentVariable(name), out var v) && v > 0 ? v : or;
    static readonly int EngineK = EnvInt("YOMI_ENGINE_K", 256), EngineProcs = EnvInt("YOMI_ENGINE_PROCS", 6), EngineHardChunk = EnvInt("YOMI_ENGINE_HARD_CHUNK", 16), EngineHardJob = EnvInt("YOMI_ENGINE_HARD_JOB", 64);
    static readonly bool EngineHard = Environment.GetEnvironmentVariable("YOMI_ENGINE_HARD") != "0";
    static readonly double EngineGather = double.TryParse(Environment.GetEnvironmentVariable("YOMI_ENGINE_GATHER"), System.Globalization.CultureInfo.InvariantCulture, out var eg) ? eg : 1;

    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentThread();
    [DllImport("kernel32.dll")] static extern nuint SetThreadAffinityMask(IntPtr thread, nuint mask);
    /// <summary>The calling thread keeps to the hardware threads cpu_share.py gives the worker processes.</summary>
    static void KeepToWorkerCores()
    {
        int n = Environment.ProcessorCount;
        if (!OperatingSystem.IsWindows() || Environment.GetEnvironmentVariable("YOMI_WORKER_CORES") != "1" || n < 8 || n > 64) return;
        SetThreadAffinityMask(GetCurrentThread(), ((nuint)1 << (n - (n / 4 + 1) / 2 * 2)) - 1);
    }

    [StructLayout(LayoutKind.Sequential)]
    struct EngineFrame
    {
        public int Rows, Features, Results, Seed, Index, Moves, Illegal, Errors;
        public int* Meta; public int* Nnz; public ushort* Col; public float* Val; public byte* Mask; public int* Res; public byte* History;
    }

    static class EngineLib
    {
        const int Version = 2;
        public static delegate* unmanaged<IntPtr> New;
        public static delegate* unmanaged<IntPtr, int, int, int*, int, int, int, int, int, int> Start;
        public static delegate* unmanaged<IntPtr, EngineFrame*, int> Next;
        public static delegate* unmanaged<IntPtr, int*, int, int> Act;
        static bool loaded, stopped; static string dll;
        /// <summary>Whether the next call's games may go to the engine.</summary>
        public static bool On => loaded && !Stopped;
        /// <summary>A difference was found, by this hub or another, or someone made the file.</summary>
        public static bool Stopped
        {
            get
            {
                if (!stopped && loaded && File.Exists(dll + ".off")) { stopped = true; Log($"compact engine off: {dll}.off is there; every game goes to the worker processes"); }
                return stopped;
            }
        }
        /// <summary>Only for this hub: the check itself cannot go on.</summary>
        public static void StopHere(string why) { stopped = true; Log($"compact engine off: {why}; every game goes to the worker processes"); }
        public static void Stop(string why)
        {
            Log($"compact engine: IT DIFFERS FROM THE OLD ENGINE, {why}");
            try { File.WriteAllText(dll + ".off", $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {why}\n"); } catch (Exception e) { Log($"compact engine: {dll}.off not written ({e.Message})"); }
            stopped = true;
        }

        // settings the engine knows nothing of: measurements that look inside the old engine's games, and other inputs
        static readonly string[] NotWith = ["YOMI_MAIN_PLANNER", "YOMI_COMBO_PLANNER", "YOMI_CF_OUT", "YOMI_GAMEEND_OUT", "YOMI_BELIEF", "YOMI_TRACE_AT", "YOMI_SAMPLE_DIR", "YOMI_SET_INPUTS", "YOMI_OPTION_INPUTS"];

        /// <summary>Loads the engine if YOMI_ENGINE=1. If it cannot be used the hub says why and plays as before.</summary>
        public static void Load(string repoRoot)
        {
            if (loaded || Environment.GetEnvironmentVariable("YOMI_ENGINE") != "1") return;
            try
            {
                dll = Environment.GetEnvironmentVariable("YOMI_ENGINE_DLL") is { Length: > 0 } p ? p : File.ReadAllText(Path.Combine(repoRoot, "data", "engine", "yomi2_engine.txt")).Trim();
                foreach (var v in NotWith) if (Environment.GetEnvironmentVariable(v) is { Length: > 0 } x && x != "0") throw new NotSupportedException($"not with {v}");
                foreach (var v in (string[])["YOMI_ORACLE", "YOMI_SPEED_INPUTS", "YOMI_GEM_INPUTS"]) if (Environment.GetEnvironmentVariable(v) != "1") throw new NotSupportedException($"only with {v}=1");
                var lib = NativeLibrary.Load(dll);
                IntPtr F(string name) => NativeLibrary.GetExport(lib, name);
                int version = ((delegate* unmanaged<int>)F("y2_version"))(), nf = ((delegate* unmanaged<int>)F("y2_features"))(), na = ((delegate* unmanaged<int>)F("y2_actions"))();
                if (version != Version || nf != NF || na != NA) throw new InvalidDataException($"version {version}, {nf} features, {na} actions; the hub has {Version}, {NF}, {NA}");
                New = (delegate* unmanaged<IntPtr>)F("y2_new"); Start = (delegate* unmanaged<IntPtr, int, int, int*, int, int, int, int, int, int>)F("y2_start");
                Next = (delegate* unmanaged<IntPtr, EngineFrame*, int>)F("y2_next"); Act = (delegate* unmanaged<IntPtr, int*, int, int>)F("y2_act");
                Engine.Init(Path.Combine(repoRoot, "dumps"));   // for the deals
                loaded = true;
                if (!Stopped) Log($"compact engine on: {dll}");
            }
            catch (Exception e) { Log($"compact engine off ({e.GetType().Name}: {e.Message}): every game goes to the worker processes"); }
        }
    }

    /// <summary>A worker of the call that is no process: its reader thread plays the games between two frames.</summary>
    sealed class EngineWorker
    {
        static readonly object oldEngine = new();   // one thread at a time: the old engine keeps some state in statics

        readonly IntPtr batch = EngineLib.New();
        readonly Frame[] frames = [new(), new()]; int turn;   // the hub still records the last frame's rows while the next one is made
        readonly SemaphoreSlim ready = new(0);
        int[] actions = []; int nActions; bool waiting; volatile bool abort;
        Dictionary<string, string> opts; int seed0, budget;
        readonly Dictionary<int, EngineCheck.Game> watched = new();   // this job's games that the old engine plays again

        public void Start(string args)
        {
            opts = new(); var a = args.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            for (int i = 0; i < a.Length; i++) if (a[i].StartsWith("--")) opts[a[i][2..]] = i + 1 < a.Length && !a[i + 1].StartsWith("--") ? a[++i] : "true";
            int Get(string key, int or) => opts.TryGetValue(key, out var v) ? int.Parse(v) : or;
            int games = Get("games", 0); seed0 = Get("seed", 1); budget = Get("turn-budget", 200);
            double aug = double.Parse(opts.GetValueOrDefault("aug-frac", "0"), System.Globalization.CultureInfo.InvariantCulture); int augTurns = Get("aug-turns", 12);
            int hard = 0; for (int i = 0; i < 2; i++) if (opts.GetValueOrDefault("agent" + i, "net") == "builtin") hard |= 1 << i;
            var s = new int[6 * Math.Max(1, games)];
            for (int i = 0; i < games; i++)
            {
                var m = Deal.SetupWith(seed0 + i, opts);
                (s[6 * i], s[6 * i + 1], s[6 * i + 2], s[6 * i + 3], s[6 * i + 4]) = (m.Seed, (int)m.C0, (int)m.C1, (int)m.G0, (int)m.G1);
                if (aug > 0) { var r = new Random(m.Seed ^ 0xA46); if (r.NextDouble() < aug) s[6 * i + 5] = 2 + r.Next(augTurns); }   // as SelfPlayServer.NewSlot
            }
            waiting = false; abort = false; watched.Clear();
            for (int i = 0; i < games; i++) if (EngineCheck.Picks(seed0 + i)) watched[i] = new() { Args = EngineCheck.One(args, seed0 + i), Seed = seed0 + i };
            int ok; fixed (int* p = s) ok = EngineLib.Start(batch, Get("k", 64), games, p, Get("max-moves", 1000), budget, Get("max-toggles", 8), opts.ContainsKey("no-backout") ? 1 : 0, hard);
            if (ok != 1) throw new InvalidDataException("the compact engine refused the job: " + args);
        }

        public void Act(ReadOnlySpan<int> a)
        {
            if (actions.Length < a.Length) actions = new int[a.Length];
            a.CopyTo(actions); nActions = a.Length; ready.Release();
        }
        public void Abort() { abort = true; ready.Release(); }

        /// <summary>The job's next frame, once the last one is answered.</summary>
        public Frame Next()
        {
            if (waiting)
            {
                ready.Wait(); waiting = false;
                if (abort) return new Frame { Done = true, Off = [0], Meta = [], Nnz = [], Col = [], Val = [], Mask = [], Res = [] };
                if (watched.Count > 0) Watch(frames[turn]);
                fixed (int* p = actions) if (EngineLib.Act(batch, p, nActions) != 1) throw new InvalidDataException($"the compact engine did not take {nActions} actions");
            }
            EngineFrame e; int code;
            while ((code = EngineLib.Next(batch, &e)) >= 2) { if (code == 2) Rescued(e); else Capped(e); }
            if (code < 0) throw new InvalidOperationException("the compact engine failed");
            if (code == 1 && (e.Illegal > 0 || e.Errors > 0)) Log($"compact engine: {e.Illegal} actions outside the legal set, {e.Errors} games ended by an error (job seed {seed0})");
            waiting = code == 0;
            var f = frames[turn ^= 1];
            f.N = e.Rows; f.NRes = e.Results; f.Done = code == 1;
            f.Meta = Copy(f.Meta, e.Meta, 3 * e.Rows); f.Nnz = Copy(f.Nnz, e.Nnz, e.Rows); f.Col = Copy(f.Col, e.Col, e.Features); f.Val = Copy(f.Val, e.Val, e.Features);
            f.Mask = Copy(f.Mask, e.Mask, e.Rows * NA); f.Res = Copy(f.Res, e.Res, 8 * e.Results);
            if (f.Off == null || f.Off.Length <= f.N) f.Off = new int[Math.Max(64, f.N) + 1];
            for (int i = 0; i < f.N; i++) f.Off[i + 1] = f.Off[i] + f.Nnz[i];
            for (int i = 0; watched.Count > 0 && i < f.NRes; i++)
                if (watched.Remove(f.Res[8 * i], out var g)) { g.Result = f.Res[(8 * i)..(8 * i + 8)]; EngineCheck.Add(g); }
            return f;
        }
        /// <summary>The last frame's decisions of the games to check, with the actions they got.</summary>
        void Watch(Frame f)
        {
            for (int r = 0; r < f.N; r++)
                if (watched.TryGetValue(f.Meta[3 * r + 1], out var g))
                    g.Rows.Add(new() { Actor = f.Meta[3 * r + 2], Action = actions[r], Col = f.Col[f.Off[r]..f.Off[r + 1]], Val = f.Val[f.Off[r]..f.Off[r + 1]], Mask = f.Mask[(r * NA)..((r + 1) * NA)] });
        }
        static T[] Copy<T>(T[] to, T* from, int n) where T : unmanaged
        {
            if (to == null || to.Length < n) to = new T[Math.Max(64, n + n / 4)];
            if (n > 0) new ReadOnlySpan<T>(from, n).CopyTo(to);
            return to;
        }

        void Rescued(in EngineFrame e)
        {
            var s = Deal.SetupWith(seed0 + e.Index, opts);
            Console.Error.WriteLine($"capped turn budget: game {e.Index} seed {s.Seed} {s.C0}/{s.G0} vs {s.C1}/{s.G1}, after {e.Moves} moves a turn past {budget}: the builtin AI finishes the turn");
        }

        /// <summary>The moves the net was offered (all but the back-outs kept from it; not the few dropped for leading nowhere).</summary>
        List<string> Offered(Actions.Decision d)
        {
            if (!opts.ContainsKey("no-backout")) return d.Moves;
            var l = d.Moves.Where(m => !m.EndsWith("c_cancel")).ToList(); return l.Count > 0 ? l : d.Moves;
        }

        /// <summary>A game cut off at the move cap: its last moves, as selfplay-serve prints them.</summary>
        void Capped(in EngineFrame e)
        {
            lock (oldEngine)
            {
                var s = Deal.SetupWith(seed0 + e.Index, opts); var last = new List<string>(); int i = 0;
                try
                {
                    var g = Match.Create(s);
                    for (; i < e.Moves; i++)
                    {
                        var d = Actions.Legal(g); string m = d.Moves[e.History[i]]; g.HandleMove(m, d.Actor, false, out _);
                        if (i >= e.Moves - 40) last.Add($"capped   move {i} turn {g.turnNumber} actor {d.Actor} phase {d.Phase} [{string.Join(",", Offered(d))}] -> {m}");
                    }
                    Console.Error.WriteLine($"capped game {e.Index} seed {s.Seed} {s.C0}/{s.G0} vs {s.C1}/{s.G1}: {e.Moves} moves, turn {g.turnNumber}, agents {opts.GetValueOrDefault("agent0", "net")}/{opts.GetValueOrDefault("agent1", "net")}; its last {last.Count} moves:");
                    foreach (var l in last) Console.Error.WriteLine(l);
                }
                catch (Exception x) { Console.Error.WriteLine($"capped game {e.Index} seed {e.Seed}: {e.Moves} moves; not replayed past move {i} ({x.Message})"); }
            }
        }
    }
}
