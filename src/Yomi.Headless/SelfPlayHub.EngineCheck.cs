using System.Collections.Concurrent;
using System.Text.RegularExpressions;

namespace Yomi.Headless;

/// <summary>
/// While the compact engine plays (SelfPlayHub.Engine.cs), one game in YOMI_ENGINE_CHECK (default 200, 0: none) is played again by an ordinary selfplay-serve process: the same deal, given
/// the same actions, must ask for the same decisions (seat, inputs, legal moves) and end the same way. At the first difference the engine is stopped for good: the file
/// next to its DLL, named as it with ".off" added, says what differed, and every hub that finds that file gives all games to the worker processes from its next play call on.
/// To stop the engine by hand, make that file; to allow it again, delete it. Runs on its own thread; games are left out if it falls behind.
/// </summary>
public static unsafe partial class SelfPlayHub
{
    static class EngineCheck
    {
        public sealed class Row { public int Actor, Action; public ushort[] Col; public float[] Val; public byte[] Mask; }
        public sealed class Game { public string Args; public int Seed; public readonly List<Row> Rows = new(); public int[] Result; }

        static readonly int every = int.TryParse(Environment.GetEnvironmentVariable("YOMI_ENGINE_CHECK"), out var n) && n >= 0 ? n : 200;
        static BlockingCollection<Game> games = new(64); static readonly object gate = new();
        static Thread thread; static W worker; static volatile bool stopping;
        static long same, left;

        /// <summary>Whether the game with this deal is checked: spread by a hash, since the deals' characters go round with the seed.</summary>
        public static bool Picks(int seed)
        {
            if (every == 0) return false;
            ulong z = (ulong)(uint)seed * 0x9E3779B97F4A7C15ul; z ^= z >> 29; z *= 0xBF58476D1CE4E5B9ul; z ^= z >> 32;
            return z % (ulong)every == 0;
        }

        public static void Add(Game g)
        {
            lock (gate)
            {
                if (stopping || EngineLib.Stopped) return;
                thread ??= Start();
                if (!games.TryAdd(g)) left++;
            }
        }

        static Thread Start()
        {
            var t = new Thread(Loop) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "engine check" }; t.Start(); return t;
        }

        static void Loop()
        {
            try
            {
                worker = Spawn(quiet: true).w;
                foreach (var g in games.GetConsumingEnumerable())
                {
                    if (stopping) return;
                    string what = Replay(g);
                    if (what != null) { EngineLib.Stop($"seed {g.Seed}, {what}\njob {g.Args}\nactions {string.Join(' ', g.Rows.Select(r => r.Action))}"); return; }
                    if (++same % 500 == 0 || same == 10) Log($"compact engine: {same} games played again by the old engine, no difference ({left} left out)");
                }
            }
            catch (Exception e) { if (!stopping) EngineLib.StopHere($"the check against the old engine failed ({e.GetType().Name}: {e.Message}) after {same} games without a difference"); }
        }

        /// <summary>Null, or what differs.</summary>
        static string Replay(Game g)
        {
            StartJob(worker, g.Args); int at = 0; string what = null;
            while (true)
            {
                var f = ReadFrame(worker.Out);
                if (f.Done || f.NRes > 0)
                {
                    if (what == null && at < g.Rows.Count) what = $"the old engine ends the game after decision {at} of {g.Rows.Count}";
                    if (what == null && f.NRes > 0 && !f.Res.AsSpan(1, 7).SequenceEqual(g.Result.AsSpan(1, 7))) what = $"result: old {string.Join(' ', f.Res.Skip(1).Take(7))}, new {string.Join(' ', g.Result.Skip(1))}";
                    if (what == null && f.NRes > 0) g.Result = null;   // seen
                    if (f.Done) return what ?? (g.Result != null ? "the old engine gives no result" : null);
                }
                if (f.N == 0) { Send(worker, []); continue; }
                if (f.N != 1) what ??= $"{f.N} decisions at once in one game";
                else if (at >= g.Rows.Count) what ??= $"the old engine goes on after decision {at}";
                else
                {
                    var r = g.Rows[at];
                    if (f.Meta[2] != r.Actor) what ??= $"decision {at}: seat {f.Meta[2]} decides, new {r.Actor}";
                    else if (!f.Mask.AsSpan(0, NA).SequenceEqual(r.Mask)) what ??= $"decision {at}: other legal moves";
                    else if (!f.Col.AsSpan().SequenceEqual(r.Col) || !System.Runtime.InteropServices.MemoryMarshal.AsBytes(f.Val.AsSpan()).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(r.Val.AsSpan()))) what ??= $"decision {at}: other inputs";
                }
                if (what != null) { worker.In.Write(BitConverter.GetBytes(-1)); worker.In.Flush(); continue; }   // abandon: the final frame follows
                Send(worker, [g.Rows[at++].Action]);
            }
        }

        public static void End()
        {
            lock (gate) { if (thread == null) return; stopping = true; games.CompleteAdding(); }
            try { worker?.In.Close(); if (worker != null && !worker.P.WaitForExit(2000)) worker.P.Kill(); } catch { }
            thread.Join(5000);
            Log($"compact engine: {same} games played again by the old engine, {(EngineLib.Stopped ? "STOPPED" : "no difference")} ({left + games.Count} left out)");
            lock (gate) { thread = null; worker = null; games = new(64); stopping = false; }   // a hub inside the trainer may be started again
        }

        /// <summary>The job of one game of a job.</summary>
        public static string One(string args, int seed) => Regex.Replace(Regex.Replace(Regex.Replace(args, @"--games \d+", "--games 1"), @"--seed -?\d+", $"--seed {seed}"), @"--k \d+", "--k 1");
    }
}
