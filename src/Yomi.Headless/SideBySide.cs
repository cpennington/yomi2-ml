using System.Collections.Concurrent;
using System.Diagnostics;

namespace Yomi.Headless;

/// <summary>A few pieces of work at once, on the caller's thread and seven helper threads that live as long as the process. Parallel.For, used for this at first, sometimes came back 3 to 10 s
/// after its last piece was done (job 1229q: every file was read within 0.09 s, the loop took up to 10 s): it waits for thread-pool threads that may start late. Here the caller takes pieces like
/// everyone else and waits only for pieces a helper has already begun, so a helper that wakes up late costs nothing.</summary>
static class SideBySide
{
    const int Helpers = 7;
    static BlockingCollection<Batch> queue;
    /// <summary>Seconds the last Run waited for helpers after the caller had no more to do.</summary>
    public static double Waited;

    sealed class Batch(int n, Action<int> work)
    {
        int next, done; Exception error;
        readonly ManualResetEventSlim all = new();
        public void Work()
        {
            for (int i; (i = Interlocked.Increment(ref next) - 1) < n;)
            {
                try { work(i); } catch (Exception e) { Interlocked.CompareExchange(ref error, e, null); }
                if (Interlocked.Increment(ref done) == n) all.Set();
            }
        }
        public void Wait() { all.Wait(); if (error != null) throw new AggregateException(error); }
    }

    /// <summary>work(0) .. work(n - 1), each once; returns when all are done and throws if one threw. One caller at a time.</summary>
    public static void Run(int n, Action<int> work)
    {
        Waited = 0; if (n == 0) return;
        if (queue == null && n > 1)
        {
            queue = new();
            for (int h = 0; h < Helpers; h++) new Thread(() => { foreach (var b in queue.GetConsumingEnumerable()) b.Work(); }) { IsBackground = true, Name = "side-by-side" }.Start();
        }
        var batch = new Batch(n, work);
        for (int h = 0; h < Math.Min(Helpers, n - 1); h++) queue.Add(batch);
        batch.Work(); long t = Stopwatch.GetTimestamp(); batch.Wait(); Waited = Stopwatch.GetElapsedTime(t).TotalSeconds;
    }
}
