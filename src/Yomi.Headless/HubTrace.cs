using System.Text.Json;

namespace Yomi.Headless;

/// <summary>
/// YOMI_HUB_TRACE=path (2026-12-31, a measuring tool): every 16th batch of a play call runs without graphs, kernel by kernel, with a GPU timing event after each. A piece's time is
/// from the event before it in its lane to its own, so it holds the wait for the GPU too. One JSON line a call: per net kind and piece the milliseconds and the count, and the batches' whole times.
/// </summary>
static class HubTrace
{
    static readonly string path = Environment.GetEnvironmentVariable("YOMI_HUB_TRACE");
    public static bool On => !string.IsNullOrEmpty(path);
    static readonly List<IntPtr> events = new(); static readonly List<(int ev, int lane, string who, string what)> marks = new();
    static readonly Dictionary<string, double[]> sums = new(); static IntPtr start; static int calls;

    public static void Begin(IntPtr t1) { start = t1; marks.Clear(); }

    public static void Mark(IntPtr stream, int lane, string who, string what)
    {
        if (marks.Count == events.Count) events.Add(Cuda.TimedEvent());
        Cuda.EventRecord(events[marks.Count], stream); marks.Add((marks.Count, lane, who, what));
    }

    static void Add(string key, double ms) { if (!sums.TryGetValue(key, out var v)) sums[key] = v = new double[2]; v[0] += ms; v[1]++; }

    /// <summary>Once the batch is done: t2 is the event after its download.</summary>
    public static void End(IntPtr t2, int nets, int learnerRows, int rows)
    {
        var last = new Dictionary<int, IntPtr>(); double all = Cuda.TimedMs(start, t2), end = 0;
        foreach (var (ev, lane, who, what) in marks)
        {
            Add(who + "/" + what, Cuda.TimedMs(last.GetValueOrDefault(lane, start), events[ev])); last[lane] = events[ev];
        }
        foreach (var (lane, ev) in last) { double t = Cuda.TimedMs(start, ev); Add("lane " + lane, t); end = Math.Max(end, t); }
        Add("last lane", end); Add("batch", all); Add("nets", nets); Add("learner rows", learnerRows); Add("rows", rows);
    }

    public static void Write(bool record)
    {
        File.AppendAllText(path, JsonSerializer.Serialize(new { call = calls++, record, sums }) + "\n"); sums.Clear();
    }
}
