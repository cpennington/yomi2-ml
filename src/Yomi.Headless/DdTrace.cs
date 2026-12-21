using System.Diagnostics;
using System.Net.Http;
using System.Text;
using System.Text.Json;

namespace Yomi.Headless;

/// <summary>
/// Datadog APM spans from the engine (2026-12-20, Cale), sent straight to the local Datadog Agent's trace intake
/// (http://localhost:8126/v0.4/traces, JSON), so no .NET tracer or profiler is attached to the engine's hot loop.
/// On only when YOMI_DDTRACE=1 (python/ddspan.py sets it for the hub it starts when tracing is on); DD_TRACE_AGENT_URL
/// overrides the address. The hub's play call is a child of the Python span that sent it (the call's "dd" field:
/// trace_id, parent_id, tid = the trace id's upper 64 bits in hex), and each worker job a child of the play call.
/// Sending never blocks the caller and never throws: a missing Agent only drops spans.
/// </summary>
public static class DdTrace
{
    public static readonly bool Enabled = Environment.GetEnvironmentVariable("YOMI_DDTRACE") == "1";
    static readonly string Url = (Environment.GetEnvironmentVariable("DD_TRACE_AGENT_URL") is { Length: > 0 } u ? u.TrimEnd('/') : "http://localhost:8126") + "/v0.4/traces";
    static readonly string Env = Environment.GetEnvironmentVariable("DD_ENV") is { Length: > 0 } e ? e : "yomi2";
    static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(5) };
    static readonly long Epoch0 = DateTime.UtcNow.Ticks * 100 - Stopwatch.GetTimestamp() * (1_000_000_000L / Stopwatch.Frequency);

    /// <summary>Wall-clock nanoseconds of a Stopwatch timestamp.</summary>
    public static long Ns(long stopwatchTs) => Epoch0 + stopwatchTs * (1_000_000_000L / Stopwatch.Frequency);
    public static long NowNs() => Ns(Stopwatch.GetTimestamp());
    public static ulong NewId() => (ulong)Random.Shared.NextInt64(1, long.MaxValue);

    public sealed class Span
    {
        public ulong TraceId, SpanId = NewId(), ParentId;
        public string Name, Resource, Service = "yomi-hub", Tid;
        public long Start = NowNs(), Duration;
        public int Error;
        public readonly Dictionary<string, string> Meta = new();
        public readonly Dictionary<string, double> Metrics = new();
        public Span Child(string name, string resource = null) => new() { TraceId = TraceId, ParentId = SpanId, Name = name, Resource = resource ?? name, Service = Service, Tid = Tid };
        public void Finish(long endNs = 0) => Duration = Math.Max(0, (endNs > 0 ? endNs : NowNs()) - Start);
    }

    /// <summary>A root span, or a child of the caller's span when the call carries {"trace_id", "parent_id", "tid"}.</summary>
    public static Span Start(string name, string resource, JsonElement? dd)
    {
        var s = new Span { Name = name, Resource = resource, TraceId = NewId() };
        if (dd is { ValueKind: JsonValueKind.Object } d)
        {
            if (d.TryGetProperty("trace_id", out var t) && t.TryGetUInt64(out var tv)) s.TraceId = tv;
            if (d.TryGetProperty("parent_id", out var p) && p.TryGetUInt64(out var pv)) s.ParentId = pv;
            if (d.TryGetProperty("tid", out var h) && h.ValueKind == JsonValueKind.String) s.Tid = h.GetString();
        }
        return s;
    }

    /// <summary>Sends one trace chunk (finished spans of one trace) in the background.</summary>
    public static void Send(IReadOnlyList<Span> spans)
    {
        if (!Enabled || spans.Count == 0) return;
        try
        {
            var buf = new MemoryStream();
            using (var w = new Utf8JsonWriter(buf))
            {
                w.WriteStartArray(); w.WriteStartArray();
                for (int i = 0; i < spans.Count; i++)
                {
                    var s = spans[i];
                    w.WriteStartObject();
                    w.WriteNumber("trace_id", s.TraceId); w.WriteNumber("span_id", s.SpanId); w.WriteNumber("parent_id", s.ParentId);
                    w.WriteString("name", s.Name); w.WriteString("resource", s.Resource ?? s.Name); w.WriteString("service", s.Service);
                    w.WriteString("type", "custom"); w.WriteNumber("start", s.Start); w.WriteNumber("duration", s.Duration); w.WriteNumber("error", s.Error);
                    w.WriteStartObject("meta");
                    w.WriteString("env", Env); w.WriteString("language", "dotnet");
                    if (i == 0 && s.Tid != null) w.WriteString("_dd.p.tid", s.Tid);   // the 128-bit trace id's upper half, on the chunk's first span
                    foreach (var (k, v) in s.Meta) w.WriteString(k, v);
                    w.WriteEndObject();
                    w.WriteStartObject("metrics");
                    if (s.ParentId == 0 || i == 0) w.WriteNumber("_top_level", 1);
                    w.WriteNumber("_sampling_priority_v1", 1);
                    foreach (var (k, v) in s.Metrics) if (double.IsFinite(v)) w.WriteNumber(k, v);
                    w.WriteEndObject();
                    w.WriteEndObject();
                }
                w.WriteEndArray(); w.WriteEndArray();
            }
            var body = buf.ToArray();
            _ = Task.Run(async () =>
            {
                try
                {
                    using var req = new HttpRequestMessage(HttpMethod.Put, Url) { Content = new ByteArrayContent(body) };
                    req.Content.Headers.ContentType = new("application/json");
                    req.Headers.Add("X-Datadog-Trace-Count", "1");
                    req.Headers.Add("Datadog-Meta-Lang", "dotnet");
                    using var r = await Http.SendAsync(req);
                }
                catch { }
            });
        }
        catch { }
    }
}
