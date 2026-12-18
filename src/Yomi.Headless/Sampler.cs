using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// A small sampling profiler that needs nothing installed. The measured process maps its methods to their
/// JIT-compiled code addresses, then starts a second copy of this program ("sampleproc") that, about every 0.5 ms,
/// suspends the measured thread from outside, reads its instruction pointer and the top 4 KB of its stack, and
/// resumes it. (Doing this from a thread inside the same process can deadlock with the garbage collector.)
///   self:  the method the thread was in, if one of ours; time in framework code (List, Dictionary, string...)
///          goes to the nearest method of ours on the stack, marked (+framework);
///   total: every method of ours with an address on the scanned stack. Stale stack slots can add callers that are
///          no longer active, so this is an upper bound.
/// </summary>
public sealed unsafe class Sampler : IDisposable
{
    [DllImport("kernel32")] static extern uint GetCurrentThreadId();
    [DllImport("kernel32")] static extern IntPtr OpenThread(uint access, bool inherit, uint id);
    [DllImport("kernel32")] static extern IntPtr OpenProcess(uint access, bool inherit, int id);
    [DllImport("kernel32")] static extern uint SuspendThread(IntPtr h);
    [DllImport("kernel32")] static extern uint ResumeThread(IntPtr h);
    [DllImport("kernel32")] static extern bool GetThreadContext(IntPtr h, byte* ctx);
    [DllImport("kernel32")] static extern bool ReadProcessMemory(IntPtr proc, ulong addr, ulong* buf, nint size, out nint read);

    const int StackWords = 2048;
    ulong[] starts, ends; string[] names;
    readonly List<(ulong start, string name, int il)> prepared;
    // Started as early as possible (Program calls Listen when --sample is given) so code compiled during setup is mapped too.
    static JitListener early;
    public static void Listen() { early ??= new JitListener(); }
    readonly JitListener jit = early ??= new JitListener();
    readonly Process child; readonly string file;

    // Exact code ranges of methods compiled from now on (generic instantiations included), from the runtime's
    // own JIT events.
    sealed class JitListener : System.Diagnostics.Tracing.EventListener
    {
        public readonly List<(ulong start, ulong size, string name)> Methods = new();
        protected override void OnEventSourceCreated(System.Diagnostics.Tracing.EventSource s)
        {
            if (s.Name == "Microsoft-Windows-DotNETRuntime")
                EnableEvents(s, System.Diagnostics.Tracing.EventLevel.Verbose, (System.Diagnostics.Tracing.EventKeywords)0x10);
        }
        protected override void OnEventWritten(System.Diagnostics.Tracing.EventWrittenEventArgs e)
        {
            if (e.EventName == null || !e.EventName.StartsWith("MethodLoadVerbose")) return;
            int a = e.PayloadNames.IndexOf("MethodStartAddress"), z = e.PayloadNames.IndexOf("MethodSize");
            int ns = e.PayloadNames.IndexOf("MethodNamespace"), nm = e.PayloadNames.IndexOf("MethodName");
            string type = e.Payload[ns] as string ?? ""; int dot = type.LastIndexOf('.');
            if (dot >= 0 && !type.Contains('[')) type = type[(dot + 1)..];
            lock (Methods) Methods.Add((Convert.ToUInt64(e.Payload[a]), Convert.ToUInt64(e.Payload[z]), $"{type}.{e.Payload[nm]}"));
        }
    }

    public Sampler()
    {
        Thread.Sleep(200);   // let the listener attach
        prepared = MapMethods();
        file = Path.Combine(Path.GetTempPath(), $"yomi-samples-{Environment.ProcessId}.bin");
        var psi = new ProcessStartInfo(Environment.ProcessPath, $"sampleproc {Environment.ProcessId} {GetCurrentThreadId()} \"{file}\"")
        { RedirectStandardInput = true, UseShellExecute = false };
        child = Process.Start(psi);
        Thread.Sleep(300);
    }

    public void Dispose()
    {
        if (child.HasExited) return;
        child.StandardInput.Close();
        child.WaitForExit();
        Thread.Sleep(1500);   // runtime events reach the listener with a delay
        jit.Dispose();
        // JIT events where we have them; otherwise the start found by MapMethods with a size guessed from the IL.
        var all = new List<(ulong start, ulong end, string name)>();
        lock (jit.Methods) foreach (var m in jit.Methods) all.Add((m.start, m.start + m.size, m.name));
        var known = new HashSet<ulong>(all.Select(x => x.start));
        foreach (var p in prepared) if (!known.Contains(p.start)) all.Add((p.start, p.start + 256 + 16 * (ulong)p.il, p.name + "?"));
        all.Sort((a, b) => a.start.CompareTo(b.start));
        starts = all.Select(x => x.start).ToArray(); names = all.Select(x => x.name).ToArray();
        ends = new ulong[starts.Length];
        for (int i = 0; i < starts.Length; i++) ends[i] = Math.Min(all[i].end, i + 1 < starts.Length ? starts[i + 1] : ulong.MaxValue);
        jitCount = jit.Methods.Count;
    }
    int jitCount;

    /// <summary>The "sampleproc" side: samples until stdin closes, then writes the samples.</summary>
    public static int RunChild(string[] args)
    {
        int pid = int.Parse(args[1]); uint tid = uint.Parse(args[2]); string path = args[3];
        IntPtr th = OpenThread(0x0002 | 0x0008 | 0x0040, false, tid);
        IntPtr ph = OpenProcess(0x0010 | 0x0400, false, pid);   // VM read, query
        if (th == IntPtr.Zero || ph == IntPtr.Zero) { Console.Error.WriteLine("sampleproc: cannot open target"); return 1; }
        bool done = false;
        new Thread(() => { Console.In.ReadToEnd(); done = true; }) { IsBackground = true }.Start();
        byte* raw = stackalloc byte[1232 + 16];
        byte* ctx = (byte*)(((ulong)raw + 15) & ~15UL);
        var buf = new ulong[StackWords];
        using var w = new BinaryWriter(File.Create(path));
        long n = 0;
        while (!done)
        {
            Thread.Sleep(0); Thread.SpinWait(5000);
            new Span<byte>(ctx, 1232).Clear();
            *(uint*)(ctx + 0x30) = 0x00100001;   // CONTEXT_AMD64 | CONTEXT_CONTROL
            if (SuspendThread(th) == uint.MaxValue) break;
            ulong rip = 0; nint got = 0;
            if (GetThreadContext(th, ctx))
            {
                rip = *(ulong*)(ctx + 0xF8);
                ulong rsp = *(ulong*)(ctx + 0x98);
                // In 4 KB pieces: a read that runs past the top of the stack fails as a whole.
                fixed (ulong* b = buf)
                    for (int part = 0; part < StackWords / 512; part++)
                    {
                        if (!ReadProcessMemory(ph, rsp + (ulong)part * 4096, b + part * 512, 4096, out nint r) || r != 4096) break;
                        got += r;
                    }
            }
            ResumeThread(th);
            if (rip == 0) continue;
            int words = (int)(got / 8);
            w.Write(rip); w.Write(words);
            for (int i = 0; i < words; i++) w.Write(buf[i]);
            n++;
        }
        return 0;
    }

    // Native code ranges of every method in the rules engine and this program, compiled now.
    static List<(ulong start, string name, int il)> MapMethods()
    {
        var list = new List<(ulong start, string name, int il)>();
        foreach (var asm in new[] { typeof(YRulesGame).Assembly, typeof(Sampler).Assembly })
            foreach (var t in SafeTypes(asm))
            {
                if (t.ContainsGenericParameters) continue;
                const BindingFlags all = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
                foreach (var m in t.GetMethods(all).Cast<MethodBase>().Concat(t.GetConstructors(all)))
                {
                    try
                    {
                        if (m.IsAbstract || m.ContainsGenericParameters || m.GetMethodBody() == null) continue;
                        RuntimeHelpers.PrepareMethod(m.MethodHandle);
                        ulong p = Resolve((ulong)m.MethodHandle.GetFunctionPointer());
                        if (p != 0) list.Add((p, $"{t.Name}.{m.Name}", m.GetMethodBody().GetILAsByteArray().Length));
                    }
                    catch { }
                }
            }
        return list;
    }

    static IEnumerable<Type> SafeTypes(Assembly a)
    {
        try { return a.GetTypes(); } catch (ReflectionTypeLoadException e) { return e.Types.Where(t => t != null); }
    }

    // Follow precode stubs (jmp [rip+x], jmp rel32) to the compiled code.
    static ulong Resolve(ulong p)
    {
        for (int hop = 0; hop < 4 && p != 0; hop++)
        {
            byte* b = (byte*)p;
            if (b[0] == 0xFF && b[1] == 0x25) p = *(ulong*)(p + 6 + (ulong)(long)*(int*)(b + 2));
            else if (b[0] == 0xE9) p = (ulong)((long)p + 5 + *(int*)(b + 1));
            else break;
        }
        return p;
    }

    int Find(ulong ip)
    {
        int i = Array.BinarySearch(starts, ip);
        if (i < 0) i = ~i - 1;
        return i >= 0 && ip < ends[i] ? i : -1;
    }

    public IEnumerable<string> Report(int top = 40)
    {
        var self = new Dictionary<string, int>(); var total = new Dictionary<string, int>();
        int n = 0, outside = 0;
        using (var r = new BinaryReader(File.OpenRead(file)))
            while (r.BaseStream.Position < r.BaseStream.Length)
            {
                ulong rip = r.ReadUInt64(); int words = r.ReadInt32();
                var stack = new ulong[words];
                for (int i = 0; i < words; i++) stack[i] = r.ReadUInt64();
                n++;
                int leaf = Find(rip), firstOurs = leaf;
                var seen = new HashSet<int>();
                if (leaf >= 0) seen.Add(leaf);
                foreach (ulong v in stack)
                {
                    int j = Find(v);
                    if (j < 0) continue;
                    if (firstOurs < 0) firstOurs = j;
                    seen.Add(j);
                }
                if (firstOurs < 0) { outside++; continue; }
                string sn = names[firstOurs] + (leaf < 0 ? " (+framework)" : "");
                self[sn] = self.GetValueOrDefault(sn) + 1;
                foreach (int j in seen) total[names[j]] = total.GetValueOrDefault(names[j]) + 1;
            }
        File.Delete(file);
        yield return $"sampler: {n} samples, {starts.Length} methods mapped ({jitCount} from JIT events), {outside} with none of ours on the stack";
        yield return "  self:";
        foreach (var kv in self.OrderByDescending(kv => kv.Value).Take(top))
            yield return $"    {100.0 * kv.Value / n,5:F1}%  {kv.Key}";
        yield return "  total (upper bound):";
        foreach (var kv in total.OrderByDescending(kv => kv.Value).Take(top))
            yield return $"    {100.0 * kv.Value / n,5:F1}%  {kv.Key}";
    }
}
