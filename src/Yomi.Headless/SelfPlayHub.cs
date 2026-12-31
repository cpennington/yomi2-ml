using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// selfplay-hub: plays batches of games with the policy networks on the GPU in this process, instead of in Python
/// (python/hub.py drives it). It runs the selfplay-serve worker processes the old Python driver (full_bridge.py run_mixed, removed) ran,
/// with the same frames, seeds and gathering, but a round trip from a worker's frame to its actions costs well
/// under a millisecond here instead of several in the Python loop, and games are mostly waiting on that.
///
/// Control: one JSON object per line on stdin, one JSON reply per line on stdout.
///   {"cmd": "play", "nets": {"learner": ["w.bin", "token"], ...}, "specs": [[agent0, agent1, games, seed,
///    learner seat (-1: every net seat), other net key or null], ...], "k": 64, "record": true,
///    "feature_limit": 0, "greedy": false, "seed": 1, "rows": "out.bin"}
///   -> {"results": [[spec, game, seed, winner, turns, c0, c1, g0, g1], ...], "rows": n, "prof": {...}}
///   {"cmd": "forward", "weights": "w.bin", "input": "x.bin", "out": "y.bin"}   (test: logits and raw value)
///   {"cmd": "quit"}
/// The networks run on an NVIDIA GPU, or on the CPU (CpuNet.cs) on a Mac or with --backend cpu / YOMI_HUB_BACKEND=cpu.
/// Weights files: see GpuMlp.ReadWeights. A net is reloaded when its token changes.
/// Remote workers: with YOMI_HUB_LISTEN (or data/remote-workers.txt) the hub also takes game workers on other PCs
/// (remote-workers, see docs/remote-workers.md), with local backup copies of their last jobs.
/// Learner rows file (record): int32 n, nf, na; int64 key[n] (spec * 1e6 + game); int32 actor[n], action[n];
/// float32 logp[n], value[n]; int32 nnz[n]; uint16 col[sum]; float32 val[sum]; uint8 mask[n, ceil(na / 8)]
/// (bits most significant first, as numpy.packbits).
/// </summary>
public static unsafe partial class SelfPlayHub
{
    sealed class Frame
    {
        public int N, NRes; public bool Done;
        public int[] Meta, Nnz, Off; public ushort[] Col; public float[] Val; public byte[] Mask; public int[] Res;
        public List<int[]> HostRes; public Rows HostRows;   // a GPU host's finished job (no rows to run; see GpuHosts)
    }

    sealed class W
    {
        public Process P; public Stream In, Out; public int Spec, Off;   // the job it plays: spec, first game index
        public readonly AutoResetEvent Go = new(false); public volatile bool Stop;
        // a worker on another PC (remote-workers): no process here (P is null), frames over TCP
        public bool Remote, Dead; public string Name; public System.Net.Sockets.TcpClient Tcp;
        public Att A;        // the job copy it plays
        public bool Abort;   // that copy lost (another finished the job first): abandon it at its next frame
        public bool Draining;   // the call is over but it still owes the end of an abandoned job (its reader handles it)
        public bool HasReader; public int Gen;   // a reader thread in this call; which one is current
        // a slot of a GPU host (another PC that plays whole jobs on its own GPU, see SelfPlayHub.GpuHosts.cs): its
        // jobs go out as messages and come back finished, as one Done frame each through Inbox
        public HostConn Host; public int HostSlot, Seq;
        public BlockingCollection<(Frame f, Exception e)> Inbox;
        public EngineWorker Eng;   // no process either: games of nets against nets, played in the hub (SelfPlayHub.Engine.cs)
    }

    /// <summary>YOMI_HUB_REGRAPH=1 records every graph again before each use: only for python/capture_lock_check.py, which wants as many recordings as possible.</summary>
    static readonly bool Regraph = Environment.GetEnvironmentVariable("YOMI_HUB_REGRAPH") == "1";

    /// <summary>Games [Off, Off + N) of spec Spec. Played once, or by a remote worker and a local backup copy.</summary>
    sealed class Job(int spec, int off, int n)
    {
        public readonly int Spec = spec, Off = off, N = n; public bool Done; public readonly List<Att> Live = new();
    }

    /// <summary>One copy of a job on a worker. A local worker's only copy writes straight into the call's results and
    /// rows (as before remote workers); a remote copy or a backup copy keeps its own until it is the first to finish.</summary>
    sealed class Att
    {
        public Job J; public W W; public bool Backup, Buffered; public long Start;
        public List<int[]> Results; public Rows Rows;
    }

    /// <summary>Recorded learner rows (see the rows file).</summary>
    sealed class Rows
    {
        public readonly List<long> Key = new(); public readonly List<int> Actor = new(), Act = new(), Nnz = new();
        public readonly List<float> Lp = new(), V = new(), Val = new(); public readonly List<ushort> Col = new();
        public readonly List<byte> Mask = new();
        public void Clear() { Key.Clear(); Actor.Clear(); Act.Clear(); Nnz.Clear(); Lp.Clear(); V.Clear(); Val.Clear(); Col.Clear(); Mask.Clear(); }   // keeps the room
        public void AddTo(Rows o)
        {
            o.Key.AddRange(Key); o.Actor.AddRange(Actor); o.Act.AddRange(Act); o.Nnz.AddRange(Nnz); o.Lp.AddRange(Lp);
            o.V.AddRange(V); o.Val.AddRange(Val); o.Col.AddRange(Col); o.Mask.AddRange(Mask);
        }
    }

    sealed class Behind { public readonly Rows Rows = new(); public Task Writing; public System.IO.MemoryMappedFiles.MemoryMappedFile Map; public string Name; public long Cap; }
    static readonly Behind[] behindSets = [new(), new()]; static int behindTurn;

    /// <summary>A batch in flight: its frames, rows per net, GPU buffers and the event that marks it done.</summary>
    sealed class Slot(HubBatch hb)
    {
        public readonly HubBatch Hb = hb; public readonly IntPtr Ev = hb.Cpu ? IntPtr.Zero : Cuda.Event();
        // timing events of a sampled batch (every 16th): before the upload, after it, after the download
        public readonly IntPtr T0 = hb.Cpu ? IntPtr.Zero : Cuda.TimedEvent(), T1 = hb.Cpu ? IntPtr.Zero : Cuda.TimedEvent(), T2 = hb.Cpu ? IntPtr.Zero : Cuda.TimedEvent(); public bool Timed;
        public readonly List<(W w, Frame f, Exception e)> Batch = new(); public readonly List<int> FBase = new();
        public List<(int fi, int r)>[] RowsOf; public int[] NetOff; public int NLearn; public readonly List<Rows> Dst = new();
        public void Reset(int nn)
        {
            if (RowsOf?.Length != nn) { RowsOf = Enumerable.Range(0, nn).Select(_ => new List<(int, int)>()).ToArray(); NetOff = new int[nn]; }
        }
    }

    static int NF, NA;
    static bool cpu;   // the networks run on the CPU (CpuMlp), not on an NVIDIA GPU
    static readonly ConcurrentQueue<string> workerProfiles = new();
    static readonly List<W> idle = new(), idleEng = new();
    static string exe;
    static System.IO.MemoryMappedFiles.MemoryMappedFile rowsMap; static long rowsMapCap; static string rowsMapName; static int rowsMapGen;

    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        var output = Console.Out; Console.SetOut(Console.Error);
        return Run(opts, repoRoot, Console.In, output);
    }

    /// <summary>The hub on requests from input and replies to output: the process's stdin and stdout, or, inside the
    /// trainer's process (InProc), pipes from python/hub.py.</summary>
    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot, TextReader input, TextWriter output)
    {
        exe = InProc.Exe;
        var stdout = replies = output;
        string backend = opts.GetValueOrDefault("backend", Environment.GetEnvironmentVariable("YOMI_HUB_BACKEND") is { Length: > 0 } be ? be : "auto");
        if (backend is not ("auto" or "cpu" or "cuda")) throw new ArgumentException("backend " + backend + ": auto, cuda or cpu");
        cpu = backend == "cpu" || (backend == "auto" && OperatingSystem.IsMacOS());
        IntPtr stream = IntPtr.Zero, blas = IntPtr.Zero;
        if (!cpu) { Cuda.Load(opts.GetValueOrDefault("cuda", Cuda.DefaultDir(repoRoot))); stream = Cuda.Stream(); blas = Cuda.Blas(stream); }
        // the NVRTC target: --arch, YOMI_CUDA_ARCH, else from the device (compute_120 on an RTX 50xx, compute_75 on a GTX 16xx)
        string arch = opts.GetValueOrDefault("arch", Environment.GetEnvironmentVariable("YOMI_CUDA_ARCH") ?? "auto");
        if (arch == "auto" && !cpu) arch = Cuda.DeviceArch();
        Log(cpu ? $"networks on the CPU ({CpuBlas.Name})" : $"GPU target {arch}");
        var nets = new Dictionary<string, (string token, HubNet net)>();
        { var w = Spawn(); NF = w.nf; NA = w.na; idle.Add(w.w); }   // learn the encoder's sizes
        EngineLib.Load(repoRoot);
        StartListener(repoRoot);
        Slot NewSlot() => new(cpu ? new HubBatch(NA) : new HubBatch(NA, stream, arch));
        var slots = new[] { NewSlot(), NewSlot() };
        stdout.WriteLine(JsonSerializer.Serialize(new { ready = true, features = NF, actions = NA })); stdout.Flush();
        string line;
        while ((line = input.ReadLine()) != null)
        {
            using var doc = JsonDocument.Parse(line); var c = doc.RootElement;
            string cmd = c.GetProperty("cmd").GetString();
            if (cmd == "quit") break;
            object reply;
            try
            {
                if (cmd == "forward") reply = Forward(c, stream, blas, arch);
                else if (cmd == "play") reply = Play(c, nets, slots, stream, blas, arch);
                else reply = new { error = "unknown command " + cmd };
            }
            catch (Exception e) { reply = new { error = e.ToString() }; }
            stdout.WriteLine(JsonSerializer.Serialize(reply)); stdout.Flush();
        }
        EngineCheck.End();
        foreach (var w in idle) { try { w.In.Close(); w.P.WaitForExit(10000); } catch { } }
        lock (remoteIdle) foreach (var w in remoteIdle) { try { w.Tcp.Close(); } catch { } }
        return 0;
    }

    // ---- remote workers (remote-workers on another PC; see RemoteWorkers and docs/remote-workers.md)
    static readonly List<W> remoteIdle = new();   // connected and between calls (lock it)
    static int remoteRefused;

    static TextWriter replies;   // stdout, which carries only replies (and rows, with rows_pipe)
    static void Log(string s) => Console.Error.WriteLine($"{DateTime.Now:yyyy-MM-dd HH:mm:ss} selfplay-hub: {s}");

    /// <summary>With YOMI_HUB_LISTEN=host:port (e.g. 0.0.0.0:7788), accepts remote workers; YOMI_HUB_TOKEN is their
    /// password (required unless the address is a loopback one). Without them, data/remote-workers.txt (LISTEN=... and
    /// TOKEN=... lines) sets both, so a running league's next stage picks remote workers up. A hub that cannot listen
    /// (bad setting, or the port taken by another hub) plays on with its own workers. Workers that join during a call
    /// play from the next. WORKERS=off (or YOMI_HUB_WORKERS=off) makes the hub serve only: it answers the HTTP
    /// downloads and /report (HubHttp) but refuses every worker and GPU host with a reason that starts "serve-only",
    /// which makes remote-workers exit with code 5 so the launcher waits long before asking again.</summary>
    static void StartListener(string repoRoot)
    {
        try { Listen(repoRoot); }
        catch (Exception e) { Log($"not listening for remote workers: {e.GetType().Name}: {e.Message}"); }
    }

    static void Listen(string repoRoot)
    {
        var listen = Environment.GetEnvironmentVariable("YOMI_HUB_LISTEN");
        string token = Environment.GetEnvironmentVariable("YOMI_HUB_TOKEN") ?? "";
        string workers = Environment.GetEnvironmentVariable("YOMI_HUB_WORKERS") ?? "";
        var cfg = Path.Combine(repoRoot, "data", "remote-workers.txt");
        if (string.IsNullOrEmpty(listen) && File.Exists(cfg))
            foreach (var line in File.ReadAllLines(cfg))
            {
                int eq = line.IndexOf('='); if (eq <= 0 || line.TrimStart().StartsWith('#')) continue;
                string key = line[..eq].Trim().ToUpperInvariant(), val = line[(eq + 1)..].Trim();
                if (key == "LISTEN") listen = val; else if (key == "TOKEN" && token == "") token = val;
                else if (key == "WORKERS" && workers == "") workers = val;
            }
        if (string.IsNullOrEmpty(listen) || listen == "off") return;
        int colon = listen.LastIndexOf(':');
        var addr = colon > 0 ? System.Net.IPAddress.Parse(listen[..colon].Trim('[', ']')) : System.Net.IPAddress.Any;
        int port = int.Parse(colon >= 0 ? listen[(colon + 1)..] : listen);
        if (token == "" && !System.Net.IPAddress.IsLoopback(addr))
        {
            Log($"not listening on {listen}: set a token (YOMI_HUB_TOKEN or TOKEN= in {cfg}) to listen beyond this PC");
            return;
        }
        string reason = null;
        bool serveOnly = workers.Trim().ToLowerInvariant() is "off" or "0" or "no" or "false";
        if (serveOnly) reason = RemoteWorkers.ServeOnly + ": this hub serves downloads and reports only and takes no remote workers or GPU hosts (WORKERS=off)";
        else if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("YOMI_BELIEF"))) reason = "the hub's workers use YOMI_BELIEF (a local file)";
        var id = RemoteWorkers.BuildId(repoRoot);
        var env = string.Concat(RemoteWorkers.WorkerEnv.Select(v => Environment.GetEnvironmentVariable(v) is string x ? $"{v}={x}\n" : ""));
        var l = new System.Net.Sockets.TcpListener(addr, port);
        l.Start();
        Log(serveOnly ? $"serving downloads and reports only (WORKERS=off) on {addr}:{port}, build {Convert.ToHexString(id)[..16]}"
                      : $"listening for remote workers on {addr}:{port}, build {Convert.ToHexString(id)[..16]}");
        new Thread(() =>
        {
            while (true)
            {
                System.Net.Sockets.TcpClient c;
                try { c = l.AcceptTcpClient(); } catch (Exception e) { Log("listener stopped: " + e.Message); return; }
                new Thread(() => Join(c, id, token, env, reason, repoRoot)) { IsBackground = true }.Start();
            }
        }) { IsBackground = true }.Start();
    }

    static void Join(System.Net.Sockets.TcpClient c, byte[] id, string token, string env, string reason, string repoRoot)
    {
        string who = c.Client.RemoteEndPoint?.ToString() ?? "?";
        try
        {
            c.NoDelay = true;
            c.Client.SetSocketOption(System.Net.Sockets.SocketOptionLevel.Socket, System.Net.Sockets.SocketOptionName.KeepAlive, true);
            var ns = c.GetStream(); ns.ReadTimeout = 15_000; ns.WriteTimeout = 15_000;
            var br = new BinaryReader(ns); var bw = new BinaryWriter(ns);
            var first = br.ReadBytes(4);
            if (first.Length == 4 && (first.AsSpan().SequenceEqual("GET "u8) || first.AsSpan().SequenceEqual("POST"u8)))
            {   // the laptop's launcher (docs/remote-workers.md): this build's id, its worker zip, the launcher, reports
                HubHttp.Serve(c, ns, who, id, token, repoRoot, Log, first[0] == (byte)'P');
                return;
            }
            if (first.Length < 4) throw new EndOfStreamException();
            int magic = BitConverter.ToInt32(first);
            if (magic != RemoteWorkers.Magic) throw new InvalidDataException($"not a remote worker (magic {magic:X})");
            int ver = br.ReadInt32(); var theirs = br.ReadBytes(32); int flags = br.ReadInt32();
            string tok = RemoteWorkers.ReadString(br, 4096), name = RemoteWorkers.ReadString(br, 256);
            int slots = (flags & RemoteWorkers.FlagGpuHost) != 0 ? br.ReadInt32() : 0;
            if (slots < 0 || slots > 256) throw new InvalidDataException($"{slots} host slots");
            who = $"{name} ({who})";
            string no = reason;
            if (no == null && ver != RemoteWorkers.Version) no = $"protocol version {ver}, the hub speaks {RemoteWorkers.Version}";
            if (no == null && !theirs.AsSpan().SequenceEqual(id))
                no = $"different build: worker {Convert.ToHexString(theirs)[..16]}, hub {Convert.ToHexString(id)[..16]} (copy the hub's build to that PC)";
            if (no == null && !System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(TokenHash(tok), TokenHash(token)))
                no = "wrong token";
            if (no != null)
            {
                bw.Write(1); RemoteWorkers.WriteString(bw, no); bw.Flush();
                // a refused remote retries every minute: log the first refusals, then every 100th
                int k = Interlocked.Increment(ref remoteRefused);
                if (k <= 20 || k % 100 == 0) Log($"refused remote worker {who}: {no}");
                c.Close(); return;
            }
            if (slots > 0)
            {
                // a GPU host's own hub reads these from its environment (a worker gets them as arguments)
                string henv = env + string.Concat(new[] { "YOMI_MAX_MOVES", "YOMI_TRACE_AT" }.Select(v => Environment.GetEnvironmentVariable(v) is string x ? $"{v}={x}\n" : ""));
                bw.Write(0); RemoteWorkers.WriteString(bw, henv); bw.Flush();
                JoinHost(c, ns, name, who, slots);
                return;
            }
            bw.Write(0); RemoteWorkers.WriteString(bw, env); bw.Flush();
            Stream from = (flags & 1) != 0 ? new System.IO.Compression.DeflateStream(ns, System.IO.Compression.CompressionMode.Decompress) : ns;
            var w = new W { Remote = true, Name = name, Tcp = c, In = ns, Out = new BufferedStream(from, 1 << 20) };
            ns.ReadTimeout = 300_000;   // the worker starts first (engine, encoder, JIT): slow on a small laptop
            var h = ReadInts(w.Out, 3);
            if (h[0] != 0x59324E56 || h[1] != NF || h[2] != NA)
                throw new InvalidDataException($"worker header {h[0]:X} {h[1]} features {h[2]} actions, the hub has {NF} and {NA}");
            ReadFrame(w.Out);   // the empty first batch
            ns.ReadTimeout = Timeout.Infinite; ns.WriteTimeout = 60_000;
            int count;
            lock (remoteIdle) { remoteIdle.Add(w); count = remoteIdle.Count; }
            Log($"remote worker {who} joined ({count} waiting for the next call)");
        }
        catch (Exception e)
        {
            Log($"remote worker {who} not added: {e.GetType().Name}: {e.Message}");
            try { c.Close(); } catch { }
        }
        static byte[] TokenHash(string s) => System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(s));
    }

    static object Forward(JsonElement c, IntPtr stream, IntPtr blas, string arch)
    {
        var sd = GpuMlp.Widen(GpuMlp.ReadWeights(c.GetProperty("weights").GetString()), NF);
        using var r = new BinaryReader(File.OpenRead(c.GetProperty("input").GetString()));
        int n = r.ReadInt32(), nf = r.ReadInt32();
        var rowptr = new int[n + 1]; for (int i = 0; i <= n; i++) rowptr[i] = r.ReadInt32();
        var col = new int[rowptr[n]]; for (int i = 0; i < col.Length; i++) col[i] = r.ReadInt32();
        var val = new float[rowptr[n]]; for (int i = 0; i < val.Length; i++) val[i] = r.ReadSingle();
        using var net = NewNet(sd, n, stream, blas, arch);
        var o = net.Forward(n, rowptr, col, val);
        var sw = Stopwatch.StartNew(); for (int i = 0; i < 20; i++) net.Forward(n, rowptr, col, val);
        using var f = File.Create(c.GetProperty("out").GetString());
        f.Write(new ReadOnlySpan<byte>(o, n * (net.Actions + 1) * 4));
        return new { rows = n, ms_per_forward = sw.Elapsed.TotalMilliseconds / 20 };
    }

    // ---- workers (selfplay-serve --persistent)
    static (W w, int nf, int na) Spawn(bool quiet = false)
    {
        var psi = new ProcessStartInfo(exe, "selfplay-serve --persistent --games 0")
        { RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
        // The hub's workers live a whole stage (around 100+ plays), so tiered compilation with dynamic PGO pays for its
        // slow first plays (about 35 CPU-s per worker set) with code about 5-8% faster after; YOMI_WORKER_PGO=0 turns
        // it off (the csproj's no-tiering default, chosen for one-iteration workers, still applies everywhere else).
        if (Environment.GetEnvironmentVariable("YOMI_WORKER_PGO") != "0" && Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") == null)
            psi.Environment["DOTNET_TieredCompilation"] = "1";
        var p = Process.Start(psi);
        p.ErrorDataReceived += (_, e) =>
        {
            if (e.Data != null && e.Data.StartsWith("profile:")) workerProfiles.Enqueue(e.Data);
            else if (e.Data != null && !quiet && (e.Data.StartsWith("trace ") || e.Data.StartsWith("capped "))) Console.Error.WriteLine(e.Data);   // YOMI_TRACE_AT, games at the move cap
        };
        p.BeginErrorReadLine();
        var w = new W { P = p, In = p.StandardInput.BaseStream, Out = new BufferedStream(p.StandardOutput.BaseStream, 1 << 20) };
        var h = ReadInts(w.Out, 3);
        if (h[0] != 0x59324E56) throw new InvalidDataException("worker header " + h[0].ToString("X"));
        NF = h[1]; NA = h[2];
        ReadFrame(w.Out);   // the empty first batch
        return (w, h[1], h[2]);
    }

    static void ReadExact(Stream s, Span<byte> b) => s.ReadExactly(b);

    static int[] ReadInts(Stream s, int n)
    {
        var a = new int[n]; ReadExact(s, MemoryMarshal.AsBytes(a.AsSpan())); return a;
    }

    static Frame ReadFrame(Stream s)
    {
        var h = ReadInts(s, 3);
        var f = new Frame { N = Math.Max(0, h[0]), NRes = h[1], Done = h[0] < 0 };
        if (f.N > 1 << 16 || f.NRes < 0 || f.NRes > 1 << 16) throw new InvalidDataException($"frame of {h[0]} rows, {h[1]} results");
        if (h[2] != 0) throw new InvalidDataException("search frames are not supported by the hub");
        f.Meta = ReadInts(s, 3 * f.N); f.Nnz = ReadInts(s, f.N);
        f.Off = new int[f.N + 1];
        for (int i = 0; i < f.N; i++) { if (f.Nnz[i] < 0) throw new InvalidDataException("negative row length"); f.Off[i + 1] = f.Off[i] + f.Nnz[i]; }
        int tot = f.Off[f.N];
        if (tot < 0 || tot > f.N * Math.Max(NF, 1)) throw new InvalidDataException($"frame with {tot} features in {f.N} rows");
        f.Col = new ushort[tot]; ReadExact(s, MemoryMarshal.AsBytes(f.Col.AsSpan()));
        f.Val = new float[tot]; ReadExact(s, MemoryMarshal.AsBytes(f.Val.AsSpan()));
        f.Mask = new byte[f.N * NA]; ReadExact(s, f.Mask);
        f.Res = ReadInts(s, 8 * f.NRes);
        return f;
    }

    static void StartJob(W w, string args)
    {
        var b = System.Text.Encoding.UTF8.GetBytes(args);
        w.In.Write(BitConverter.GetBytes(b.Length)); w.In.Write(b); w.In.Flush();
    }

    static void Send(W w, ReadOnlySpan<int> actions)
    {
        int n = actions.Length;
        var buf = new byte[8 + 4 * n];
        BitConverter.TryWriteBytes(buf.AsSpan(0, 4), n);
        MemoryMarshal.AsBytes(actions).CopyTo(buf.AsSpan(4));
        BitConverter.TryWriteBytes(buf.AsSpan(4 + 4 * n, 4), 0);   // no search values
        w.In.Write(buf); w.In.Flush();
    }

    static HubNet NewNet(Dictionary<string, (int[] shape, float[] data)> sd, int maxRows, IntPtr stream, IntPtr blas, string arch) =>
        cpu ? new CpuMlp(sd, maxRows) : new GpuMlp(sd, maxRows, stream, blas, arch);

    static HubNet Net(Dictionary<string, (string token, HubNet net)> nets, string key, JsonElement spec, int maxRows,
                      IntPtr stream, IntPtr blas, string arch)
    {
        string path = spec[0].GetString(), token = spec[1].GetString();
        if (path.StartsWith("ens:"))   // an ensemble (2026-12-17): "ens:<weights file>|<weights file>|...", the members' logits averaged at every decision
        {
            if (nets.TryGetValue(key, out var old) && old.token == token && old.net.MaxRows >= maxRows) return old.net;
            if (old.net != null) { DropGraphs(old.net); old.net.Dispose(); }
            var files = path.Substring(4).Split('|');
            var first = NewNet(GpuMlp.Widen(GpuMlp.ReadWeights(files[0]), NF), maxRows, stream, blas, arch);
            first.Extra = files.Skip(1).Select(f => NewNet(GpuMlp.Widen(GpuMlp.ReadWeights(f), NF), maxRows, stream, blas, arch)).ToList();
            nets[key] = (token, first);
            return first;
        }
        bool have = nets.TryGetValue(key, out var e) && e.net.MaxRows >= maxRows && e.net.Extra == null;
        if (have && e.token == token) return e.net;
        var sd = GpuMlp.Prepare(path, NF);
        if (have && e.net.TryLoad(sd)) { nets[key] = (token, e.net); return e.net; }   // same buffers: its graphs still hold
        if (e.net != null) { DropGraphs(e.net); e.net.Dispose(); }
        var net = NewNet(sd, maxRows, stream, blas, arch); net.Shape = GpuMlp.ShapeOf(sd);
        nets[key] = (token, net);
        return net;
    }

    /// <summary>The nets of a call, in keys' order (2026-12-27, speed). A stage draws about 11 opponents a call out of dozens, so most are not loaded; read one after another, into new buffers and with their
    /// graphs recorded again, they held every game worker up for 0.25 s an iteration. Here the files are read side by side, and a new net takes over the buffers and graphs of a loaded one
    /// that this call does not use and that has the same shape, if it can the one last used at the same place (a graph holds its place's row list).</summary>
    static HubNet[] LoadNets(Dictionary<string, (string token, HubNet net)> nets, List<string> keys, JsonElement specs, int[] maxRows, IntPtr stream, IntPtr blas, string arch)
    {
        string Path(int i) => specs.GetProperty(keys[i])[0].GetString(); string Token(int i) => specs.GetProperty(keys[i])[1].GetString();
        bool Ready(int i) => nets.TryGetValue(keys[i], out var e) && e.token == Token(i) && e.net.MaxRows >= maxRows[i];
        var r = new HubNet[keys.Count];
        var load = Enumerable.Range(0, keys.Count).Where(i => !Path(i).StartsWith("ens:") && !Ready(i)).ToList();
        var paths = load.Select(Path).ToArray(); var sds = new Dictionary<string, (int[] shape, float[] data)>[load.Count];
        // Where the time goes, printed if a load takes over a second (2026-12-27: some took 5 to 11 s) or for every load with YOMI_HUB_LOADLOG=1.
        Stopwatch whole = Stopwatch.StartNew(), clock = Stopwatch.StartNew(); var part = new double[4]; double At() { double t = clock.Elapsed.TotalSeconds; clock.Restart(); return t; }
        var pause = GC.GetTotalPauseDuration(); int full = GC.CollectionCount(2); long waited = Cuda.AloneMs; TimeSpan cpu0; using (var me = Process.GetCurrentProcess()) cpu0 = me.TotalProcessorTime;
        bool pooled = !cpu && Environment.GetEnvironmentVariable("YOMI_HUB_POOL") != "0";   // nets on the CPU keep the arrays
        var slowest = new double[load.Count];
        SideBySide.Run(load.Count, j => { long t = Stopwatch.GetTimestamp(); sds[j] = GpuMlp.Prepare(paths[j], NF, pooled); slowest[j] = Stopwatch.GetElapsedTime(t).TotalSeconds; });
        part[0] = At();
        var used = keys.ToHashSet(); int room = Math.Max(KeepNets(), keys.Count);
        for (int j = 0; j < load.Count; j++)
        {
            int i = load[j]; string key = keys[i], shape = GpuMlp.ShapeOf(sds[j]);
            bool Fits(HubNet n) => n.Extra == null && n.MaxRows >= maxRows[i] && n.Shape == shape;
            HubNet net = null;
            if (nets.Remove(key, out var own))   // the learner with new weights
            {
                At(); if (Fits(own.net) && own.net.TryLoad(sds[j])) { net = own.net; part[1] += At(); } else { DropGraphs(own.net); own.net.Dispose(); part[3] += At(); }
            }
            var free = nets.Where(e => !used.Contains(e.Key)).OrderBy(e => netUsed.GetValueOrDefault(e.Key)).ToList();
            var take = net != null ? null : free.Where(e => Fits(e.Value.net)).OrderBy(e => e.Value.net.Place == i ? 0 : 1).Select(e => e.Key).FirstOrDefault();   // stable: then the least recently used
            if (take != null)
            {
                net = nets[take].net; nets.Remove(take); netUsed.Remove(take);
                At(); bool fits = net.TryLoad(sds[j]); part[1] += At();
                if (!fits) { DropGraphs(net); net.Dispose(); net = null; part[3] += At(); }
            }
            if (net == null)
            {
                At();
                if (take == null && nets.Count >= room && free.Count > 0)   // no room for one more: the least recently used goes first, so the GPU never holds more than before
                { string old = free[0].Key; DropGraphs(nets[old].net); nets[old].net.Dispose(); nets.Remove(old); netUsed.Remove(old); part[3] += At(); }
                net = NewNet(sds[j], maxRows[i], stream, blas, arch); net.Shape = shape; part[2] += At();
            }
            nets[key] = (Token(i), net); if (pooled) GpuMlp.Return(sds[j]); sds[j] = null;
        }
        for (int i = 0; i < keys.Count; i++) { r[i] = Net(nets, keys[i], specs.GetProperty(keys[i]), maxRows[i], stream, blas, arch); r[i].Place = i; }   // loaded above, but for the ensembles
        EvictNets(nets, keys);
        double all = whole.Elapsed.TotalSeconds;
        if (all > 1 || Environment.GetEnvironmentVariable("YOMI_HUB_LOADLOG") == "1")
        {
            using var me = Process.GetCurrentProcess(); var g = GC.GetGCMemoryInfo(GCKind.Any); int worst = load.Count > 0 ? Array.IndexOf(slowest, slowest.Max()) : -1;
            Console.Error.WriteLine(FormattableString.Invariant($"hub nets: {all:F3} s for {load.Count} loads: read {part[0]:F3} (slowest {(worst < 0 ? 0 : slowest[worst]):F3} {(worst < 0 ? "" : System.IO.Path.GetFileName(paths[worst]))}, waited for the helpers {SideBySide.Waited:F3}), into buffers {part[1]:F3}, new {part[2]:F3}, dropped {part[3]:F3}; process cpu {(me.TotalProcessorTime - cpu0).TotalSeconds:F2}, gc pauses {(GC.GetTotalPauseDuration() - pause).TotalSeconds:F3} with {GC.CollectionCount(2) - full} full, heap {g.HeapSizeBytes >> 20} MB, memory load {g.MemoryLoadBytes >> 20} of {g.HighMemoryLoadThresholdBytes >> 20} MB, waited for the recording lock {(Cuda.AloneMs - waited) / 1000.0:F3}, working set {me.WorkingSet64 >> 20} MB"));
        }
        return r;
    }

    // A league stage picks a few of dozens of past checkpoints each call, and every net kept stays on the GPU with its
    // recorded graphs (about 100 MB each): kept forever they grew the hub past 5 GB. Nets this call does not use go,
    // least recently used first, once more than YOMI_HUB_KEEP_NETS (default 8) are loaded; one picked again is
    // loaded again (the same weights, so the same games).
    static readonly Dictionary<string, long> netUsed = new();
    static long netClock;

    static void EvictNets(Dictionary<string, (string token, HubNet net)> nets, List<string> use)
    {
        foreach (var key in use) netUsed[key] = ++netClock;
        int keep = KeepNets();
        foreach (var key in nets.Keys.Where(key => !use.Contains(key)).OrderBy(key => netUsed.GetValueOrDefault(key))
                                     .Take(Math.Max(0, nets.Count - Math.Max(keep, use.Count))).ToList())
        {
            DropGraphs(nets[key].net); nets[key].net.Dispose(); nets.Remove(key); netUsed.Remove(key);
        }
    }

    // Recorded graphs: per net slot, net, padded row count, feature limit and greedy flag, one net's gather, layers,
    // head and sampling. They hold buffer addresses, so they go when a net or the batch buffers are replaced.
    static readonly Dictionary<(HubBatch hb, HubNet net, int ni, int rows, int limit, bool greedy, int lanes), IntPtr> graphs = new();   // lanes: a graph records its lane's cuBLAS workspace
    static readonly Dictionary<HubBatch, int> graphsGen = new();
    // the lanes (Play): their streams, cuBLAS handles (each with its own workspace), and the fork and join events
    static IntPtr[] laneStream = [], laneBlas = [], laneJoin = []; static IntPtr laneFork;
    static void EnsureLanes(int n)
    {
        if (laneFork == IntPtr.Zero) laneFork = Cuda.Event();
        while (laneStream.Length < n)
        {
            var s = Cuda.Stream();
            laneStream = [.. laneStream, s]; laneBlas = [.. laneBlas, Cuda.Blas(s)]; laneJoin = [.. laneJoin, Cuda.Event()];
        }
    }

    static void DropGraphs(HubNet net = null, HubBatch hb = null)
    {
        foreach (var k in graphs.Keys.Where(k => (net == null || k.net == net) && (hb == null || k.hb == hb)).ToList())
        { Cuda.GraphExecDestroy(graphs[k]); graphs.Remove(k); }
    }

    /// <summary>Rows a graph runs for n rows: multiples of 32 up to 256, then of 128 (at most max).</summary>
    static int Bucket(int n, int max) => Math.Min(max, n <= 256 ? (n + 31) / 32 * 32 : (n + 127) / 128 * 128);

    static void Append<T>(List<T> l, ReadOnlySpan<T> s)
    {
        int n = l.Count; CollectionsMarshal.SetCount(l, n + s.Length); s.CopyTo(CollectionsMarshal.AsSpan(l)[n..]);
    }

    /// <summary>A row's features, without those at or past limit (0: keep all).</summary>
    static void AppendFeatures(List<ushort> col, List<float> val, ReadOnlySpan<ushort> c, ReadOnlySpan<float> v, int limit)
    {
        if (limit <= 0 || limit > ushort.MaxValue) { Append(col, c); Append(val, v); return; }
        // One pass into room for the whole row, then trimmed: a search and two list appends per dropped column (rows
        // carry dozens past the limit) made this about a third of the hub thread's time.
        int n0 = col.Count, m = 0;
        CollectionsMarshal.SetCount(col, n0 + c.Length); CollectionsMarshal.SetCount(val, n0 + c.Length);
        var dc = CollectionsMarshal.AsSpan(col).Slice(n0, c.Length); var dv = CollectionsMarshal.AsSpan(val).Slice(n0, c.Length);
        for (int i = 0; i < c.Length; i++)
        {
            ushort ci = c[i];
            if (ci < limit) { dc[m] = ci; dv[m] = v[i]; m++; }
        }
        CollectionsMarshal.SetCount(col, n0 + m); CollectionsMarshal.SetCount(val, n0 + m);
    }

    static object Play(JsonElement c, Dictionary<string, (string token, HubNet net)> nets, Slot[] slots, IntPtr stream, IntPtr blas, string arch)
    {
        var t0 = Stopwatch.StartNew();
        // Datadog APM (YOMI_DDTRACE=1, DdTrace.cs): this call is a span under the Python caller's, each worker job one under it
        var dd = DdTrace.Enabled ? DdTrace.Start("hub.play", "play", c.TryGetProperty("dd", out var ddv) ? ddv : null) : null;
        var ddSpans = new List<DdTrace.Span>();
        int k = c.GetProperty("k").GetInt32();
        bool record = c.GetProperty("record").GetBoolean(), greedy = c.TryGetProperty("greedy", out var g) && g.GetBoolean();
        int limit = c.TryGetProperty("feature_limit", out var fl) ? fl.GetInt32() : 0;
        // the recorded rows keep features up to record_feature_limit (default: the learner's limit); e.g. 0 keeps the
        // oracle columns for a training-only critic while the learner plays without them
        int recLimit = c.TryGetProperty("record_feature_limit", out var rfl) ? rfl.GetInt32() : limit;
        ulong seed = (ulong)(c.TryGetProperty("seed", out var sd) ? sd.GetInt64() : 1), drawn = 0;
        double gatherFrac = c.TryGetProperty("gather_frac", out var gf) ? gf.GetDouble() : 0.5;
        double gatherMs = c.TryGetProperty("gather_ms", out var gm) ? gm.GetDouble() : 0.5;
        bool wprof = c.TryGetProperty("profile", out var pf) && pf.GetBoolean();
        workerProfiles.Clear();
        var specs = c.GetProperty("specs").EnumerateArray().ToList();
        int S = specs.Count;
        var lseat = specs.Select(s => s[4].GetInt32()).ToArray();
        var oppKey = specs.Select(s => s[5].ValueKind == JsonValueKind.Null ? null : s[5].GetString()).ToArray();
        // Remote workers connected now play in this call too (those joining during it, from the next).
        List<W> remotes;
        lock (remoteIdle) { remotes = remoteIdle.ToList(); remoteIdle.Clear(); }
        int maxRows = (S + remotes.Count(w => w.Host == null)) * k;   // a GPU host's slots send no rows here
        var netSpecs = c.GetProperty("nets");
        var netKeys = new List<string> { "learner" }; netKeys.AddRange(oppKey.Where(o => o != null).Distinct());
        // "models": keys of extra nets that answer rows a worker marks MainAgent.ModelBase + i instead of a seat (the look-ahead planner's stand-ins for an unknown opponent)
        var modelNet = new List<int>();
        if (c.TryGetProperty("models", out var mdl))
            foreach (var x in mdl.EnumerateArray()) { string key = x.GetString(); if (!netKeys.Contains(key)) netKeys.Add(key); modelNet.Add(netKeys.IndexOf(key)); }
        // "swap": {net, any, not, ranges}: the learner's rows that match are answered by another net (python/swap_test.py: which decisions does an exploiter win by?). A row matches when one of the
        // feature columns in any is set (no list: always), or none is with not, and every [column, low, high] of ranges holds its value (an absent column is 0).
        int swapNet = -1; bool swapNot = false; var swapAny = Array.Empty<int>(); var swapRanges = Array.Empty<(int col, float lo, float hi)>(); long swapRows = 0, learnerRows = 0;
        if (c.TryGetProperty("swap", out var sw_))
        {
            if (record) throw new ArgumentException("swap: not with recorded rows");
            string key = sw_.GetProperty("net").GetString(); if (!netKeys.Contains(key)) netKeys.Add(key); swapNet = netKeys.IndexOf(key);
            swapAny = sw_.GetProperty("any").EnumerateArray().Select(x => x.GetInt32()).ToArray(); swapNot = sw_.GetProperty("not").GetBoolean();
            swapRanges = sw_.GetProperty("ranges").EnumerateArray().Select(x => (x[0].GetInt32(), x[1].GetSingle(), x[2].GetSingle())).ToArray();
        }
        // "thin": {any, share, chars, gems, moves}: in the learner's rows with a feature column of any set, the moves listed for its character and gem (moves[character * gems + gem]) are taken
        // away with chance share, so the net plays them that much less often (python/thin_test.py: does a net overplay a kind of card?). A row with no other move keeps them.
        double thinShare = 0; int thinC = 0, thinG = 0; var thinAny = Array.Empty<int>(); int[][] thinMoves = null; long thinRows = 0; var thinRng = new Random((int)(seed % int.MaxValue));
        if (c.TryGetProperty("thin", out var th_))
        {
            if (record) throw new ArgumentException("thin: not with recorded rows");
            thinShare = th_.GetProperty("share").GetDouble(); thinC = th_.GetProperty("chars").GetInt32(); thinG = th_.GetProperty("gems").GetInt32();
            thinAny = th_.GetProperty("any").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            thinMoves = th_.GetProperty("moves").EnumerateArray().Select(x => x.EnumerateArray().Select(y => y.GetInt32()).ToArray()).ToArray();
            if (thinMoves.Length != thinC * thinG) throw new ArgumentException("thin: one list of moves for each character and gem");
        }
        void Thin(ReadOnlySpan<ushort> col, ReadOnlySpan<float> val, Span<byte> mask)
        {
            int ch = -1, gem = -1; bool hit = false;
            for (int i = 0; i < col.Length; i++)
            {
                if (val[i] == 0) continue;
                int x = col[i];
                if (x < thinC) ch = x; else if (x >= 2 * thinC && x < 2 * thinC + thinG) gem = x - 2 * thinC;
                hit = hit || Array.IndexOf(thinAny, x) >= 0;
            }
            if (!hit || ch < 0 || gem < 0 || thinRng.NextDouble() >= thinShare) return;
            var mv = thinMoves[ch * thinG + gem]; int legal = 0, gone = 0;
            foreach (byte b in mask) if (b != 0) legal++;
            foreach (int m in mv) if (mask[m] != 0) gone++;
            if (gone == 0 || gone == legal) return;
            foreach (int m in mv) mask[m] = 0;
            thinRows++;
        }
        bool Swapped(ReadOnlySpan<ushort> col, ReadOnlySpan<float> val)
        {
            if (swapAny.Length > 0)
            {
                bool hit = false; for (int i = 0; i < col.Length && !hit; i++) hit = val[i] != 0 && Array.IndexOf(swapAny, (int)col[i]) >= 0;
                if (hit == swapNot) return false;
            }
            foreach (var (cx, lo, hi) in swapRanges) { int i = col.IndexOf((ushort)cx); float v = i < 0 ? 0 : val[i]; if (v < lo || v > hi) return false; }
            return true;
        }
        // With the compact engine (SelfPlayHub.Engine.cs) every game of nets is in flight from the start, one job per spec (at most EngineK games at once), so a batch holds a decision of nearly every
        // game and there are far fewer batches. Games with a Hard AI seat are split into jobs of EngineHardJob, but at most 8. The rest goes to EngineProcs worker processes in small jobs. Each net gets room for the games it is in, not for the whole batch.
        bool engine = EngineLib.On;
        var specEng = specs.Select(sp => engine && !wprof && Inside(sp)).ToArray();
        static bool Inside(JsonElement sp)
        {
            string a = sp[0].GetString(), b = sp[1].GetString(); bool hard = a == "builtin" || b == "builtin" || (sp.GetArrayLength() > 7 && sp[6].GetDouble() > 0);
            return a is "net" or "builtin" && b is "net" or "builtin" && (a == "net" || b == "net") && (!hard || EngineHard);
        }
        bool specHard(int i) => specs[i][0].GetString() == "builtin" || specs[i][1].GetString() == "builtin";
        bool anyEng = specEng.Any(x => x);
        int specStep(int i) { int n = Math.Max(1, specs[i][2].GetInt32()); return specHard(i) ? Math.Min(n, Math.Max(EngineHardJob, (n + 7) / 8)) : n; }   // games in one job of the engine
        int specRows(int i) { int n = specs[i][2].GetInt32(), step = specStep(i); return specEng[i] ? (n + step - 1) / step * Math.Min(EngineK, step) : 0; }
        static int Room(int n) => (n + 511) / 512 * 512;
        if (anyEng) maxRows = Room(Enumerable.Range(0, S).Sum(specRows) + (EngineProcs + remotes.Count(w => w.Host == null)) * k);
        var netRows = netKeys.Select((key, i) => !anyEng || i == 0 || modelNet.Contains(i) || i == swapNet || remotes.Count > 0 ? maxRows
            : Math.Min(maxRows, Room(Enumerable.Range(0, S).Where(j => oppKey[j] == key).Sum(j => specEng[j] ? specRows(j) : EngineProcs * k)))).ToArray();
        HubNet[] mlp;
        if (Environment.GetEnvironmentVariable("YOMI_HUB_RECYCLE") != "0") mlp = LoadNets(nets, netKeys, netSpecs, netRows, stream, blas, arch);
        else
        {
            EvictNets(nets, netKeys);
            mlp = netKeys.Select((key, i) => Net(nets, key, netSpecs.GetProperty(key), netRows[i], stream, blas, arch)).ToArray();
        }
        long modelRows = 0;
        var specNet = oppKey.Select(o => o == null ? -1 : netKeys.IndexOf(o)).ToArray();
        double tNets = t0.Elapsed.TotalSeconds;

        // Workers: as many as specs, reused between calls. With "chunk" > 0 each spec's games are split into jobs of
        // that many games, and a worker that finishes a job takes the next one, so no worker idles while another still
        // has many games. A game is the same game wherever it is played (its setup and play follow from its seed), and
        // results and rows keep the spec and game index they have with one job per spec.
        int chunk = c.TryGetProperty("chunk", out var ch) ? ch.GetInt32() : 0;
        var jobs = new LinkedList<Job>();
        var allJobs = new List<Job>();
        {
            var per = new List<Queue<Job>>();
            for (int i = 0; i < S; i++)
            {
                int n = specs[i][2].GetInt32(), step = specEng[i] ? specStep(i) : anyEng ? EngineHardChunk : chunk > 0 ? chunk : Math.Max(1, n);
                var qi = new Queue<Job>();
                for (int o = 0; o < n; o += step) qi.Enqueue(new Job(i, o, Math.Min(step, n - o)));
                per.Add(qi);
            }
            // each spec's first job (one per worker), then the rest round-robin over specs
            foreach (var qi in per) if (qi.Count > 0) jobs.AddLast(qi.Dequeue());
            for (bool any = true; any;)
            {
                any = false;
                foreach (var qi in per) if (qi.Count > 0) { jobs.AddLast(qi.Dequeue()); any = true; }
            }
            allJobs.AddRange(jobs);
        }
        // A remote worker takes at most YOMI_REMOTE_CHUNK games of a job (default 32; the rest stays queued), so a slow
        // PC never holds a big piece at the end of a call.
        // YOMI_MAX_MOVES: moves before a game is cut off with no winner (the worker's default is 1000); YOMI_TRACE_AT=N: workers
        // print 40 moves of any game reaching N moves (to stderr)
        string extraArgs = (Environment.GetEnvironmentVariable("YOMI_MAX_MOVES") is string mm ? $" --max-moves {int.Parse(mm)}" : "") +
                           (Environment.GetEnvironmentVariable("YOMI_TRACE_AT") is string ta ? $" --trace-at {int.Parse(ta)}" : "") +
                           (Environment.GetEnvironmentVariable("YOMI_TURN_BUDGET") is string tb ? $" --turn-budget {int.Parse(tb)}" : "") +
                           (Environment.GetEnvironmentVariable("YOMI_NO_BACKOUT") == "1" ? " --no-backout 1" : "") +
                           // counterfactual branching at in-between decisions (Counterfactual.cs): YOMI_CF_OUT file prefix, YOMI_CF_P share, YOMI_CF_REPS repeats
                           (Environment.GetEnvironmentVariable("YOMI_CF_OUT") is string cfo ? $" --cf-out {cfo} --cf-p {Environment.GetEnvironmentVariable("YOMI_CF_P") ?? "0.03"} --cf-reps {Environment.GetEnvironmentVariable("YOMI_CF_REPS") ?? "6"}" + (Environment.GetEnvironmentVariable("YOMI_CF_DATA") is string cfd ? $" --cf-data {cfd}" : "") : "");
        int remoteChunk = int.TryParse(Environment.GetEnvironmentVariable("YOMI_REMOTE_CHUNK"), out var rcv) ? rcv : 32;
        // Which jobs the compact engine plays: a net in both seats, a normal start. Its workers and the processes each take their own kind.
        bool Fits(W w, Job j) => !anyEng || (w.Eng != null ? specEng[j.Spec] : w.Remote || !specEng[j.Spec]);
        int nEng = jobs.Count(j => specEng[j.Spec]), nW = anyEng ? nEng + Math.Min(EngineProcs, jobs.Count - nEng) : Math.Min(S, jobs.Count);
        while (idle.Count < nW - nEng) idle.Add(Spawn().w);
        while (idleEng.Count < nEng) idleEng.Add(new W { Eng = new() });
        var ws = new List<W>();
        var results = new List<int[]>();
        // rows_behind (2026-12-27, speed): the rows go to shared memory after the reply, on a thread of their own, while the next call plays. Two sets of rows and memory take turns, so the reader
        // has until the end of the next call. The memory's last 4 bytes say 1 when all is written, 2 if that failed.
        bool behind = record && OperatingSystem.IsWindows() && c.TryGetProperty("rows_behind", out var rb) && rb.GetBoolean();
        Behind turn = null;
        if (behind) { turn = behindSets[behindTurn ^= 1]; turn.Writing?.Wait(); turn.Rows.Clear(); }
        var rows = behind ? turn.Rows : new Rows();   // recorded learner rows
        int active = 0, abortingRemote = 0;
        int nRemote = 0, remoteGames = 0, backups = 0, backupWins = 0, remoteDropped = 0, aborted = 0;
        var parked = new List<W>();   // workers of this call with nothing to do (their readers wait on Go)
        var q = new BlockingCollection<(W w, Frame f, Exception e)>();

        Job Take(W w)   // the first queued job w can play, or null
        {
            bool remote = w.Remote; var node = jobs.First;
            while (node != null && !Fits(w, node.Value)) node = node.Next;
            if (node == null) return null;
            var j = node.Value; jobs.Remove(node);
            if (remote && remoteChunk > 0 && j.N > remoteChunk)
            {
                var rest = new Job(j.Spec, j.Off + remoteChunk, j.N - remoteChunk);
                var piece = new Job(j.Spec, j.Off, remoteChunk);
                allJobs.Remove(j); allJobs.Add(piece); allJobs.Add(rest); jobs.AddFirst(rest);
                j = piece;
            }
            return j;
        }
        // Starts a copy of job j on w; false if w is a remote worker that has gone (then it is dropped).
        bool Begin(W w, Job j, bool backup)
        {
            var a = new Att { J = j, W = w, Backup = backup, Buffered = w.Remote || backup, Start = Stopwatch.GetTimestamp() };
            if (a.Buffered) { a.Results = new(); a.Rows = new(); } else { a.Results = results; a.Rows = rows; }
            w.Spec = j.Spec; w.Off = j.Off; w.A = a; w.Abort = false;
            j.Live.Add(a);
            var sp = specs[j.Spec];
            if (w.Host != null)
            {
                if (w.Host.Dead) { Drop(w, "host connection lost"); return false; }
                HostJob(w, j, sp);
                if (backup) backups++;
                return true;
            }
            try
            {
                string args = $"--k {(w.Eng != null ? EngineK : k)} --games {j.N} --seed {sp[3].GetInt32() + j.Off} --schedule balanced --schedule-base 1 " +
                            $"--agent0 {sp[0].GetString()} --agent1 {sp[1].GetString()} --search0 0 --search1 0" + (wprof ? " --profile" : "") + extraArgs +
                            (sp.GetArrayLength() > 7 && sp[6].GetDouble() > 0 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $" --aug-frac {sp[6].GetDouble()} --aug-turns {sp[7].GetInt32()}") : "") +
                            ForceArgs(sp);
                if (w.Eng != null) w.Eng.Start(args); else StartJob(w, args);
            }
            catch (Exception e) when (w.Remote) { Drop(w, "send failed: " + e.Message); return false; }
            if (backup) backups++;
            return true;
        }
        // A job for a GPU host's slot: the nets it needs (sent once per connection, by content hash), then the job.
        var netHash = new Dictionary<string, string>();
        string HashOf(string key)
        {
            if (!netHash.TryGetValue(key, out var h))
                netHash[key] = h = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(netSpecs.GetProperty(key)[0].GetString())));
            return h;
        }
        // Optional 9th element of a spec (2026-12-15): "--c1 5 --g1 2" fixes the character and gem of a seat for the whole job (the engine's own c0/g0/c1/g1 options),
        // so a job can be "the opponent plays character 5". Only those four options with a number each are accepted; anything else is ignored.
        static string ForceArgs(JsonElement sp)
        {
            if (sp.GetArrayLength() <= 8 || sp[8].ValueKind != JsonValueKind.String) return "";
            var f = sp[8].GetString() ?? "";
            return System.Text.RegularExpressions.Regex.IsMatch(f, @"^(--[cg][01] \d{1,3})( --[cg][01] \d{1,3}){0,3}$") ? " " + f : "";
        }
        void HostJob(W w, Job j, JsonElement sp)
        {
            string learner = HashOf("learner"), opp = oppKey[j.Spec] == null ? null : HashOf(oppKey[j.Spec]);
            w.Host.SendNet(learner, netSpecs.GetProperty("learner")[0].GetString());
            if (opp != null) w.Host.SendNet(opp, netSpecs.GetProperty(oppKey[j.Spec])[0].GetString());
            w.Seq++;
            var msg = new
            {
                slot = w.HostSlot, seq = w.Seq, agent0 = sp[0].GetString(), agent1 = sp[1].GetString(), games = j.N,
                game_seed = sp[3].GetInt32() + j.Off, lseat = lseat[j.Spec], learner, opp, k, record, feature_limit = limit,
                record_feature_limit = recLimit, greedy, seed = (long)(seed * 1_000_003UL + (ulong)j.Spec * 7919UL + (ulong)j.Off),
                gather_frac = gatherFrac, gather_ms = gatherMs, force = ForceArgs(sp).Trim(),
            };
            w.Host.Send(HostConn.Job, JsonSerializer.SerializeToUtf8Bytes(msg));
        }
        // A remote worker that failed: its copy is dropped and, if no other copy is running, the job goes back to the
        // front of the queue. The call never fails because of a remote worker.
        void Drop(W w, string why)
        {
            if (w.Dead) return;
            w.Dead = true; remoteDropped++;
            Log($"remote worker {w.Name} dropped: {why}");
            try { w.Tcp.Close(); } catch { }
            if (parked.Remove(w)) { }
            else { active--; if (w.Abort) abortingRemote--; }
            var a = w.A; w.A = null; w.Abort = false;
            if (a != null)
            {
                a.J.Live.Remove(a);
                if (!a.J.Done && a.J.Live.Count == 0) jobs.AddFirst(a.J);
            }
            Rebalance();
        }
        void SendAbort(W w)
        {
            if (w.Host != null) return;   // a GPU host's job cannot be stopped: its result is dropped when it comes
            if (w.Eng != null) { w.Eng.Abort(); return; }
            try { w.In.Write(BitConverter.GetBytes(-1)); w.In.Flush(); }
            catch (Exception e) when (w.Remote) { Drop(w, "send failed: " + e.Message); }
        }
        // The oldest running remote copy with no backup yet.
        Job BackupCandidate(W w = null)
        {
            Job best = null; long t = long.MaxValue;
            foreach (var j in allJobs)
                if (!j.Done && (w == null || Fits(w, j)) && j.Live.Count == 1 && j.Live[0].W.Remote && !j.Live[0].W.Abort && j.Live[0].Start < t) { best = j; t = j.Live[0].Start; }
            return best;
        }
        // Gives w (between jobs, its reader waiting on Go or parked) its next job: a queued one, else for a local worker
        // a backup copy of a remote job, else it parks.
        void Assign(W w, bool wasParked)
        {
            while (!w.Dead)
            {
                Job j = jobs.Count > 0 ? Take(w) : null; if (j == null && !w.Remote && nRemote > 0) j = BackupCandidate(w);
                if (j == null) break;
                if (!Begin(w, j, j.Live.Count > 0)) return;
                if (wasParked) { parked.Remove(w); active++; }
                if (w.HasReader) w.Go.Set(); else Reader(w);
                return;
            }
            if (!wasParked && !w.Dead) { parked.Add(w); active--; }
        }
        // Parked local workers take queued jobs (one a remote worker dropped) or back up remote ones.
        void Rebalance()
        {
            foreach (var w in parked.Where(w => !w.Remote).ToList())
            {
                if (!parked.Contains(w)) continue;
                if (jobs.Count == 0 && BackupCandidate() == null) break;
                Assign(w, true);
            }
        }
        // The end of w's current copy (its final frame, or the end it was asked for): the first copy to finish a job
        // counts, any other copy of it is abandoned; then w takes its next job.
        void JobEnd(W w)
        {
            var a = w.A; w.A = null;
            if (w.Abort) { w.Abort = false; aborted++; if (w.Remote) abortingRemote--; }
            else if (!a.J.Done)
            {
                a.J.Done = true;
                if (dd != null)
                {
                    var sp = specs[a.J.Spec];
                    var js = dd.Child("hub.job", $"{sp[0].GetString()} vs {sp[1].GetString()}"); js.Start = DdTrace.Ns(a.Start); js.Finish();
                    js.Meta["remote"] = w.Remote ? "true" : "false"; js.Meta["backup"] = a.Backup ? "true" : "false";
                    js.Metrics["games"] = a.J.N; js.Metrics["spec"] = a.J.Spec;
                    ddSpans.Add(js);
                }
                if (a.Buffered) { results.AddRange(a.Results); a.Rows.AddTo(rows); }
                if (w.Remote) remoteGames += a.J.N;
                if (a.Backup) backupWins++;
                foreach (var o in a.J.Live)
                    if (o != a && !o.W.Abort) { o.W.Abort = true; if (o.W.Remote) abortingRemote++; }
            }
            a.J.Live.Remove(a);
            Assign(w, false);
            Rebalance();
        }
        // Frames and errors that are not for the GPU: a remote worker's failure, the frames of an abandoned copy.
        bool Handled((W w, Frame f, Exception e) x)
        {
            var w = x.w;
            if (w.Dead) return true;
            if (x.e != null)
            {
                if (!w.Remote) return false;   // a local worker's failure fails the call, as before
                Drop(w, x.e.GetType().Name + ": " + x.e.Message); return true;
            }
            if (!w.Abort) return false;
            if (x.f.Done) JobEnd(w); else SendAbort(w);
            return true;
        }
        bool TryNext(out (W w, Frame f, Exception e) x, TimeSpan wait)
        {
            while (q.TryTake(out x, wait)) if (!Handled(x)) return true;
            return false;
        }
        void Reader(W w)
        {
            int my = ++w.Gen; w.HasReader = true;
            new Thread(() => ReadLoop(w, my)) { IsBackground = true }.Start();
        }
        void ReadLoop(W w, int my)
        {
            if (w.Eng != null) KeepToWorkerCores();
            try
            {
                while (true)
                {
                    var f = w.Host != null ? HostFrame(w) : w.Eng != null ? w.Eng.Next() : ReadFrame(w.Out);
                    bool drain;
                    lock (w) { drain = w.Draining; if (!drain) q.Add((w, f, null)); }
                    if (drain) { DrainItem(w, f, null, true); if (f.Done) return; continue; }
                    if (f.Done) { w.Go.WaitOne(); if (w.Stop || w.Gen != my) return; }
                }
            }
            catch (Exception e)
            {
                bool drain;
                lock (w) { drain = w.Draining; if (!drain) q.Add((w, null, e)); }
                if (drain) DrainItem(w, null, e, true);
            }
        }

        for (int i = 0; i < nW; i++)
        {
            // engine jobs first: each of its workers has one of its own
            var from = i < nEng ? idleEng : idle; var w = from[^1]; var j = Take(w); from.RemoveAt(from.Count - 1); w.Stop = false; w.HasReader = false;
            ws.Add(w); Begin(w, j, false); active++;
        }
        foreach (var w in remotes)
        {
            w.Stop = false; w.Draining = false; w.A = null; w.Abort = false; w.HasReader = false;
            ws.Add(w); nRemote++;
            if (jobs.Count == 0) { parked.Add(w); continue; }
            active++; Begin(w, Take(w), false);   // a send that fails drops it (and counts it out again)
        }
        var localWs = ws.Where(w => !w.Remote).ToList();
        TimeSpan Cpu() { var t = TimeSpan.Zero; foreach (var w in localWs) if (w.P != null) { w.P.Refresh(); t += w.P.TotalProcessorTime; } return t; }
        var cpu0 = Cpu(); var me = Process.GetCurrentProcess(); var hubCpu0 = me.TotalProcessorTime;
        foreach (var w in ws) if (!w.Dead && w.A != null) Reader(w);

        int mb = (NA + 7) / 8;
        // per-net rows of the batch
        // Batches in flight: with the pipeline on, the next batch is gathered and queued while the GPU works on the
        // last one (its workers wait for their actions; the others go on sending frames).
        int nn = mlp.Length;
        bool pipe = !cpu && Environment.GetEnvironmentVariable("YOMI_HUB_PIPE") == "1";   // timed no faster: off unless asked
        bool useGraphs = Environment.GetEnvironmentVariable("YOMI_HUB_GRAPHS") != "0";
        // Lanes (2026-12-26, speed): the nets of a batch run side by side on YOMI_HUB_LANES streams (default 4; 1, as
        // before: one after another on the hub's stream). An opponent net has a handful of rows, so its GEMMs leave most
        // of the GPU idle; side by side they overlap. Each lane has its own cuBLAS handle and workspace. Every net has its
        // own buffers and writes only its own rows' results, so the order makes no difference to the numbers. A net
        // that is in a batch twice, or an ensemble (whose members may be nets of the batch), keeps one lane.
        int nLanes = cpu ? 1 : Math.Max(1, int.TryParse(Environment.GetEnvironmentVariable("YOMI_HUB_LANES"), out var nl) ? nl : 4);
        if (mlp.Distinct().Count() < nn || mlp.Any(m => m.Extra != null)) nLanes = 1;
        if (nLanes > 1) EnsureLanes(nLanes);
        foreach (var s in slots) s.Reset(nn);
        Slot pend = null; int cur = 0;
        int batches = 0, decisions = 0;
        int nTimed = 0; double gIn = 0, gRun = 0, gWall = 0;   // sampled batches: GPU timeline of the upload and of nets + download, and the hub's wall time from upload to sync
        long tSubmit = 0;
        int nFlag = 0, flagLate = 0; double fQueue = 0, fStart = 0, fEnd = 0, fTold = 0;   // YOMI_HUB_FLAG, timed batches, ms from the submission: all queued, begun on the GPU (not seen before all is queued), done; and how much later an event says so
        double tWait = 0, tGpu = 0, tCpu = 0, tBuild = 0, tFill = 0, tUp = 0, tNetQ = 0, tPost = 0; var sw = Stopwatch.StartNew(); double tSetup = t0.Elapsed.TotalSeconds;

        double[] cn0 = [CpuMlp.TFirst, CpuMlp.TLinear, CpuMlp.TRest, HubBatch.TSample];
        void Finish(Slot s)
        {
            var hb = s.Hb; var batch = s.Batch; var fbase = s.FBase;
            // The actions go back first, so the workers play on while the learner's rows are recorded (2026-12-15: recording
            // first kept every worker of the batch waiting through it). Each frame's rows go to the job copy it belongs to,
            // taken before the sends (a Done frame ends its copy in JobEnd; it carries no rows).
            var dst = s.Dst; dst.Clear();
            if (s.NLearn > 0) foreach (var (w, _, _) in batch) dst.Add(w.Dead ? null : w.A?.Rows);
            for (int fi = 0; fi < batch.Count; fi++)
            {
                var (w, f, _) = batch[fi];
                if (w.Dead) continue;
                if (f.Done) JobEnd(w);
                else if (w.Abort) SendAbort(w);
                else
                {
                    try { var picks = new ReadOnlySpan<int>(hb.Pick + fbase[fi], f.N); if (w.Eng != null) w.Eng.Act(picks); else Send(w, picks); }
                    catch (Exception e) when (w.Remote) { Drop(w, "send failed: " + e.Message); }
                }
            }
            if (s.NLearn > 0)
            {
                int li = 0;
                foreach (var (fi, r) in s.RowsOf[0])
                {
                    var (w, f, _) = batch[fi]; int gr = fbase[fi] + r;
                    var rw = w.Dead ? null : dst[fi];
                    if (rw != null)
                    {
                        rw.Key.Add(w.Spec * 1_000_000L + w.Off + f.Meta[3 * r + 1]); rw.Actor.Add(f.Meta[3 * r + 2]);
                        rw.Act.Add(hb.Pick[gr]); rw.Lp.Add(hb.Lp[gr]); rw.V.Add(hb.V[gr]);
                        int c0 = rw.Col.Count;
                        AppendFeatures(rw.Col, rw.Val, f.Col.AsSpan(f.Off[r], f.Nnz[r]), f.Val.AsSpan(f.Off[r], f.Nnz[r]), recLimit);
                        rw.Nnz.Add(rw.Col.Count - c0);
                        Append(rw.Mask, new ReadOnlySpan<byte>(hb.Bits + (long)li * mb, mb));
                    }
                    li++;
                }
            }
        }

        // with the engine only its frames count towards a full batch, while it still plays
        int InBatch(List<(W w, Frame f, Exception e)> b) { int n = 0, of = 0; foreach (var w in ws) if (w.Eng != null && w.A != null) of++; if (of == 0) return b.Count; foreach (var (w, _, _) in b) if (w.Eng != null) n++; return n; }
        // Done when every job is: workers still abandoning a copy on another PC finish that after the call.
        while (active - abortingRemote > 0 || pend != null)
        {
            sw.Restart();
            var s = slots[cur]; var batch = s.Batch; batch.Clear();
            int avail = active - (pend?.Batch.Count ?? 0);   // workers that may send a frame
            if (pend == null)
            {
                var x0 = q.Take();
                if (Handled(x0)) continue;
                batch.Add(x0);
            }
            else
            {
                // a frame, or the last batch done on the GPU, whichever comes first
                var spin = new SpinWait();
                while (true)
                {
                    if (avail > 0 && TryNext(out var x0, TimeSpan.Zero)) { batch.Add(x0); break; }
                    if (Cuda.EventDone(pend.Ev)) break;
                    spin.SpinOnce(-1);
                }
                if (batch.Count == 0)
                {
                    tWait += sw.Elapsed.TotalSeconds; sw.Restart();
                    Finish(pend); pend = null;
                    tPost += sw.Elapsed.TotalSeconds; tCpu += sw.Elapsed.TotalSeconds;
                    continue;
                }
            }
            int hostBusy = 0;   // GPU host slots send one frame per job: not counted when waiting for a batch to fill
            foreach (var w in ws) if (w.Host != null && w.A != null && !w.Dead) hostBusy++;
            int target = Math.Max(1, (int)Math.Ceiling(gatherFrac * Math.Max(1, avail - hostBusy)));
            if (anyEng)   // wait for the engine's workers, which are quick and all start at once; the processes' frames ride along
            {
                int engBusy = 0; foreach (var w in ws) if (w.Eng != null && w.A != null) engBusy++;
                if (pend != null) foreach (var (w, _, _) in pend.Batch) if (w.Eng != null && w.A != null) engBusy--;
                if (engBusy > 0) target = Math.Max(1, (int)Math.Ceiling(EngineGather * engBusy));
            }
            var deadline = Stopwatch.GetTimestamp() + (long)(gatherMs / 1000 * Stopwatch.Frequency);
            while (batch.Count < avail)
            {
                if (TryNext(out var x, TimeSpan.Zero)) { batch.Add(x); continue; }
                long left = deadline - Stopwatch.GetTimestamp();
                if ((anyEng ? InBatch(batch) : batch.Count) >= target || left <= 0) break;
                if (TryNext(out x, TimeSpan.FromTicks(Math.Max(1, left * TimeSpan.TicksPerSecond / Stopwatch.Frequency)))) batch.Add(x);
                else break;
            }
            tWait += sw.Elapsed.TotalSeconds; sw.Restart();
            foreach (var (_, _, e) in batch) if (e != null) throw new InvalidOperationException("worker failed", e);
            batches++;
            foreach (var (w, f, _) in batch)
                if (!w.Dead)
                {
                    for (int i = 0; i < f.NRes; i++) { int[] x = [w.Spec, .. f.Res.AsSpan(8 * i, 8)]; x[1] += w.Off; w.A.Results.Add(x); }
                    if (f.HostRes != null) { w.A.Results.AddRange(f.HostRes); f.HostRows?.AddTo(w.A.Rows); }
                }
            // The batch's frames go to the GPU as they are (concatenated: CSR, byte masks); each net gathers its rows
            // there, and only the picks, log-probabilities and values come back (see HubBatch).
            var hb = s.Hb; var rowsOf = s.RowsOf; var fbase = s.FBase; var netOff = s.NetOff;
            foreach (var l in rowsOf) l.Clear();
            fbase.Clear();
            int total = 0, nnz = 0;
            foreach (var (_, f, _) in batch) { total += f.N; nnz += f.Off[f.N]; }
            hb.Ensure(total, nnz, nn, maxRows);
            if (graphsGen.GetValueOrDefault(hb, -1) != hb.Gen) { DropGraphs(hb: hb); graphsGen[hb] = hb.Gen; }
            {
                int rr = 0, cc = 0;
                for (int fi = 0; fi < batch.Count; fi++)
                {
                    var (w, f, _) = batch[fi];
                    fbase.Add(rr);
                    for (int r = 0; r < f.N; r++)
                    {
                        hb.Row[rr + r] = cc + f.Off[r];
                        int actor = f.Meta[3 * r + 2];
                        bool mine = lseat[w.Spec] < 0 || actor == lseat[w.Spec];
                        int ni = actor >= MainAgent.ModelBase ? modelNet[actor - MainAgent.ModelBase] : mine ? 0 : specNet[w.Spec];
                        if (actor >= MainAgent.ModelBase) modelRows++;
                        else if (swapNet >= 0 && ni == 0)
                        {
                            learnerRows++; int a0 = f.Off[r], n0 = f.Off[r + 1] - a0;
                            if (Swapped(f.Col.AsSpan(a0, n0), f.Val.AsSpan(a0, n0))) { ni = swapNet; swapRows++; }
                        }
                        if (thinMoves != null && mine && actor < MainAgent.ModelBase)
                        {
                            int a1 = f.Off[r], n1 = f.Off[r + 1] - a1;
                            Thin(f.Col.AsSpan(a1, n1), f.Val.AsSpan(a1, n1), f.Mask.AsSpan(r * NA, NA));
                        }
                        if (ni < 0) throw new InvalidDataException($"spec {w.Spec}: a net seat with no network");
                        rowsOf[ni].Add((fi, r));
                    }
                    int fn = f.Off[f.N];
                    f.Col.AsSpan(0, fn).CopyTo(new Span<ushort>(hb.Col + cc, fn));
                    f.Val.AsSpan(0, fn).CopyTo(new Span<float>(hb.Val + cc, fn));
                    f.Mask.AsSpan(0, f.N * NA).CopyTo(new Span<byte>(hb.Mask + (long)rr * NA, f.N * NA));
                    rr += f.N; cc += fn;
                }
                hb.Row[rr] = cc;
                for (int ni = 0; ni < nn; ni++)
                {
                    int pos = ni * hb.CapRows, n = rowsOf[ni].Count;
                    foreach (var (fi, r) in rowsOf[ni]) hb.Idx[pos++] = fbase[fi] + r;
                    for (int j = n, b = Bucket(n, Math.Min(mlp[ni].MaxRows, hb.CapRows)); j < b; j++) hb.Idx[pos++] = -1;   // padding rows of its graph
                    hb.Prm[1 + ni] = drawn; drawn += (ulong)n;
                }
                hb.Prm[0] = seed;
            }
            decisions += total;
            s.NLearn = record ? rowsOf[0].Count : 0;
            double tFill0 = sw.Elapsed.TotalSeconds; tFill += tFill0;
            if (cpu)   // no GPU: the networks run here, in this thread's time, so nothing is ever in flight
            {
                if (total > 0)
                {
                    for (int ni = 0; ni < nn; ni++)
                        if (rowsOf[ni].Count is int n and > 0) hb.CpuRun((CpuMlp)mlp[ni], n, ni, ni == 0 ? limit : 0, greedy);
                    if (s.NLearn > 0) hb.CpuPack(s.NLearn, 0);
                }
                tGpu += sw.Elapsed.TotalSeconds - tFill0; sw.Restart();
                Finish(s);
                tPost += sw.Elapsed.TotalSeconds; tCpu += sw.Elapsed.TotalSeconds;
                continue;
            }
            s.Timed = total > 0 && batches % 16 == 0;
            bool flagged = HubBatch.Flagged && !pipe && total > 0; int startMark = 0, endMark = 0;
            if (s.Timed) { tSubmit = Stopwatch.GetTimestamp(); if (flagged) startMark = hb.Stamp(16); Cuda.EventRecord(s.T0, stream); }
            if (total > 0)
            {
                hb.Upload(nnz);
                if (s.Timed) Cuda.EventRecord(s.T1, stream);
                tUp += sw.Elapsed.TotalSeconds;
                if (nLanes > 1) Cuda.EventRecord(laneFork, stream);
                bool[] laneUsed = new bool[nLanes]; bool traced = s.Timed && HubTrace.On;
                if (traced) HubTrace.Begin(s.T1);
                for (int ni = 0; ni < nn; ni++)   // all nets' passes and draws, then one wait
                {
                    int n = rowsOf[ni].Count; if (n == 0) continue;
                    int lim = ni == 0 ? limit : 0; var net = (GpuMlp)mlp[ni];
                    int lane = ni % nLanes; IntPtr ls = nLanes > 1 ? laneStream[lane] : stream;
                    if (nLanes > 1)
                    {
                        if (!laneUsed[lane]) { Cuda.StreamWaitEvent(ls, laneFork); laneUsed[lane] = true; }
                        net.Use(ls, laneBlas[lane]);
                    }
                    if (traced)   // kernel by kernel, at the row count its graph would have
                    {
                        int b = Bucket(n, Math.Min(net.MaxRows, hb.CapRows)); string who = ni == 0 ? "learner" : "opponent";
                        HubTrace.Mark(ls, lane, who, "start"); net.Mark = what => HubTrace.Mark(ls, lane, who, what);
                        hb.Sample(net.EnqueueGather(b, hb.DRow, hb.DIn, hb.DIdx(ni), lim), b, ni, greedy, ls); net.Mark("draw"); net.Mark = null;
                    }
                    else if (useGraphs)
                    {
                        int b = Bucket(n, Math.Min(net.MaxRows, hb.CapRows));
                        var key = (hb, net, ni, b, lim, greedy, nLanes);
                        if (graphs.TryGetValue(key, out var exec) && Regraph) { Cuda.Sync(ls); Cuda.GraphExecDestroy(exec); graphs.Remove(key); exec = IntPtr.Zero; }
                        if (exec == IntPtr.Zero)
                        {
                            using var alone = Cuda.Alone();
                            Cuda.BeginCapture(ls);
                            hb.Sample(net.EnqueueGather(b, hb.DRow, hb.DIn, hb.DIdx(ni), lim), b, ni, greedy, ls);
                            graphs[key] = exec = Cuda.EndCapture(ls);
                        }
                        Cuda.GraphLaunch(exec, ls);
                    }
                    else hb.Sample(net.EnqueueGather(n, hb.DRow, hb.DIn, hb.DIdx(ni), lim), n, ni, greedy, ls);
                    if (nLanes > 1) net.Use(stream, blas);
                }
                for (int l = 0; l < nLanes; l++)
                    if (laneUsed[l]) { Cuda.EventRecord(laneJoin[l], laneStream[l]); Cuda.StreamWaitEvent(stream, laneJoin[l]); }
                tNetQ += sw.Elapsed.TotalSeconds;
                if (s.NLearn > 0) hb.Pack(s.NLearn, 0);
                hb.Download(s.NLearn);
                if (s.Timed) Cuda.EventRecord(s.T2, stream);
            }
            Cuda.EventRecord(s.Ev, stream);
            if (flagged) { endMark = hb.Stamp(0); Cuda.EventDone(s.Ev); }   // the query makes the driver send off what is queued
            tBuild += sw.Elapsed.TotalSeconds; tCpu += sw.Elapsed.TotalSeconds; sw.Restart();
            if (pend != null)
            {
                Cuda.EventSync(pend.Ev);
                tGpu += sw.Elapsed.TotalSeconds; sw.Restart();
                Finish(pend); pend = null;
                tPost += sw.Elapsed.TotalSeconds; tCpu += sw.Elapsed.TotalSeconds; sw.Restart();
            }
            if (pipe) { pend = s; cur ^= 1; }
            else
            {
                if (flagged)
                {
                    long queued = Stopwatch.GetTimestamp(), began = s.Timed ? hb.Watch(16, startMark, 20) : 0, done = hb.Watch(0, endMark, 20);
                    if (done == 0) { flagLate++; Cuda.EventSync(s.Ev); }
                    else if (s.Timed && began != 0)
                    {
                        Cuda.EventSync(s.Ev); long told = Stopwatch.GetTimestamp(); double f = 1000.0 / Stopwatch.Frequency;
                        fQueue += (queued - tSubmit) * f; fStart += (began - tSubmit) * f; fEnd += (done - tSubmit) * f; fTold += (told - done) * f; nFlag++;
                    }
                }
                else Cuda.EventSync(s.Ev);
                tGpu += sw.Elapsed.TotalSeconds; sw.Restart();
                if (s.Timed)
                {
                    if (flagged) Cuda.EventSync(s.T2);
                    gWall += (Stopwatch.GetTimestamp() - tSubmit) / (double)Stopwatch.Frequency;
                    gIn += Cuda.TimedMs(s.T0, s.T1) / 1000.0; gRun += Cuda.TimedMs(s.T1, s.T2) / 1000.0; nTimed++;
                    if (HubTrace.On && total > 0) HubTrace.End(s.T2, nn, rowsOf[0].Count, total);
                }
                Finish(s);
                tPost += sw.Elapsed.TotalSeconds; tCpu += sw.Elapsed.TotalSeconds;
            }
        }
        // Remote workers still abandoning a copy: their readers take over (each answers its next frame with the end of
        // the job, and the worker goes back to the pool once that is done); frames already queued are answered here.
        var straggle = ws.Where(w => w.Remote && !w.Dead && w.Abort && !parked.Contains(w)).ToList();
        foreach (var w in straggle) lock (w) w.Draining = true;
        while (q.TryTake(out var x))
            if (x.w.Draining) DrainItem(x.w, x.f, x.e, false);
        foreach (var w in parked) if (w.HasReader) { w.Stop = true; w.Go.Set(); }
        foreach (var w in parked.Where(w => !w.Remote)) (w.Eng != null ? idleEng : idle).Add(w);
        int pool;
        lock (remoteIdle) { remoteIdle.AddRange(parked.Where(w => w.Remote && !w.Dead)); pool = remoteIdle.Count; }
        if (allJobs.Any(j => !j.Done)) throw new InvalidOperationException($"{allJobs.Count(j => !j.Done)} jobs not played");
        double tLoopEnd = t0.Elapsed.TotalSeconds; if (HubTrace.On) HubTrace.Write(record);
        int nrows = rows.Key.Count;
        string shmName = null; long shmBytes = 0;
        if (record)
        {
            void PutAll(Stream s)
            {
                var bw = new BinaryWriter(s);
                bw.Write(nrows); bw.Write(NF); bw.Write(NA);
                void Put<T>(List<T> l) where T : struct => bw.Write(MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(l)));
                Put(rows.Key); Put(rows.Actor); Put(rows.Act); Put(rows.Lp); Put(rows.V); Put(rows.Nnz); Put(rows.Col); Put(rows.Val); Put(rows.Mask);
                bw.Flush();
            }
            if (behind)
            {
                shmBytes = 12L + 8L * nrows + 4L * nrows * 5 + 2L * rows.Col.Count + 4L * rows.Val.Count + rows.Mask.Count;
                if (turn.Map == null || turn.Cap < shmBytes + 4)
                {
                    turn.Map?.Dispose();
                    turn.Cap = Math.Max(shmBytes + shmBytes / 4 + 4, turn.Cap);
                    turn.Name = $"yomi-hub-rows-{Environment.ProcessId}-{++rowsMapGen}";
                    turn.Map = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateNew(turn.Name, turn.Cap);
                }
                shmName = turn.Name; long at = shmBytes; var map = turn.Map;
                using (var flag = map.CreateViewAccessor(at, 4)) flag.Write(0, 0);
                turn.Writing = Task.Factory.StartNew(() =>
                {
                    int ok = 2;
                    try { WriteRows(rows, nrows, map, at); ok = 1; }
                    catch (Exception e) { Log($"rows not written: {e.Message}"); }
                    Thread.MemoryBarrier();
                    using var flag = map.CreateViewAccessor(at, 4); flag.Write(0, ok);
                }, TaskCreationOptions.LongRunning);
            }
            else if (c.TryGetProperty("rows_pipe", out var rp) && rp.GetBoolean())
            {
                // Same bytes on stdout, ahead of the reply: a line {"rows_pipe": bytes}, then the bytes. Where there is no named shared memory (macOS), this keeps
                // the 150 MB or more of every iteration off the disk.
                shmBytes = 12L + 8L * nrows + 4L * nrows * 5 + 2L * rows.Col.Count + 4L * rows.Val.Count + rows.Mask.Count;
                replies.WriteLine($"{{\"rows_pipe\": {shmBytes}}}"); replies.Flush();
                using var fs = new BufferedStream(Console.OpenStandardOutput(), 1 << 20);
                PutAll(fs);
            }
            else if (OperatingSystem.IsWindows() && c.TryGetProperty("rows_shm", out var shm) && shm.GetBoolean())   // named shared memory exists only on Windows; elsewhere the rows file
            {
                // Same bytes as the rows file, in shared memory that hub.py maps by name (kept until the next call).
                shmBytes = 12L + 8L * nrows + 4L * nrows * 5 + 2L * rows.Col.Count + 4L * rows.Val.Count + rows.Mask.Count;
                if (rowsMap == null || rowsMapCap < shmBytes)
                {
                    rowsMap?.Dispose();
                    rowsMapCap = Math.Max(shmBytes, rowsMapCap * 2);
                    rowsMapName = $"yomi-hub-rows-{Environment.ProcessId}-{++rowsMapGen}";
                    rowsMap = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateNew(rowsMapName, rowsMapCap);
                }
                using (var view = rowsMap.CreateViewStream(0, shmBytes)) PutAll(view);
                shmName = rowsMapName;
            }
            else
            {
                using var fs = new BufferedStream(File.Create(c.GetProperty("rows").GetString()), 1 << 20);
                PutAll(fs);
            }
        }
        double tWrite = t0.Elapsed.TotalSeconds - tLoopEnd;
        if (wprof) Thread.Sleep(200);   // let the last profile lines arrive
        if (dd != null)
        {
            dd.Finish();
            foreach (var (key, v) in new (string, double)[] { ("total_s", t0.Elapsed.TotalSeconds), ("setup_s", tSetup), ("loop_s", tLoopEnd - tSetup), ("write_s", tWrite),
                         ("wait_s", tWait), ("gpu_s", tGpu), ("cpu_s", tCpu), ("batches", batches), ("model_rows", modelRows), ("decisions", decisions), ("games", results.Count),
                         ("worker_cpu_s", (Cpu() - cpu0).TotalSeconds), ("hub_cpu_s", (me.TotalProcessorTime - hubCpu0).TotalSeconds),
                         ("local_workers", localWs.Count), ("remote_workers", nRemote), ("remote_games", remoteGames), ("backups", backups), ("aborted", aborted) })
                dd.Metrics[key] = v;
            dd.Metrics["specs"] = S; dd.Metrics["k"] = k;
            ddSpans.Insert(0, dd);
            DdTrace.Send(ddSpans);
        }
        return new
        {
            results, model_rows = modelRows, swap_rows = swapRows, thin_rows = thinRows, learner_rows = learnerRows, rows = nrows, rows_shm = shmName, rows_bytes = shmBytes, rows_behind = behind, worker_profiles = workerProfiles.ToArray(),
            prof = new { cpu_first = CpuMlp.TFirst - cn0[0], cpu_linear = CpuMlp.TLinear - cn0[1], cpu_rest = CpuMlp.TRest - cn0[2], cpu_sample = HubBatch.TSample - cn0[3], total = t0.Elapsed.TotalSeconds, nets = tNets, setup = tSetup, loop = tLoopEnd - tSetup, write = tWrite, wait = tWait, gpu = tGpu, cpu = tCpu, build = tBuild, fill = tFill, up = tUp, netq = tNetQ, post = tPost, batches, decisions,
                         worker_cpu = (Cpu() - cpu0).TotalSeconds,
                         gpu_timed = nTimed, gpu_in_ms = nTimed > 0 ? 1000 * gIn / nTimed : 0, gpu_run_ms = nTimed > 0 ? 1000 * gRun / nTimed : 0,
                         gpu_wall_ms = nTimed > 0 ? 1000 * gWall / nTimed : 0, flag_queued_ms = nFlag > 0 ? fQueue / nFlag : 0, flag_begun_ms = nFlag > 0 ? fStart / nFlag : 0, flag_done_ms = nFlag > 0 ? fEnd / nFlag : 0, flag_told_ms = nFlag > 0 ? fTold / nFlag : 0, flag_late = flagLate, hub_cpu = (me.TotalProcessorTime - hubCpu0).TotalSeconds,
                         local = localWs.Count, remote = nRemote, remote_games = remoteGames, backups, backup_wins = backupWins,
                         aborted, remote_dropped = remoteDropped, remote_pool = pool }
        };
    }

    /// <summary>After a call: a remote worker abandoning a copy (Draining) answers its frames with the end of the job
    /// and goes back to the pool when it has ended it.</summary>
    static void DrainItem(W w, Frame f, Exception e, bool fromReader)
    {
        if (e != null) { w.Dead = true; try { w.Tcp.Close(); } catch { } Log($"remote worker {w.Name} dropped: {e.Message}"); return; }
        if (!f.Done)
        {
            try { w.In.Write(BitConverter.GetBytes(-1)); w.In.Flush(); }
            catch { w.Dead = true; try { w.Tcp.Close(); } catch { } }
            return;
        }
        lock (w) { w.Draining = false; w.A = null; w.Abort = false; }
        if (!fromReader) { w.Stop = true; w.Go.Set(); }   // its reader waits after a final frame
        lock (remoteIdle) remoteIdle.Add(w);
    }

}
