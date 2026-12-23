using System.Diagnostics;
using System.Net.Sockets;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text;

namespace Yomi.Headless;

/// <summary>
/// remote-workers: game workers on another PC for selfplay-hub (see docs/remote-workers.md). The hub, started with
/// YOMI_HUB_LISTEN=host:port, keeps the networks, the GPU and the training; this side only runs selfplay-serve
/// processes and carries their frames over TCP, one connection per process.
///
///   Yomi.Headless.exe remote-workers --hub <hub address>:7788 --n 6 [--token secret] [--no-compress]
///   (the token can also come from YOMI_HUB_TOKEN)
///
/// Connection: this side sends int32 magic, int32 version, 32-byte build id (BuildId), int32 flags (1: its frames
/// come deflated, as one DeflateStream flushed after every write; the hub's actions are never compressed), then the token and a name for
/// the hub's logs (each int32 byte length + UTF-8). The hub answers int32 status (0: accepted) + int32 length + UTF-8:
/// when accepted, the environment the workers need ("NAME=value" lines: the encoder's switches, as the hub's own
/// workers have them), otherwise why not. Then this side starts `selfplay-serve --persistent --games 0` with that
/// environment and copies bytes both ways between it and the socket: the hub sees the same frames as from a local
/// worker. A worker whose connection drops is killed; each slot reconnects with backoff (1 s up to 30 s). A hub that
/// refuses this side as a different build makes it exit with code 3 (ExitDifferentBuild; YOMI_REMOTE_KEEP=1: retry
/// every minute instead), so the launcher (scripts/yomi-worker-launcher.ps1) fetches the hub's build. A hub that
/// serves downloads only (WORKERS=off) makes it exit with code 5 (ExitServeOnly), and the launcher waits long.
/// YOMI_REMOTE_DELAY_MS (tests only) waits that long before passing each message from the hub to the worker.
/// </summary>
public static class RemoteWorkers
{
    public const int Magic = 0x59525731, Version = 2;   // "YRW1"; 2: GPU hosts
    /// <summary>Hello flags: 1, the worker's frames are deflated; 2, a GPU host (an int32 slot count follows the name).</summary>
    public const int FlagDeflate = 1, FlagGpuHost = 2;
    /// <summary>GPU host messages (SelfPlayHub.GpuHosts.cs): a net, a job (hub to host), finished jobs (host to hub).</summary>
    public const int MsgNet = 1, MsgJob = 2, MsgDone = 3;
    /// <summary>Exit code when the hub refuses this side as a different build: the launcher fetches the hub's.</summary>
    public const int ExitDifferentBuild = 3;
    /// <summary>Exit code when the hub serves downloads only (WORKERS=off in data/remote-workers.txt): the launcher
    /// waits long before asking again instead of hammering the hub.</summary>
    public const int ExitServeOnly = 5;
    /// <summary>How a serve-only hub's refusal starts.</summary>
    public const string ServeOnly = "serve-only";
    static readonly System.Collections.Concurrent.ConcurrentDictionary<int, Process> workers = new();
    /// <summary>Environment variables that change what a worker plays or encodes; the hub sends its values.</summary>
    public static readonly string[] WorkerEnv = ["YOMI_ORACLE", "YOMI_SPEED_INPUTS", "YOMI_SET_INPUTS", "YOMI_GEM_INPUTS", "YOMI_OPTION_INPUTS", "YOMI_GEMS8", "YOMI_FORCE_CHAR", "YOMI_FORCE_OPP_CHAR", "YOMI_DLL_AI"];

    static readonly object logLock = new();
    internal static void Log(string s) { lock (logLock) Console.Error.WriteLine($"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {s}"); }

    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        Console.SetOut(Console.Error);
        if (!opts.TryGetValue("hub", out var hub) || !hub.Contains(':'))
        {
            Console.Error.WriteLine("usage: remote-workers --hub HOST:PORT [--n N] [--token T] [--mode auto|gpu|cpu]"); return 2;
        }
        int colon = hub.LastIndexOf(':');
        string host = hub[..colon]; int port = int.Parse(hub[(colon + 1)..]);
        int n = int.Parse(opts.GetValueOrDefault("n", Math.Max(1, Environment.ProcessorCount - 1).ToString()));
        string token = opts.GetValueOrDefault("token", Environment.GetEnvironmentVariable("YOMI_HUB_TOKEN") ?? "");
        int delay = int.TryParse(Environment.GetEnvironmentVariable("YOMI_REMOTE_DELAY_MS"), out var dm) ? dm : 0;
        var id = BuildId(repoRoot);
        Log($"remote-workers: build {Convert.ToHexString(id)[..16]}, {n} workers for hub {host}:{port}" + (delay > 0 ? $", test delay {delay} ms" : ""));
        // gpu: play whole jobs with this PC's GPU (GpuHost); cpu: every move's network call on the hub; auto: gpu
        // when a usable NVIDIA GPU and the CUDA DLLs are here
        string mode = opts.GetValueOrDefault("mode", Environment.GetEnvironmentVariable("YOMI_REMOTE_MODE") ?? "auto");
        if (mode != "cpu")
        {
            string why = GpuHost.Usable(repoRoot);
            if (why == null)
            {
                int r = GpuHost.Run(host, port, token, id, n, repoRoot);
                if (r != 4 || mode == "gpu") return r;
                why = "the local hub does not start";
            }
            Log($"no GPU play ({why}): every move goes to the hub");
            if (mode == "gpu") return 4;
        }
        var threads = Enumerable.Range(0, n).Select(i => new Thread(() => Slot(i, host, port, token, id, delay, !opts.ContainsKey("no-compress")))).ToList();
        foreach (var t in threads) t.Start();
        foreach (var t in threads) t.Join();
        return 0;
    }

    static void Slot(int slot, string host, int port, string token, byte[] id, int delay, bool compress)
    {
        double backoff = 1; string lastError = null;
        string name = $"{Environment.MachineName}#{slot}";
        while (true)
        {
            TcpClient c = null; Process p = null; bool joined = false;
            try
            {
                c = new TcpClient { NoDelay = true };
                c.Connect(host, port);
                c.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.KeepAlive, true);
                var ns = c.GetStream();
                ns.ReadTimeout = 30_000;
                var hello = new MemoryStream(); var bw = new BinaryWriter(hello);
                bw.Write(Magic); bw.Write(Version); bw.Write(id); bw.Write(compress ? 1 : 0);
                WriteString(bw, token); WriteString(bw, name);
                ns.Write(hello.ToArray()); ns.Flush();
                var br = new BinaryReader(ns);
                int status = br.ReadInt32(); string msg = ReadString(br, 1 << 16);
                if (status != 0)
                {
                    // build, version or token: retrying is pointless until the hub (or this side) changes, so slowly
                    if (msg != lastError) Log($"{name}: hub refused: {msg}");
                    if (msg.StartsWith("different build") && Environment.GetEnvironmentVariable("YOMI_REMOTE_KEEP") != "1")
                    {
                        // the hub runs another build (a publish): exit so the launcher (or whoever runs this) fetches
                        // the hub's; retrying would never succeed
                        Log($"exiting ({ExitDifferentBuild}): the hub runs a different build");
                        foreach (var w in workers.Values) { try { w.Kill(); } catch { } }
                        Environment.Exit(ExitDifferentBuild);
                    }
                    if (msg.StartsWith(ServeOnly) && Environment.GetEnvironmentVariable("YOMI_REMOTE_KEEP") != "1")
                    {
                        Log($"exiting ({ExitServeOnly}): the hub takes no remote workers");
                        foreach (var w in workers.Values) { try { w.Kill(); } catch { } }
                        Environment.Exit(ExitServeOnly);
                    }
                    lastError = msg; backoff = 60; goto next;
                }
                var psi = new ProcessStartInfo(Environment.ProcessPath, "selfplay-serve --persistent --games 0")
                { RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false };
                foreach (var v in WorkerEnv) psi.Environment.Remove(v);
                foreach (var line in msg.Split('\n', StringSplitOptions.RemoveEmptyEntries))
                {
                    int eq = line.IndexOf('='); if (eq > 0) psi.Environment[line[..eq]] = line[(eq + 1)..];
                }
                // as SelfPlayHub.Spawn: the workers live long, so tiered compilation with dynamic PGO pays off
                if (Environment.GetEnvironmentVariable("YOMI_WORKER_PGO") != "0" && Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") == null)
                    psi.Environment["DOTNET_TieredCompilation"] = "1";
                p = Process.Start(psi);
                workers[slot] = p;
                p.ErrorDataReceived += (_, e) => { if (e.Data != null && !e.Data.StartsWith("selfplay-serve:") && !e.Data.StartsWith("profile:")) Log($"{name} worker: {e.Data}"); };
                p.BeginErrorReadLine();
                ns.ReadTimeout = Timeout.Infinite;
                if (lastError != null || backoff > 1) Log($"{name}: connected");
                else if (slot == 0) Log($"connected to the hub");
                joined = true; lastError = null; backoff = 1;
                var wout = p.StandardOutput.BaseStream; var win = p.StandardInput.BaseStream;
                long raw = 0; var wire = new CountStream(ns);
                var up = new Thread(() =>   // worker -> hub (deflated: the masks and features shrink to about a fifth)
                {
                    var buf = new byte[1 << 16];
                    Stream dst = compress ? new System.IO.Compression.DeflateStream(wire, System.IO.Compression.CompressionLevel.Fastest, true) : wire;
                    try { int r; while ((r = wout.Read(buf)) > 0) { dst.Write(buf, 0, r); dst.Flush(); raw += r; } }
                    catch { }
                    try { c.Client.Shutdown(SocketShutdown.Both); } catch { }
                }) { IsBackground = true };
                up.Start();
                {   // hub -> worker
                    var buf = new byte[1 << 16];
                    try
                    {
                        int r;
                        while ((r = ns.Read(buf)) > 0)
                        {
                            if (delay > 0) Thread.Sleep(delay);
                            win.Write(buf, 0, r); win.Flush();
                        }
                    }
                    catch { }
                }
                Log($"{name}: hub connection closed after {raw / 1e6:F0} MB of frames ({wire.Count / 1e6:F0} MB sent)");
            }
            catch (Exception e)
            {
                string m = e is SocketException se ? se.SocketErrorCode.ToString() : e.GetType().Name + ": " + e.Message;
                if (m != lastError) Log($"{name}: {m}; retrying");
                lastError = m;
            }
            finally
            {
                workers.TryRemove(slot, out _);
                try { p?.Kill(); p?.WaitForExit(5000); } catch { }
                try { c?.Close(); } catch { }
            }
            next:
            Thread.Sleep(TimeSpan.FromSeconds(backoff));
            if (!joined) backoff = Math.Min(30, backoff * 2);
        }
    }

    sealed class CountStream(Stream s) : Stream
    {
        public long Count;
        public override void Write(byte[] b, int o, int n) { s.Write(b, o, n); Count += n; }
        public override void Write(ReadOnlySpan<byte> b) { s.Write(b); Count += b.Length; }
        public override void Flush() => s.Flush();
        public override bool CanRead => false; public override bool CanSeek => false; public override bool CanWrite => true;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] b, int o, int n) => throw new NotSupportedException();
        public override long Seek(long o, SeekOrigin so) => throw new NotSupportedException();
        public override void SetLength(long v) => throw new NotSupportedException();
    }

    public static void WriteString(BinaryWriter w, string s)
    {
        var b = Encoding.UTF8.GetBytes(s ?? ""); w.Write(b.Length); w.Write(b);
    }

    public static string ReadString(BinaryReader r, int max)
    {
        int len = r.ReadInt32();
        if (len < 0 || len > max) throw new InvalidDataException("string length " + len);
        return Encoding.UTF8.GetString(r.ReadBytes(len));
    }

    /// <summary>
    /// What a worker plays with, as 32 bytes: the code of this program, the rules engine and the game's assemblies
    /// (metadata and method bodies, so the same source gives the same id whatever folder or runtime identifier it
    /// was built for), and the data files the engine and encoder read (dumps/, data/full/vocab.json).
    /// </summary>
    public static byte[] BuildId(string repoRoot)
    {
        using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        void Tag(string s) { h.AppendData(Encoding.UTF8.GetBytes(s + "\0")); }
        var asms = new List<string> { typeof(RemoteWorkers).Assembly.Location, typeof(YRulesGame).Assembly.Location };
        foreach (var f in new[] { "PcgRandom.dll", "GenericUtilAssembly.dll", "LumenWorks.Framework.IO.dll", "SerializableDictionaryAssembly.dll", "UnityEngine.CoreModule.dll" })
            asms.Add(Path.Combine(AppContext.BaseDirectory, f));
        // YOMI_BUILDID_VERBOSE=1 prints each part's hash (to find what differs between two PCs)
        bool verbose = Environment.GetEnvironmentVariable("YOMI_BUILDID_VERBOSE") == "1";
        foreach (var a in asms)
        {
            Tag(Path.GetFileName(a)); HashAssembly(h, a);
            if (verbose) { using var one = IncrementalHash.CreateHash(HashAlgorithmName.SHA256); HashAssembly(one, a); Console.Error.WriteLine($"build id: {Path.GetFileName(a)} {Convert.ToHexString(one.GetHashAndReset())[..16]}"); }
        }
        var data = Directory.GetFiles(Path.Combine(repoRoot, "dumps")).OrderBy(f => Path.GetFileName(f), StringComparer.Ordinal).ToList();
        data.Add(Path.Combine(repoRoot, "data", "full", "vocab.json"));
        foreach (var f in data)
        {
            Tag(Path.GetFileName(f)); h.AppendData(File.ReadAllBytes(f));
            if (verbose) Console.Error.WriteLine($"build id: {Path.GetFileName(f)} {Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(f)))[..16]}");
        }
        return h.GetHashAndReset();
    }

    static void HashAssembly(IncrementalHash h, string path)
    {
        using var fs = File.OpenRead(path);
        using var pe = new PEReader(fs);
        if (!pe.HasMetadata) { fs.Position = 0; h.AppendData(File.ReadAllBytes(path)); return; }
        var r = pe.GetMetadataReader();
        // the metadata's names, signatures, strings and constants (its heaps), but not its tables, which hold the
        // method bodies' file offsets (a self-contained build lays the file out differently), nor the GUID heap (the
        // MVID, which a deterministic build derives from the whole file, build paths included)
        var md = pe.GetMetadata().GetContent();
        foreach (var hi in new[] { HeapIndex.String, HeapIndex.UserString, HeapIndex.Blob })
            h.AppendData(md.AsSpan(r.GetHeapMetadataOffset(hi), r.GetHeapSize(hi)));
        foreach (var mh in r.MethodDefinitions)
        {
            int rva = r.GetMethodDefinition(mh).RelativeVirtualAddress;
            if (rva != 0) h.AppendData(pe.GetMethodBody(rva).GetILBytes());
        }
        // constant data (array initializers): a field with an RVA, sized by its type
        foreach (var fh in r.FieldDefinitions)
        {
            var fd = r.GetFieldDefinition(fh); int rva = fd.GetRelativeVirtualAddress();
            if (rva == 0) continue;
            var sig = r.GetBlobReader(fd.Signature); sig.ReadSignatureHeader();
            var code = sig.ReadSignatureTypeCode();
            int size = code switch
            {
                SignatureTypeCode.Boolean or SignatureTypeCode.SByte or SignatureTypeCode.Byte => 1,
                SignatureTypeCode.Char or SignatureTypeCode.Int16 or SignatureTypeCode.UInt16 => 2,
                SignatureTypeCode.Int32 or SignatureTypeCode.UInt32 or SignatureTypeCode.Single => 4,
                SignatureTypeCode.Int64 or SignatureTypeCode.UInt64 or SignatureTypeCode.Double => 8,
                SignatureTypeCode.TypeHandle => sig.ReadTypeHandle() is var th && th.Kind == HandleKind.TypeDefinition
                    ? r.GetTypeDefinition((TypeDefinitionHandle)th).GetLayout().Size : 0,
                _ => 0,
            };
            if (size > 0) h.AppendData(pe.GetSectionData(rva).GetContent(0, size).AsSpan());
        }
    }
}
