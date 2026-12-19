using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.Compression;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace Yomi.Headless;

/// <summary>
/// remote-workers on a PC with a usable NVIDIA GPU: instead of carrying every move to the hub, it joins as a GPU host
/// with n slots and plays whole jobs with its own selfplay-hub (a child process, the same code as the hub's, on this
/// PC's GPU and n local workers), then sends back the results and recorded learner rows (see SelfPlayHub.GpuHosts.cs
/// for the wire). Nets come once per connection, by content hash, and are kept in &lt;folder&gt;/hostcache. Jobs that
/// arrive together (up to n) are played in one call of the child hub, grouped by learner net and settings.
/// </summary>
public static class GpuHost
{
    static void Log(string s) => RemoteWorkers.Log(s);

    /// <summary>Null when this PC can play on its GPU (the CUDA DLLs load, a device NVRTC can target), else why not.</summary>
    public static string Usable(string repoRoot)
    {
        try
        {
            string dir = Cuda.DefaultDir(repoRoot);
            if (!Directory.Exists(dir) || Directory.GetFiles(dir, "cudart64_*.dll").Length == 0) return $"no CUDA DLLs in {dir}";
            Cuda.Load(dir);
            string arch = Cuda.DeviceArch();
            Log($"GPU: compute capability {Cuda.DeviceCapability() / 10}.{Cuda.DeviceCapability() % 10}, target {arch}, CUDA DLLs {dir}");
            return null;
        }
        catch (Exception e) { return e.GetType().Name + ": " + e.Message; }
    }

    sealed record HostJob(int Slot, int Seq, string Agent0, string Agent1, int Games, int GameSeed, int Lseat, string Learner, string Opp,
                          int K, bool Record, int FeatureLimit, int RecordFeatureLimit, bool Greedy, long Seed, double GatherFrac, double GatherMs)
    {
        public string Group => $"{Learner}|{K}|{Record}|{FeatureLimit}|{RecordFeatureLimit}|{Greedy}|{GatherFrac}|{GatherMs}";
    }

    /// <summary>Runs until the hub refuses this build (returns RemoteWorkers.ExitDifferentBuild) or the child hub
    /// cannot start three times in a row (returns 4: play per move instead).</summary>
    public static int Run(string host, int port, string token, byte[] id, int n, string repoRoot)
    {
        string cache = Path.Combine(repoRoot, "data", "hostcache");
        Directory.CreateDirectory(cache);
        double backoff = 1; string lastError = null; int startFails = 0;
        string name = Environment.MachineName;
        Log($"GPU host: {n} slots for hub {host}:{port}");
        while (true)
        {
            TcpClient c = null; Process hub = null; bool joined = false;
            var jobs = new BlockingCollection<HostJob>();
            try
            {
                c = new TcpClient { NoDelay = true };
                c.Connect(host, port);
                c.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.KeepAlive, true);
                var ns = c.GetStream(); ns.ReadTimeout = 30_000;
                var hello = new MemoryStream(); var bw = new BinaryWriter(hello);
                bw.Write(RemoteWorkers.Magic); bw.Write(RemoteWorkers.Version); bw.Write(id); bw.Write(RemoteWorkers.FlagGpuHost);
                RemoteWorkers.WriteString(bw, token); RemoteWorkers.WriteString(bw, name); bw.Write(n);
                ns.Write(hello.ToArray()); ns.Flush();
                var br = new BinaryReader(ns);
                int status = br.ReadInt32(); string msg = RemoteWorkers.ReadString(br, 1 << 16);
                if (status != 0)
                {
                    if (msg != lastError) Log($"hub refused: {msg}");
                    if (msg.StartsWith("different build") && Environment.GetEnvironmentVariable("YOMI_REMOTE_KEEP") != "1")
                    {
                        Log($"exiting ({RemoteWorkers.ExitDifferentBuild}): the hub runs a different build");
                        return RemoteWorkers.ExitDifferentBuild;
                    }
                    if (msg.StartsWith(RemoteWorkers.ServeOnly) && Environment.GetEnvironmentVariable("YOMI_REMOTE_KEEP") != "1")
                    {
                        Log($"exiting ({RemoteWorkers.ExitServeOnly}): the hub takes no remote workers");
                        return RemoteWorkers.ExitServeOnly;
                    }
                    lastError = msg; backoff = 60; goto next;
                }
                ns.ReadTimeout = Timeout.Infinite;
                try { hub = StartHub(msg, repoRoot, n); startFails = 0; }
                catch (Exception e)
                {
                    Log($"GPU host: the local hub did not start: {e.Message}");
                    if (++startFails >= 3) return 4;
                    throw;
                }
                Log(lastError != null || backoff > 1 ? "connected" : "connected to the hub");
                joined = true; lastError = null; backoff = 1;
                var reader = new Thread(() => Receive(ns, cache, jobs)) { IsBackground = true };
                reader.Start();
                var send = new object();
                foreach (var first in jobs.GetConsumingEnumerable())
                {
                    if (first == null) break;   // the connection closed
                    var got = new List<HostJob> { first };
                    // jobs given out together (a call's start, or the end of the last batch) arrive within a few ms
                    while (got.Count < n && jobs.TryTake(out var more, 60)) { if (more == null) { jobs.Add(null); break; } got.Add(more); }
                    foreach (var grp in got.GroupBy(j => j.Group))
                        PlayBatch(grp.ToList(), hub, cache, ns, send);
                    Prune(cache);
                }
                Log("hub connection closed");
            }
            catch (Exception e)
            {
                string m = e is SocketException se ? se.SocketErrorCode.ToString() : e.GetType().Name + ": " + e.Message;
                if (m != lastError) Log($"{m}; retrying");
                lastError = m;
            }
            finally
            {
                try { hub?.StandardInput.Close(); if (hub != null && !hub.WaitForExit(5000)) hub.Kill(true); } catch { }
                try { c?.Close(); } catch { }
            }
            next:
            Thread.Sleep(TimeSpan.FromSeconds(backoff));
            if (!joined) backoff = Math.Min(30, backoff * 2);
        }
    }

    /// <summary>This PC's selfplay-hub: the hub's encoder settings, never listening itself.</summary>
    static Process StartHub(string env, string repoRoot, int n)
    {
        var psi = new ProcessStartInfo(Environment.ProcessPath, "selfplay-hub")
        { RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, WorkingDirectory = repoRoot };
        foreach (var v in RemoteWorkers.WorkerEnv.Concat(["YOMI_MAX_MOVES", "YOMI_TRACE_AT"])) psi.Environment.Remove(v);
        foreach (var line in env.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = line.IndexOf('='); if (eq > 0) psi.Environment[line[..eq]] = line[(eq + 1)..];
        }
        psi.Environment["YOMI_HUB_LISTEN"] = "off"; psi.Environment.Remove("YOMI_HUB_TOKEN");
        var p = Process.Start(psi);
        p.ErrorDataReceived += (_, e) => { if (e.Data != null && !e.Data.StartsWith("profile:")) Log("local hub: " + e.Data); };
        p.BeginErrorReadLine();
        var ready = p.StandardOutput.ReadLine();
        if (ready == null || !ready.Contains("\"ready\"")) { try { p.Kill(true); } catch { } throw new InvalidOperationException("no ready line: " + ready); }
        return p;
    }

    /// <summary>The hub's messages: nets to the cache (by hash), jobs to the queue; null queued when it closes.</summary>
    static void Receive(NetworkStream ns, string cache, BlockingCollection<HostJob> jobs)
    {
        try
        {
            var br = new BinaryReader(ns);
            while (true)
            {
                int type = br.ReadInt32(), len = br.ReadInt32();
                if (len < 0 || len > 1 << 30) throw new InvalidDataException($"message of {len} bytes");
                var body = br.ReadBytes(len);
                if (body.Length != len) throw new EndOfStreamException();
                if (type == RemoteWorkers.MsgNet)
                {
                    string hash = Encoding.ASCII.GetString(body, 0, 64);
                    if (hash.Any(ch => !Uri.IsHexDigit(ch))) throw new InvalidDataException("net hash");
                    string f = Path.Combine(cache, hash + ".bin");
                    if (!File.Exists(f))
                    {
                        File.WriteAllBytes(f + ".tmp", body.AsSpan(64).ToArray());
                        File.Move(f + ".tmp", f, true);
                    }
                    else File.SetLastWriteTimeUtc(f, DateTime.UtcNow);
                }
                else if (type == RemoteWorkers.MsgJob)
                {
                    var j = JsonDocument.Parse(body).RootElement;
                    jobs.Add(new HostJob(j.GetProperty("slot").GetInt32(), j.GetProperty("seq").GetInt32(), j.GetProperty("agent0").GetString(),
                        j.GetProperty("agent1").GetString(), j.GetProperty("games").GetInt32(), j.GetProperty("game_seed").GetInt32(),
                        j.GetProperty("lseat").GetInt32(), j.GetProperty("learner").GetString(),
                        j.GetProperty("opp").ValueKind == JsonValueKind.Null ? null : j.GetProperty("opp").GetString(),
                        j.GetProperty("k").GetInt32(), j.GetProperty("record").GetBoolean(), j.GetProperty("feature_limit").GetInt32(),
                        j.GetProperty("record_feature_limit").GetInt32(), j.GetProperty("greedy").GetBoolean(), j.GetProperty("seed").GetInt64(),
                        j.GetProperty("gather_frac").GetDouble(), j.GetProperty("gather_ms").GetDouble()));
                }
                else throw new InvalidDataException("message type " + type);
            }
        }
        catch (Exception e) { Log($"hub connection: {e.GetType().Name}: {e.Message}"); }
        jobs.Add(null);
    }

    /// <summary>One call of the local hub for jobs with the same learner and settings; their results and rows to
    /// the hub as one Done message (each job's index in the list as its spec).</summary>
    static void PlayBatch(List<HostJob> js, Process hub, string cache, NetworkStream ns, object send)
    {
        var t = Stopwatch.StartNew();
        var j0 = js[0];
        string Path_(string h)
        {
            var f = Path.Combine(cache, h + ".bin");
            if (!File.Exists(f)) throw new FileNotFoundException("net " + h[..16] + " is not in the cache (the hub resends it after a reconnect)");
            File.SetLastWriteTimeUtc(f, DateTime.UtcNow);   // in use: kept by Prune
            return f;
        }
        var nets = new Dictionary<string, string[]> { ["learner"] = [Path_(j0.Learner), j0.Learner] };
        foreach (var o in js.Select(j => j.Opp).Where(o => o != null).Distinct()) nets[o] = [Path_(o), o];
        string rowsPath = Path.Combine(cache, "rows.bin");
        var cmd = new Dictionary<string, object>
        {
            ["cmd"] = "play", ["nets"] = nets, ["k"] = j0.K, ["record"] = j0.Record, ["feature_limit"] = j0.FeatureLimit,
            ["record_feature_limit"] = j0.RecordFeatureLimit, ["greedy"] = j0.Greedy, ["seed"] = j0.Seed, ["rows"] = rowsPath,
            ["gather_frac"] = j0.GatherFrac, ["gather_ms"] = j0.GatherMs, ["chunk"] = 8,
            ["specs"] = js.Select(j => new object[] { j.Agent0, j.Agent1, j.Games, j.GameSeed, j.Lseat, j.Opp }).ToArray(),
        };
        hub.StandardInput.WriteLine(JsonSerializer.Serialize(cmd)); hub.StandardInput.Flush();
        var line = hub.StandardOutput.ReadLine() ?? throw new InvalidOperationException("the local hub exited");
        var r = JsonDocument.Parse(line).RootElement;
        if (r.TryGetProperty("error", out var err)) throw new InvalidOperationException("local hub: " + err.GetString());
        var res = r.GetProperty("results").EnumerateArray().ToList();
        var m = new MemoryStream();
        using (var z = new DeflateStream(m, CompressionLevel.Fastest, true))
        {
            var bw = new BinaryWriter(z);
            bw.Write(js.Count);
            foreach (var j in js) { bw.Write(j.Slot); bw.Write(j.Seq); }
            bw.Write(res.Count);
            foreach (var x in res)
            {
                int i = 0;
                foreach (var v in x.EnumerateArray()) { if (i++ < 9) bw.Write(v.GetInt32()); }
                for (; i < 9; i++) bw.Write(0);
            }
            if (j0.Record) using (var f = File.OpenRead(rowsPath)) f.CopyTo(z);
            bw.Flush();
        }
        var body = m.ToArray();
        lock (send)
        {
            ns.Write(BitConverter.GetBytes(RemoteWorkers.MsgDone)); ns.Write(BitConverter.GetBytes(body.Length)); ns.Write(body); ns.Flush();
        }
        int games = js.Sum(j => j.Games);
        Log($"played {js.Count} jobs, {games} games in {t.Elapsed.TotalSeconds:F1} s ({games / t.Elapsed.TotalSeconds:F1} games/s), {r.GetProperty("rows").GetInt32()} rows, sent {body.Length / 1e6:F1} MB");
    }

    /// <summary>Keeps the 24 nets used last.</summary>
    static void Prune(string cache)
    {
        foreach (var f in new DirectoryInfo(cache).GetFiles("*.bin").Where(f => f.Name.Length == 68)
                     .OrderByDescending(f => f.LastWriteTimeUtc).Skip(24))
            try { f.Delete(); } catch { }
    }
}
