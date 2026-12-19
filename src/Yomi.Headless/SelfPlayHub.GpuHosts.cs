using System.Collections.Concurrent;
using System.IO.Compression;
using System.Net.Sockets;
using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// GPU hosts: a remote-workers PC with a usable NVIDIA GPU (see GpuHost and docs/remote-workers.md) plays whole jobs
/// with its own selfplay-hub instead of sending every move here. It joins with a number of slots; each slot is a W
/// like a remote worker's (same queue, backups, drops and accounting), but its job goes out as one message (the
/// spec's agents, games, seeds and settings, and the nets by content hash, each net's bytes sent once per connection)
/// and comes back as one message with the results and the learner rows of every job the host played together.
///
/// The games are not the same games as a local copy would play (another GPU, another batching, another sampling
/// seed), so, as with any remote job, exactly one copy of a job counts: the first to finish; the other is dropped
/// whole (a host's job cannot be stopped; its late result is ignored).
///
/// Wire (after the hello and the hub's answer): messages int32 type + int32 length + payload.
///   hub -> host: Net (64 hex digits of SHA-256, then the weights file), Job (UTF-8 JSON, see Play's HostJob)
///   host -> hub: Done (deflated: int32 count, (int32 slot, int32 seq) per job; int32 nres, int32[9 * nres] results
///                with the spec field = the job's index in that list; then the rows file of the host's play call,
///                its keys' spec part likewise the job's index, or nothing when not recorded)
/// </summary>
public static unsafe partial class SelfPlayHub
{
    sealed class HostConn
    {
        public const int Net = RemoteWorkers.MsgNet, Job = RemoteWorkers.MsgJob, Done = RemoteWorkers.MsgDone;
        public TcpClient Tcp; public NetworkStream Ns; public string Name;
        public volatile bool Dead;
        public readonly HashSet<string> Sent = new();   // nets sent on this connection (the play thread's)
        readonly BlockingCollection<(int type, byte[] body, string path)> q = new();
        internal W[] Slots;

        public void Send(int type, byte[] body) { if (!Dead) q.Add((type, body, null)); }

        /// <summary>The net's weights, unless this connection has had them; read from the file when sent (the
        /// writer thread), so a 30 MB net never holds up the play thread.</summary>
        public void SendNet(string hash, string path)
        {
            if (Dead || !Sent.Add(hash)) return;
            q.Add((Net, System.Text.Encoding.ASCII.GetBytes(hash), path));
        }

        internal void Start()
        {
            new Thread(Writer) { IsBackground = true, Name = "host writer " + Name }.Start();
            new Thread(Reader) { IsBackground = true, Name = "host reader " + Name }.Start();
        }

        void Writer()
        {
            try
            {
                foreach (var (type, body, path) in q.GetConsumingEnumerable())
                {
                    byte[] file = path != null ? File.ReadAllBytes(path) : null;
                    int len = body.Length + (file?.Length ?? 0);
                    Ns.Write(BitConverter.GetBytes(type)); Ns.Write(BitConverter.GetBytes(len)); Ns.Write(body);
                    if (file != null) Ns.Write(file);
                    Ns.Flush();
                }
            }
            catch (Exception e) { Fail(e); }
        }

        void Reader()
        {
            try
            {
                var br = new BinaryReader(Ns);
                while (true)
                {
                    int type = br.ReadInt32(), len = br.ReadInt32();
                    if (type != Done || len < 0 || len > 1 << 30) throw new InvalidDataException($"host message {type} of {len} bytes");
                    var body = br.ReadBytes(len);
                    if (body.Length != len) throw new EndOfStreamException();
                    Deliver(body);
                }
            }
            catch (Exception e) { Fail(e); }
        }

        /// <summary>A finished batch of jobs: each job's results and rows (keys and game indices made the hub's) as
        /// a Done frame to its slot. A job whose slot has moved on (seq differs) is ignored.</summary>
        void Deliver(byte[] body)
        {
            using var z = new DeflateStream(new MemoryStream(body), CompressionMode.Decompress);
            var m = new MemoryStream(); z.CopyTo(m); m.Position = 0;
            var br = new BinaryReader(m);
            int cnt = br.ReadInt32();
            var slot = new W[cnt]; var spec = new int[cnt]; var off = new int[cnt];
            for (int i = 0; i < cnt; i++)
            {
                int si = br.ReadInt32(), seq = br.ReadInt32();
                if (si < 0 || si >= Slots.Length) throw new InvalidDataException("host slot " + si);
                var w = Slots[si];
                if (w.Seq == seq) { slot[i] = w; spec[i] = w.Spec; off[i] = w.Off; }
                else Log($"GPU host {Name}: a late result for slot {si} (job {seq}, now {w.Seq}) ignored");
            }
            var res = Enumerable.Range(0, cnt).Select(_ => new List<int[]>()).ToArray();
            int nres = br.ReadInt32();
            for (int r = 0; r < nres; r++)
            {
                var x = new int[9]; for (int i = 0; i < 9; i++) x[i] = br.ReadInt32();
                int j = x[0];
                if (j < 0 || j >= cnt) throw new InvalidDataException("host result for job " + j);
                x[0] = spec[j]; x[1] += off[j]; res[j].Add(x);
            }
            Rows[] rows = null;
            if (m.Position < m.Length)
            {
                rows = Enumerable.Range(0, cnt).Select(_ => new Rows()).ToArray();
                int n = br.ReadInt32(), nf = br.ReadInt32(), na = br.ReadInt32();
                if (nf != NF || na != NA) throw new InvalidDataException($"host rows of {nf} features, {na} actions; the hub has {NF}, {NA}");
                T[] Arr<T>(int k) where T : struct { var a = new T[k]; br.BaseStream.ReadExactly(MemoryMarshal.AsBytes(a.AsSpan())); return a; }
                var key = Arr<long>(n); var actor = Arr<int>(n); var act = Arr<int>(n); var lp = Arr<float>(n); var v = Arr<float>(n);
                var nnz = Arr<int>(n); long tot = 0; foreach (var c in nnz) tot += c;
                var col = Arr<ushort>((int)tot); var val = Arr<float>((int)tot);
                int mb = (na + 7) / 8; var mask = Arr<byte>(n * mb);
                int p = 0;
                for (int i = 0; i < n; i++)
                {
                    int j = (int)(key[i] / 1_000_000L), g = (int)(key[i] % 1_000_000L);
                    if (j < 0 || j >= cnt) throw new InvalidDataException("host row for job " + j);
                    var rw = rows[j];
                    rw.Key.Add(spec[j] * 1_000_000L + off[j] + g); rw.Actor.Add(actor[i]); rw.Act.Add(act[i]); rw.Lp.Add(lp[i]); rw.V.Add(v[i]);
                    rw.Nnz.Add(nnz[i]); Append(rw.Col, col.AsSpan(p, nnz[i])); Append(rw.Val, val.AsSpan(p, nnz[i]));
                    Append(rw.Mask, mask.AsSpan(i * mb, mb));
                    p += nnz[i];
                }
            }
            for (int j = 0; j < cnt; j++)
                slot[j]?.Inbox.Add((new Frame
                {
                    N = 0, NRes = 0, Done = true, Meta = [], Nnz = [], Off = [0], Col = [], Val = [], Mask = [], Res = [],
                    HostRes = res[j], HostRows = rows?[j],
                }, null));
        }

        public void Fail(Exception e)
        {
            lock (this)
            {
                if (Dead) return;
                Dead = true;
            }
            Log($"GPU host {Name} lost: {e.GetType().Name}: {e.Message}");
            try { Tcp.Close(); } catch { }
            q.CompleteAdding();
            lock (remoteIdle) remoteIdle.RemoveAll(w => w.Host == this);
            foreach (var w in Slots) w.Inbox.Add((null, e));
        }
    }

    /// <summary>A GPU host slot's next frame: the Done frame of its job, when the host sends it.</summary>
    static Frame HostFrame(W w)
    {
        var (f, e) = w.Inbox.Take();
        if (e != null) throw new IOException("GPU host connection lost: " + e.Message, e);
        return f;
    }

    /// <summary>After the hello of a GPU host with n slots: its slots join the pool.</summary>
    static void JoinHost(TcpClient c, NetworkStream ns, string name, string who, int n)
    {
        ns.ReadTimeout = Timeout.Infinite; ns.WriteTimeout = 120_000;
        var h = new HostConn { Tcp = c, Ns = ns, Name = name };
        h.Slots = Enumerable.Range(0, n).Select(i => new W
        {
            Remote = true, Name = $"{name}/gpu{i}", Tcp = c, Host = h, HostSlot = i,
            Inbox = new BlockingCollection<(Frame, Exception)>(),
        }).ToArray();
        h.Start();
        int count;
        lock (remoteIdle) { remoteIdle.AddRange(h.Slots); count = remoteIdle.Count; }
        Log($"GPU host {who} joined with {n} slots ({count} remote slots waiting for the next call)");
    }

    /// <summary>Nets kept loaded between calls (YOMI_HUB_KEEP_NETS, else by the GPU's memory: 8 from 10 GB, 5 from
    /// 6 GB, else 3; each takes its weights and its recorded graphs, about 100 MB).</summary>
    static int KeepNets()
    {
        if (int.TryParse(Environment.GetEnvironmentVariable("YOMI_HUB_KEEP_NETS"), out var kn)) return kn;
        if (keepNetsAuto == 0)
        {
            long total = 0;
            try { total = Cuda.MemInfo().total; } catch { }
            keepNetsAuto = total == 0 || total >= 10L << 30 ? 8 : total >= 6L << 30 ? 5 : 3;
        }
        return keepNetsAuto;
    }
    static int keepNetsAuto;
}
