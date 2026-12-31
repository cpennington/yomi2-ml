using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// The per-batch work of selfplay-hub on the GPU: a batch's frames go up as they arrive (CSR features and the byte
/// masks, concatenated in pinned buffers); each net gathers its rows from them (GpuMlp.EnqueueGather); then one thread
/// per row masks, draws and scores the action, so only the pick, log-probability and value per row come back, plus
/// the learner rows' masks packed to bits for the rows file.
/// </summary>
public sealed unsafe class HubBatch : IDisposable
{
    // sample: as the CPU loop it replaces (legal actions in action order, first maximum for the argmax, inverse CDF
    // over the legal actions skipping zero probabilities, logp = lg[pick] - max - log z, value tanh), in single
    // precision (double is slow on consumer GPUs) with a warp per row.
    // Uniform draws: splitmix64 of the call's seed and a running row counter.
    const string Src = @"
__device__ double uniform(unsigned long long seed, unsigned long long ctr) {
    unsigned long long z = seed * 0x9E3779B97F4A7C15ull + ctr + 0x632BE59BD9B4E019ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
#define FULL 0xffffffffu
// one warp per row: lanes take actions lane, lane + 32, ...
extern ""C"" __global__ void sample(const float* out, int na, int n, const int* idx, const unsigned char* mask, int greedy,
                                   const unsigned long long* prm, int ni, int* pick, float* lp, float* v) {
    int lane = threadIdx.x & 31; int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; if (j >= n) return;
    const float* lg = out + (long long)j * (na + 1);
    int g = idx[j]; if (g < 0) return;   // padding row (a graph replays a fixed row count)
    unsigned long long seed = prm[0], ctr = prm[1 + ni];
    const unsigned char* m = mask + (long long)g * na;
    // first maximum over legal actions (ties to the lowest action, as a strict > scan in order)
    float mx = __int_as_float(0xff800000); int arg = 0x7fffffff;
    for (int a = lane; a < na; a += 32) if (m[a] != 0 && lg[a] > mx) { mx = lg[a]; arg = a; }
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(FULL, mx, o); int oa = __shfl_xor_sync(FULL, arg, o);
        if (om > mx || (om == mx && oa < arg)) { mx = om; arg = oa; }
    }
    int pk; float logp;
    if (arg == 0x7fffffff) { pk = 0; logp = 0; }   // nothing legal maps to an action: the worker picks
    else {
        float z = 0;
        for (int a = lane; a < na; a += 32) if (m[a] != 0) z += expf(lg[a] - mx);
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(FULL, z, o);
        if (greedy) pk = arg;
        else {
            // inverse CDF in action order, 32 actions at a time: the first legal action whose running sum reaches u
            float u = (float)uniform(seed, ctr + j) * z, acc = 0; pk = arg;
            for (int base = 0; base < na; base += 32) {
                int a = base + lane;
                float p = (a < na && m[a] != 0) ? expf(lg[a] - mx) : 0.f, c = p;
                for (int o = 1; o < 32; o <<= 1) { float t = __shfl_up_sync(FULL, c, o); if (lane >= o) c += t; }
                unsigned hit = __ballot_sync(FULL, p > 0 && acc + c >= u);
                if (hit) { pk = base + __ffs(hit) - 1; break; }
                acc += __shfl_sync(FULL, c, 31);
            }
        }
        logp = lg[pk] - mx - logf(z);
    }
    if (lane == 0) { pick[g] = pk; lp[g] = logp; v[g] = tanhf(lg[na]); }
}
extern ""C"" __global__ void stamp(int* flag, int value) { *(volatile int*)flag = value; }
extern ""C"" __global__ void packbits(const int* idx, const unsigned char* mask, int na, int mb, int n, unsigned char* bits) {
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n * mb) return;
    int j = t / mb, bi = t % mb; const unsigned char* m = mask + (long long)idx[j] * na;
    unsigned char b = 0;
    for (int bit = 0; bit < 8; bit++) { int a = bi * 8 + bit; if (a < na && m[a] != 0) b |= (unsigned char)(0x80 >> bit); }
    bits[t] = b;
}";
    static IntPtr fSample, fPack, fStamp;
    readonly IntPtr stream; readonly int na, mb;
    int capRows, capNets; long capIn, capOut;
    /// <summary>Changes whenever a device buffer moves (recorded graphs hold their addresses).</summary>
    public int Gen { get; private set; }
    public int CapRows => capRows;
    // Two blocks, each pinned on the host with a copy on the device of the same layout, so a batch goes up in one copy and its
    // answers come back in one (2026-12-27: six and four before; every call into the driver costs the hub's thread about
    // 25 us beside the update, more than the bytes do). In the input block all but the features sit at fixed places for
    // a given capacity, as recorded graphs hold their addresses:
    //   Off[2] | Prm[1 + nets] | Idx[nets * rows] | Row[rows + 1] | Mask[rows * na] | Col[nnz] | Val[nnz]
    // Col and Val follow the batch's last mask, and Off says where (bytes from the block's start; the gather kernel reads
    // it). Output block: Pick[rows] | Lp[rows] | V[rows] | Bits[rows * mb].
    byte* hIn, hOut; IntPtr dIn, dOutBlock;
    long* Off; public ulong* Prm;   // Prm: seed, then per net the running draw count before its rows
    public int* Row; public ushort* Col; public float* Val; public byte* Mask; public int* Idx;   // inputs
    public int* Pick; public float* Lp; public float* V; public byte* Bits;                        // outputs
    IntPtr Dev(void* h) => dIn + (nint)((byte*)h - hIn);
    IntPtr DevOut(void* h) => dOutBlock + (nint)((byte*)h - hOut);

    /// <summary>The input block, whose first two numbers say where the batch's features are (GpuMlp.EnqueueGather).</summary>
    public IntPtr DIn => dIn;
    public IntPtr DRow => Dev(Row);
    /// <summary>Net ni's rows: Idx[ni * CapRows + j] is the batch row of its row j (-1: padding).</summary>
    public IntPtr DIdx(int ni) => Dev(Idx) + (nint)(4L * ni * capRows);

    public HubBatch(int na, IntPtr stream, string arch)
    {
        this.na = na; this.stream = stream; mb = (na + 7) / 8;
        if (fSample == IntPtr.Zero)
        {
            var mod = Cuda.Module(Src, arch);
            fSample = Cuda.Function(mod, "sample"); fPack = Cuda.Function(mod, "packbits"); fStamp = Cuda.Function(mod, "stamp");
        }
    }

    /// <summary>Buffers of a hub that runs its networks on the CPU (CpuMlp): plain memory, no device copies.</summary>
    public HubBatch(int na) { this.na = na; mb = (na + 7) / 8; Cpu = true; }
    public bool Cpu { get; }

    static long Up(long bytes) => (bytes + 63) & ~63L;

    void Block(ref byte* h, ref IntPtr d, long bytes)
    {
        FreeBlock(ref h, ref d);
        if (Cpu) { h = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64); return; }
        h = (byte*)Cuda.MallocHost(bytes); d = Cuda.Malloc(bytes);
    }

    void FreeBlock(ref byte* h, ref IntPtr d)
    {
        if (h == null) return;
        if (Cpu) NativeMemory.AlignedFree(h); else { Cuda.FreeHost((IntPtr)h); Cuda.Free(d); }
        h = null; d = IntPtr.Zero;
    }

    /// <summary>Room for a batch of rows rows with nnz features in all, and the places of its features (call before
    /// filling the host buffers). atLeast: rows to make room for in any case, so the buffers seldom move.</summary>
    public void Ensure(int rows, int nnz, int nets, int atLeast)
    {
        int most = Math.Max(rows, atLeast);
        if (most > capRows || nets > capNets)
        {
            if (most > capRows) capRows = Math.Max(most, capRows * 2);
            capNets = Math.Max(nets, capNets); capIn = 0;   // everything moves
            capOut = Up(4L * capRows) * 3 + (long)capRows * mb;
            Block(ref hOut, ref dOutBlock, capOut);
            Pick = (int*)hOut; Lp = (float*)(hOut + Up(4L * capRows)); V = (float*)(hOut + 2 * Up(4L * capRows)); Bits = hOut + 3 * Up(4L * capRows);
        }
        long prm = 16, idx = Up(prm + 8L * (1 + capNets)), row = Up(idx + 4L * capNets * capRows), mask = Up(row + 4L * (capRows + 1));
        long need = Up(mask + (long)capRows * na) + Up(2L * nnz) + 4L * nnz;
        if (need > capIn)
        {
            capIn = need + 6L * nnz;   // room for twice the features
            Block(ref hIn, ref dIn, capIn); Gen++;
            Off = (long*)hIn; Prm = (ulong*)(hIn + prm); Idx = (int*)(hIn + idx); Row = (int*)(hIn + row); Mask = hIn + mask;
        }
        Off[0] = Up(mask + (long)rows * na); Off[1] = Off[0] + Up(2L * nnz);
        Col = (ushort*)(hIn + Off[0]); Val = (float*)(hIn + Off[1]);
    }

    /// <summary>Copy the filled inputs of nnz features (and all before them) to the GPU.</summary>
    public void Upload(int nnz) => Cuda.H2D(dIn, (IntPtr)hIn, Off[1] + 4L * nnz, stream);

    /// <summary>Pick, log-probability and value for n rows of net ni's output (its row j is batch row Idx[ni * CapRows
    /// + j]); the results go to that batch row. Draws use Prm: the seed and the net's running row count.</summary>
    public void Sample(IntPtr dOut, int n, int ni, bool greedy, IntPtr on = default)
    {
        IntPtr a0 = dOut, a3 = DIdx(ni), a4 = Dev(Mask), a6 = Dev(Prm), a8 = DevOut(Pick), a9 = DevOut(Lp), a10 = DevOut(V);
        int a1 = na, a2 = n, a5 = greedy ? 1 : 0, a7 = ni;
        Cuda.Launch(fSample, (uint)((32L * n + 127) / 128), 128, on == IntPtr.Zero ? stream : on, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3),
                    (IntPtr)(&a4), (IntPtr)(&a5), (IntPtr)(&a6), (IntPtr)(&a7), (IntPtr)(&a8), (IntPtr)(&a9), (IntPtr)(&a10));
    }

    /// <summary>The masks of net ni's first n rows packed to bits (most significant first), in that order.</summary>
    public void Pack(int n, int ni)
    {
        int tot = n * mb;
        IntPtr a0 = DIdx(ni), a1 = Dev(Mask), a5 = DevOut(Bits); int a2 = na, a3 = mb, a4 = n;
        Cuda.Launch(fPack, (uint)((tot + 255) / 256), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3),
                    (IntPtr)(&a4), (IntPtr)(&a5));
    }

    // YOMI_HUB_FLAG=1 (2026-12-31, speed): the GPU writes a number into pinned host memory when a batch is done, and the hub's thread watches it. Waiting on an event goes through the driver, whose
    // locks the update's thread holds while it launches its own work. Flags[0]: the end, Flags[16]: the start of a timed batch.
    public static readonly bool Flagged = Environment.GetEnvironmentVariable("YOMI_HUB_FLAG") == "1";
    int* flags; int stamps;
    /// <summary>Queues the write of a new number at place at (0 or 16); returns the number.</summary>
    public int Stamp(int at)
    {
        if (flags == null) { flags = (int*)Cuda.MallocHost(128); new Span<int>(flags, 32).Clear(); }
        IntPtr a0 = (IntPtr)(flags + at); int a1 = ++stamps;
        Cuda.Launch(fStamp, 1, 1, stream, (IntPtr)(&a0), (IntPtr)(&a1)); return a1;
    }
    /// <summary>Watches place at until the number is there, for at most ms; the time it was seen (Stopwatch ticks), 0 if it was not.</summary>
    public long Watch(int at, int value, double ms)
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp(), end = t0 + (long)(ms / 1000 * System.Diagnostics.Stopwatch.Frequency);
        while (true)
        {
            bool there = Volatile.Read(ref flags[at]) == value; long t = System.Diagnostics.Stopwatch.GetTimestamp();
            if (there) return t;
            if (t > end) return 0;
            Thread.SpinWait(10);
        }
    }

    /// <summary>Copy back picks, log-probabilities and values, and the packed masks of bitRows rows.</summary>
    public void Download(int bitRows) => Cuda.D2H((IntPtr)hOut, dOutBlock, Bits - hOut + (long)bitRows * mb, stream);

    // ---- the same work without a GPU: the network, the draw and the packed masks, on the host buffers

    /// <summary>Net ni's first n rows: the forward pass, then sample's pick, log-probability and value per row.</summary>
    public void CpuRun(CpuMlp net, int n, int ni, int limit, bool greedy)
    {
        int* idx = Idx + (long)ni * capRows; float* o = net.Run(n, Row, Col, Val, idx, limit);
        ulong seed = Prm[0], ctr = Prm[1 + ni]; long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        CpuBlas.Rows(n, (r0, r1) =>
        {
        for (int j = r0; j < r1; j++)
        {
            float* lg = o + (long)j * (na + 1); int g = idx[j]; byte* m = Mask + (long)g * na;
            float mx = float.NegativeInfinity; int arg = -1;
            for (int a = 0; a < na; a++) if (m[a] != 0 && lg[a] > mx) { mx = lg[a]; arg = a; }
            V[g] = MathF.Tanh(lg[na]);
            if (arg < 0) { Pick[g] = 0; Lp[g] = 0; continue; }   // nothing legal maps to an action: the worker picks
            float z = 0; int pk = arg;
            for (int a = 0; a < na; a++) if (m[a] != 0) z += MathF.Exp(lg[a] - mx);
            if (!greedy)
            {
                float u = (float)Uniform(seed, ctr + (ulong)j) * z, acc = 0;
                for (int a = 0; a < na; a++)
                {
                    if (m[a] == 0) continue;
                    float p = MathF.Exp(lg[a] - mx); acc += p;
                    if (p > 0 && acc >= u) { pk = a; break; }
                }
            }
            Pick[g] = pk; Lp[g] = lg[pk] - mx - MathF.Log(z);
        }
        });
        TSample += CpuMlp.Lap(ref t0);
    }
    /// <summary>Seconds since the start spent drawing actions on the CPU.</summary>
    public static double TSample;

    static double Uniform(ulong seed, ulong ctr)
    {
        ulong z = seed * 0x9E3779B97F4A7C15ul + ctr + 0x632BE59BD9B4E019ul;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul; z = (z ^ (z >> 27)) * 0x94D049BB133111EBul; z ^= z >> 31;
        return (z >> 11) * (1.0 / 9007199254740992.0);
    }

    /// <summary>As Pack.</summary>
    public void CpuPack(int n, int ni)
    {
        int* idx = Idx + (long)ni * capRows;
        for (int j = 0; j < n; j++)
        {
            byte* m = Mask + (long)idx[j] * na, o = Bits + (long)j * mb;
            new Span<byte>(o, mb).Clear();
            for (int a = 0; a < na; a++) if (m[a] != 0) o[a >> 3] |= (byte)(0x80 >> (a & 7));
        }
    }

    public void Dispose()
    {
        FreeBlock(ref hIn, ref dIn); FreeBlock(ref hOut, ref dOutBlock);
        capRows = capNets = 0; capIn = capOut = 0;
        if (flags != null) { Cuda.FreeHost((IntPtr)flags); flags = null; }
    }
}
