using System.Runtime.InteropServices;

namespace Yomi.Headless;

/// <summary>
/// Minimal CUDA access for running the policy network in this process: the CUDA runtime (memory, streams), cuBLAS
/// (fp32 GEMM) and NVRTC + the driver API (three small kernels), all loaded from a folder of CUDA DLLs, by default
/// the CUDA 13 libraries that ship with torch in .venv (no separate install). One thread uses it.
/// </summary>
public static unsafe class Cuda
{
    static IntPtr rt, blas, rtc, drv;
    static readonly Dictionary<string, Delegate> fns = new();

    public static void Load(string dir)
    {
        if (rt != IntPtr.Zero) return;
        // dependencies of cuBLAS (cublasLt) resolve from the same folder
        SetDllDirectory(dir);
        rt = NativeLibrary.Load(Path.Combine(dir, Find(dir, "cudart64_")));
        blas = NativeLibrary.Load(Path.Combine(dir, Find(dir, "cublas64_")));
        rtc = NativeLibrary.Load(Path.Combine(dir, Find(dir, "nvrtc64_")));
        drv = NativeLibrary.Load("nvcuda.dll");
        // the calls made per batch, as plain function pointers (no delegate lookup or marshalling stub per call)
        pMemcpy = (delegate* unmanaged<IntPtr, IntPtr, nuint, int, IntPtr, int>)NativeLibrary.GetExport(rt, "cudaMemcpyAsync");
        pMemset = (delegate* unmanaged<IntPtr, int, nuint, IntPtr, int>)NativeLibrary.GetExport(rt, "cudaMemsetAsync");
        pSync = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(rt, "cudaStreamSynchronize");
        pEvRecord = (delegate* unmanaged<IntPtr, IntPtr, int>)NativeLibrary.GetExport(rt, "cudaEventRecord");
        pEvSync = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(rt, "cudaEventSynchronize");
        pEvQuery = (delegate* unmanaged<IntPtr, int>)NativeLibrary.GetExport(rt, "cudaEventQuery");
        pGraphLaunch = (delegate* unmanaged<IntPtr, IntPtr, int>)NativeLibrary.GetExport(rt, "cudaGraphLaunch");
        pSgemm = (delegate* unmanaged<IntPtr, int, int, int, int, int, float*, IntPtr, int, IntPtr, int, float*, IntPtr, int, int>)
                 NativeLibrary.GetExport(blas, "cublasSgemm_v2");
        pLaunch = (delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, IntPtr*, IntPtr, int>)
                  NativeLibrary.GetExport(drv, "cuLaunchKernel");
    }

    static delegate* unmanaged<IntPtr, IntPtr, nuint, int, IntPtr, int> pMemcpy;
    static delegate* unmanaged<IntPtr, int, nuint, IntPtr, int> pMemset;
    static delegate* unmanaged<IntPtr, int> pSync, pEvSync, pEvQuery;
    static delegate* unmanaged<IntPtr, IntPtr, int> pEvRecord, pGraphLaunch;
    static delegate* unmanaged<IntPtr, int, int, int, int, int, float*, IntPtr, int, IntPtr, int, float*, IntPtr, int, int> pSgemm;
    static delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, IntPtr*, IntPtr, int> pLaunch;

    [DllImport("kernel32", CharSet = CharSet.Unicode)] static extern bool SetDllDirectory(string path);

    static string Find(string dir, string prefix) =>
        Path.GetFileName(Directory.GetFiles(dir, prefix + "*.dll").OrderBy(f => f.Length).First());

    static T F<T>(IntPtr lib, string name) where T : Delegate
    {
        if (!fns.TryGetValue(name, out var d))
            fns[name] = d = Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(lib, name));
        return (T)d;
    }

    static void Check(int e, string what) { if (e != 0) throw new InvalidOperationException($"{what} failed: {e}"); }

    // --- runtime
    delegate int dMalloc(out IntPtr p, nuint bytes);
    delegate int dFree(IntPtr p);
    delegate int dMemcpyAsync(IntPtr dst, IntPtr src, nuint bytes, int kind, IntPtr stream);
    delegate int dMemsetAsync(IntPtr p, int v, nuint bytes, IntPtr stream);
    delegate int dStreamCreate(out IntPtr s);
    delegate int dStreamSync(IntPtr s);
    delegate int dMallocHost(out IntPtr p, nuint bytes);
    delegate int dFreeHost(IntPtr p);

    public static IntPtr Malloc(long bytes) { using var _ = Alone(); Check(F<dMalloc>(rt, "cudaMalloc")(out var p, (nuint)bytes), "cudaMalloc"); return p; }
    public static IntPtr MallocHost(long bytes) { using var _ = Alone(); Check(F<dMallocHost>(rt, "cudaMallocHost")(out var p, (nuint)bytes), "cudaMallocHost"); return p; }
    public static void Free(IntPtr p) { using var _ = Alone(); F<dFree>(rt, "cudaFree")(p); }
    public static void FreeHost(IntPtr p) { using var _ = Alone(); F<dFreeHost>(rt, "cudaFreeHost")(p); }

    // One recorder at a time (2026-12-27): inside the trainer's process the hub shares its CUDA context, and while one side records a graph, a context-wide call of the other
    // fails with error 900 (job 1229l). Both take this semaphore around their recordings and around allocating and freeing; the trainer's side is python/capture_lock.py.
    static Semaphore context;
    /// <summary>Milliseconds waited for the semaphore, all threads (for the hub's log of slow net loads).</summary>
    public static long AloneMs;
    [ThreadStatic] static int alone;
    /// <summary>Called before the in-process hub starts: makes the semaphore the trainer opens by name. A hub process of its own has none.</summary>
    public static void ShareContext()
    {
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("YOMI_CAPTURE_LOCK") != "0") context = new Semaphore(1, 1, $"Local\\yomi-cuda-{Environment.ProcessId}");
    }
    /// <summary>Holds the semaphore until disposed; a thread that has it may take it again.</summary>
    public static AloneScope Alone() { if (context != null && alone++ == 0 && !context.WaitOne(0)) { long t = Environment.TickCount64; context.WaitOne(); Interlocked.Add(ref AloneMs, Environment.TickCount64 - t); } return default; }
    public readonly struct AloneScope : IDisposable { public void Dispose() { if (context != null && --alone == 0) context.Release(); } }
    public static void H2D(IntPtr dst, IntPtr src, long bytes, IntPtr s) => Check(pMemcpy(dst, src, (nuint)bytes, 1, s), "H2D");
    public static void D2H(IntPtr dst, IntPtr src, long bytes, IntPtr s) => Check(pMemcpy(dst, src, (nuint)bytes, 2, s), "D2H");
    public static void Memset(IntPtr p, long bytes, IntPtr s) => Check(pMemset(p, 0, (nuint)bytes, s), "memset");
    delegate int dStreamCreatePrio(out IntPtr s, uint flags, int priority);
    delegate int dPrioRange(out int least, out int greatest);
    /// <summary>YOMI_HUB_STREAM_PRIORITY=top (2026-12-27, speed): the hub's streams are created non-blocking at the
    /// device's highest priority, so inside the trainer's process (YOMI_HUB_INPROC) its kernels run ahead of the
    /// update's. Non-blocking too, since torch's work there goes to the legacy default stream.
    /// YOMI_HUB_STREAM_PRIORITY=normal: non-blocking at the default priority (the in-process hub without priority).</summary>
    static readonly string StreamPriority = Environment.GetEnvironmentVariable("YOMI_HUB_STREAM_PRIORITY");
    public static IntPtr Stream()
    {
        if (StreamPriority is "top" or "normal")
        {
            int prio = 0;
            if (StreamPriority == "top") Check(F<dPrioRange>(rt, "cudaDeviceGetStreamPriorityRange")(out _, out prio), "cudaDeviceGetStreamPriorityRange");
            Check(F<dStreamCreatePrio>(rt, "cudaStreamCreateWithPriority")(out var ps, 1, prio), "stream");
            return ps;
        }
        Check(F<dStreamCreate>(rt, "cudaStreamCreate")(out var s), "stream"); return s;
    }
    public static void Sync(IntPtr s) => Check(pSync(s), "sync");

    // graphs: a stream's work recorded once and replayed with one launch
    delegate int dBeginCapture(IntPtr s, int mode);
    delegate int dEndCapture(IntPtr s, out IntPtr graph);
    delegate int dInstantiate(out IntPtr exec, IntPtr graph, ulong flags);
    delegate int dGraphDestroy(IntPtr g);
    public static void BeginCapture(IntPtr s) => Check(F<dBeginCapture>(rt, "cudaStreamBeginCapture")(s, 2), "cudaStreamBeginCapture");   // relaxed
    public static IntPtr EndCapture(IntPtr s)
    {
        Check(F<dEndCapture>(rt, "cudaStreamEndCapture")(s, out var g), "cudaStreamEndCapture");
        Check(F<dInstantiate>(rt, "cudaGraphInstantiate")(out var e, g, 0), "cudaGraphInstantiate");
        F<dGraphDestroy>(rt, "cudaGraphDestroy")(g);
        return e;
    }
    delegate int dStreamWaitEvent(IntPtr s, IntPtr e, uint flags);
    public static void StreamWaitEvent(IntPtr s, IntPtr e) => Check(F<dStreamWaitEvent>(rt, "cudaStreamWaitEvent")(s, e, 0), "cudaStreamWaitEvent");
    public static void GraphLaunch(IntPtr exec, IntPtr s) => Check(pGraphLaunch(exec, s), "cudaGraphLaunch");
    public static void GraphExecDestroy(IntPtr exec) { using var _ = Alone(); F<dGraphDestroy>(rt, "cudaGraphExecDestroy")(exec); }

    // events: a point in a stream's work to wait for or poll
    delegate int dEventCreate(out IntPtr e, uint flags);
    public static IntPtr Event() { Check(F<dEventCreate>(rt, "cudaEventCreateWithFlags")(out var e, 2), "event"); return e; }   // timing off
    /// <summary>An event with timing on, for TimedMs (sampled GPU timings in the hub's profile).</summary>
    public static IntPtr TimedEvent() { Check(F<dEventCreate>(rt, "cudaEventCreateWithFlags")(out var e, 0), "event"); return e; }
    delegate int dEventElapsed(out float ms, IntPtr a, IntPtr b);
    static dEventElapsed evElapsed;
    /// <summary>Milliseconds of GPU timeline between two recorded, completed timing events.</summary>
    public static float TimedMs(IntPtr a, IntPtr b) { evElapsed ??= F<dEventElapsed>(rt, "cudaEventElapsedTime"); Check(evElapsed(out var ms, a, b), "cudaEventElapsedTime"); return ms; }
    public static void EventRecord(IntPtr e, IntPtr s) => Check(pEvRecord(e, s), "cudaEventRecord");
    public static void EventSync(IntPtr e) => Check(pEvSync(e), "cudaEventSynchronize");
    /// <summary>True once the work before the event's record has finished.</summary>
    public static bool EventDone(IntPtr e)
    {
        int r = pEvQuery(e);
        if (r == 600) return false;   // cudaErrorNotReady
        Check(r, "cudaEventQuery"); return true;
    }

    // --- cuBLAS
    delegate int dBlasCreate(out IntPtr h);
    delegate int dBlasSetStream(IntPtr h, IntPtr s);
    delegate int dBlasSetWorkspace(IntPtr h, IntPtr p, nuint bytes);
    delegate int dBlasSetMathMode(IntPtr h, int mode);

    /// <summary>YOMI_HUB_TF32=1: the GEMMs run on tensor cores in TF32 (10-bit mantissa inputs, fp32 accumulate), as
    /// the trainer's update does. Much faster, but not the same numbers as fp32, so not the same games.</summary>
    public static readonly bool Tf32 = Environment.GetEnvironmentVariable("YOMI_HUB_TF32") == "1";
    delegate int dSgemm(IntPtr h, int ta, int tb, int m, int n, int k, float* alpha, IntPtr A, int lda, IntPtr B, int ldb, float* beta, IntPtr C, int ldc);

    public static IntPtr Blas(IntPtr stream)
    {
        Check(F<dBlasCreate>(blas, "cublasCreate_v2")(out var h), "cublasCreate");
        Check(F<dBlasSetStream>(blas, "cublasSetStream_v2")(h, stream), "cublasSetStream");
        if (Tf32) Check(F<dBlasSetMathMode>(blas, "cublasSetMathMode")(h, 3), "cublasSetMathMode");   // CUBLAS_TF32_TENSOR_OP_MATH
        // a fixed workspace, so GEMMs recorded into graphs allocate nothing
        long ws = 32L << 20;
        Check(F<dBlasSetWorkspace>(blas, "cublasSetWorkspace_v2")(h, Malloc(ws), (nuint)ws), "cublasSetWorkspace");
        return h;
    }

    /// <summary>Row-major Y[n, out] = X[n, in] * W[out, in]^T (torch Linear layout), fp32.</summary>
    public static void Linear(IntPtr h, IntPtr X, IntPtr W, IntPtr Y, int n, int inF, int outF, bool accumulate = false)
    {
        float al = 1, be = accumulate ? 1 : 0;
        // column-major view: Y^T[out, n] = W_cm^T [out, in] * X^T [in, n]; W row-major [out,in] is col-major [in,out]
        Check(pSgemm(h, 1, 0, outF, n, inF, &al, W, inF, X, inF, &be, Y, outF), "sgemm");
    }

    // --- NVRTC + driver API for the small kernels
    delegate int dRtcCreate(out IntPtr prog, string src, string name, int nh, IntPtr h, IntPtr n);
    delegate int dRtcCompile(IntPtr prog, int n, IntPtr[] opts);
    delegate int dRtcSize(IntPtr prog, out nuint size);
    delegate int dRtcGet(IntPtr prog, byte[] buf);
    delegate int dCuInit(int flags);
    delegate int dModLoad(out IntPtr mod, byte[] image);
    delegate int dModFn(out IntPtr fn, IntPtr mod, string name);
    delegate int dLaunch(IntPtr f, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shm, IntPtr stream, IntPtr* args, IntPtr extra);

    public static IntPtr Module(string src, string arch)
    {
        Check(F<dRtcCreate>(rtc, "nvrtcCreateProgram")(out var prog, src, "k.cu", 0, IntPtr.Zero, IntPtr.Zero), "nvrtcCreateProgram");
        var opt = Marshal.StringToHGlobalAnsi("--gpu-architecture=" + arch);
        int e = F<dRtcCompile>(rtc, "nvrtcCompileProgram")(prog, 1, [opt]);
        Marshal.FreeHGlobal(opt);
        if (e != 0)
        {
            F<dRtcSize>(rtc, "nvrtcGetProgramLogSize")(prog, out var ls); var log = new byte[(int)ls];
            F<dRtcGet>(rtc, "nvrtcGetProgramLog")(prog, log);
            throw new InvalidOperationException("nvrtc: " + System.Text.Encoding.ASCII.GetString(log));
        }
        Check(F<dRtcSize>(rtc, "nvrtcGetPTXSize")(prog, out var n), "ptx size");
        var ptx = new byte[(int)n];
        Check(F<dRtcGet>(rtc, "nvrtcGetPTX")(prog, ptx), "ptx");
        Check(F<dCuInit>(drv, "cuInit")(0), "cuInit");
        Check(F<dModLoad>(drv, "cuModuleLoadData")(out var mod, ptx), "cuModuleLoadData");
        return mod;
    }

    public static IntPtr Function(IntPtr mod, string name)
    {
        Check(F<dModFn>(drv, "cuModuleGetFunction")(out var f, mod, name), "cuModuleGetFunction " + name);
        return f;
    }

    public static void Launch(IntPtr f, uint blocks, uint threads, IntPtr stream, params IntPtr[] argPtrs)
    {
        fixed (IntPtr* a = argPtrs)
            Check(pLaunch(f, blocks, 1, 1, threads, 1, 1, 0, stream, a, IntPtr.Zero), "cuLaunchKernel");
    }

    /// <summary>YOMI_CUDA_DIR, else a "cuda" folder next to dumps/ (the laptop package), else torch's in .venv.</summary>
    public static string DefaultDir(string repoRoot) =>
        Environment.GetEnvironmentVariable("YOMI_CUDA_DIR") is { Length: > 0 } d ? d
        : Directory.Exists(Path.Combine(repoRoot, "cuda")) ? Path.Combine(repoRoot, "cuda")
        : Path.Combine(repoRoot, ".venv", "Lib", "site-packages", "torch", "lib");

    delegate int dDeviceGet(out int dev, int ordinal);
    delegate int dDeviceAttr(out int v, int attr, int dev);
    delegate int dRtcArchs(int[] archs);
    delegate int dRtcNumArchs(out int n);
    delegate int dMemGetInfo(out nuint free, out nuint total);

    /// <summary>The device's compute capability as major * 10 + minor (75 for a GTX 1650 Ti, 120 for an RTX 50xx).</summary>
    public static int DeviceCapability()
    {
        Check(F<dCuInit>(drv, "cuInit")(0), "cuInit");
        Check(F<dDeviceGet>(drv, "cuDeviceGet")(out var dev, 0), "cuDeviceGet");
        Check(F<dDeviceAttr>(drv, "cuDeviceGetAttribute")(out var major, 75, dev), "compute capability");   // ..._MAJOR
        Check(F<dDeviceAttr>(drv, "cuDeviceGetAttribute")(out var minor, 76, dev), "compute capability");   // ..._MINOR
        return major * 10 + minor;
    }

    /// <summary>The NVRTC target for this device: its own compute capability, or the newest NVRTC knows below it (the
    /// driver compiles the PTX for the device), so one build runs on any NVIDIA GPU this CUDA supports.</summary>
    public static string DeviceArch()
    {
        int cc = DeviceCapability();
        Check(F<dRtcNumArchs>(rtc, "nvrtcGetNumSupportedArchs")(out var n), "nvrtcGetNumSupportedArchs");
        var archs = new int[n];
        Check(F<dRtcArchs>(rtc, "nvrtcGetSupportedArchs")(archs), "nvrtcGetSupportedArchs");
        var ok = archs.Where(a => a <= cc).ToList();
        if (ok.Count == 0) throw new InvalidOperationException($"this GPU (compute capability {cc / 10}.{cc % 10}) is older than this CUDA supports ({archs.Min() / 10}.{archs.Min() % 10} and up)");
        return $"compute_{ok.Max()}";
    }

    /// <summary>Free and total device memory in bytes (creates the context if there is none).</summary>
    public static (long free, long total) MemInfo()
    {
        Check(F<dMemGetInfo>(rt, "cudaMemGetInfo")(out var f, out var t), "cudaMemGetInfo");
        return ((long)f, (long)t);
    }
}

/// <summary>
/// The trainer's Net (python/full_selfplay.py) on the GPU: Linear+ReLU layers, then the policy and value heads,
/// fp32 like torch's default (no TF32). Input rows arrive sparse (CSR); output per row is NA logits and the raw
/// value (before tanh), copied back to the host for masking and sampling.
/// </summary>
public sealed unsafe class GpuMlp : HubNet
{
    const string Src = @"
extern ""C"" __global__ void scatter(const int* rowptr, const int* col, const float* val, float* x, int n, int nf) {
    int r = blockIdx.x; if (r >= n) return;
    for (int i = rowptr[r] + threadIdx.x; i < rowptr[r + 1]; i += blockDim.x) x[(long long)r * nf + col[i]] = val[i];
}
extern ""C"" __global__ void gather(const int* rowptr, const unsigned char* block, const int* idx, float* x,
                                   int n, int nf, int limit) {
    int j = blockIdx.x; if (j >= n) return; int g = idx[j]; if (g < 0) return;   // padding row
    const long long* off = (const long long*)block;   // where this batch's columns and values are (HubBatch)
    const unsigned short* col = (const unsigned short*)(block + off[0]); const float* val = (const float*)(block + off[1]);
    for (int i = rowptr[g] + threadIdx.x; i < rowptr[g + 1]; i += blockDim.x) {
        int c = col[i]; if (limit > 0 && c >= limit) continue;
        x[(long long)j * nf + c] = val[i];
    }
}
// the first layer from a row's features themselves (YOMI_HUB_SPARSE_FIRST): y[r] = sum over its features of value * the column's weights, T = W transposed
extern ""C"" __global__ void first_sparse(const int* rowptr, const unsigned char* block, const int* idx, const float* T, float* y, int n, int out, int limit) {
    int j = blockIdx.x; if (j >= n) return; int g = idx[j]; if (g < 0) return;   // padding row
    const long long* off = (const long long*)block;
    const unsigned short* col = (const unsigned short*)(block + off[0]); const float* val = (const float*)(block + off[1]);
    int i0 = rowptr[g], i1 = rowptr[g + 1];
    for (int o = threadIdx.x; o < out; o += blockDim.x) {
        float acc = 0.f;
        for (int i = i0; i < i1; i++) { int c = col[i]; if (limit > 0 && c >= limit) continue; acc += val[i] * T[(long long)c * out + o]; }
        y[(long long)j * out + o] = acc;
    }
}
extern ""C"" __global__ void transpose(const float* W, float* T, int rows, int cols) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)rows * cols) return;
    int c = (int)(i / rows), r = (int)(i % rows); T[i] = W[(long long)r * cols + c];
}
extern ""C"" __global__ void act_add(const float* x, float* out, const float* u, const float* G, int n, int nf, int na,
                                    int nr, int k, int nc, int ng) {
    int r = blockIdx.x; if (r >= n) return;
    const float* xr = x + (long long)r * nf;
    int c0 = 0, c1 = 0, g0 = 0, g1 = 0;
    for (int i = 0; i < nc; i++) { if (xr[i] > 0.5f) c0 = i; if (xr[nc + i] > 0.5f) c1 = i; }
    for (int i = 0; i < ng; i++) { if (xr[2 * nc + i] > 0.5f) g0 = i; if (xr[2 * nc + ng + i] > 0.5f) g1 = i; }
    for (int a = threadIdx.x; a < 4 * nr; a += blockDim.x) {
        int v = a / nr, rk = a % nr, c = v < 2 ? c0 : c1, g = v < 2 ? g0 : g1;
        const float* gr = G + (((long long)c * ng + g) * nr + rk) * k; const float* ur = u + (long long)r * 4 * k + v * k;
        float s = 0.f; for (int j = 0; j < k; j++) s += ur[j] * gr[j];
        out[(long long)r * (na + 1) + a] += s;
    }
}
// the adapters on a row's active slots only (python/char_adapter.py; 2026-12-26, speed): the slots of the key columns
// (my and the opponent's character, my and the opponent's gem) that are nonzero in the row's features, at most 1024
// (a net with more active slots per row, 2 rc + 2 rg > 1024, runs the masked GEMMs).
// y[r] += sum over active s of x[key(s)] (A[s] . h[r]) Bt[s], one block per row: the same sum as the masked GEMMs
// (ad_mask), with the 752 or so zero slots of an 800-slot layer left out (fp32, not TF32: equal up to rounding).
extern ""C"" __global__ void ad_sparse(const float* h, const float* A, const float* Bt, const float* x, float* y,
                                      int n, int in, int out, int nf, int nc, int rc, int ng, int rg) {
    int r = blockIdx.x; if (r >= n) return;
    __shared__ int slot[1024]; __shared__ float wgt[1024]; __shared__ float t[1024]; __shared__ int ns;
    const float* xr = x + (long long)r * nf; const float* hr = h + (long long)r * in;
    if (threadIdx.x == 0) {
        int c = 0;
        for (int k = 0; k < 2 * nc + 2 * ng; k++) {
            float w = xr[k]; if (w == 0.f) continue;
            int s0 = k < 2 * nc ? k * rc : 2 * nc * rc + (k - 2 * nc) * rg, len = k < 2 * nc ? rc : rg;
            for (int j = 0; j < len && c < 1024; j++) { slot[c] = s0 + j; wgt[c] = w; c++; }
        }
        ns = c;
    }
    __syncthreads();
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int q = wid; q < ns; q += nw) {
        const float* a = A + (long long)slot[q] * in; float acc = 0.f;
        for (int i = lane; i < in; i += 32) acc += a[i] * hr[i];
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) t[q] = acc * wgt[q];
    }
    __syncthreads();
    for (int o = threadIdx.x; o < out; o += blockDim.x) {
        float acc = 0.f;
        for (int q = 0; q < ns; q++) acc += t[q] * Bt[(long long)slot[q] * out + o];
        y[(long long)r * out + o] += acc;
    }
}
extern ""C"" __global__ void ad_mask(float* z, const float* x, int n, int S, int nf, int nc, int rc, int rg) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)n * S) return;
    int r = (int)(i / S), s = (int)(i % S);
    int col = s < 2 * nc * rc ? s / rc : 2 * nc + (s - 2 * nc * rc) / rg;
    z[i] *= x[(long long)r * nf + col];
}
extern ""C"" __global__ void addscale(float* a, const float* b, long long n, float sa, float sb) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    a[i] = sa * a[i] + sb * b[i];
}
extern ""C"" __global__ void bias_act(float* y, const float* b, int n, int w, int relu) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)n * w) return;
    float v = y[i] + b[i % w]; y[i] = relu && v < 0 ? 0.f : v;
}
// LayerNorm nets (python Net(ln=True)): one row per block of 256 threads, y = relu(LayerNorm(y + b)) as torch's
// nn.LayerNorm (biased variance, eps 1e-5), two passes over the row for the variance. A widened net (python
// nets.widen_ln) normalizes each of G groups of units on its own: block r * G + k does group k of row r (goff[k] ..
// goff[k + 1]); one group is the whole row, as before.
extern ""C"" __global__ void bias_ln_relu(float* y, const float* b, const float* g, const float* be, int n, int W, int G, const int* goff) {
    int r = blockIdx.x / G; if (r >= n) return;
    int k = blockIdx.x - r * G, o0 = goff[k], w = goff[k + 1] - o0;
    float* yr = y + (long long)r * W + o0; b += o0; g += o0; be += o0; __shared__ float red[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < w; i += 256) { float v = yr[i] + b[i]; yr[i] = v; s += v; }
    red[threadIdx.x] = s; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    float mean = red[0] / w; __syncthreads();
    float q = 0.f;
    for (int i = threadIdx.x; i < w; i += 256) { float d = yr[i] - mean; q += d * d; }
    red[threadIdx.x] = q; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    float inv = rsqrtf(red[0] / w + 1e-5f);
    for (int i = threadIdx.x; i < w; i += 256) { float v = (yr[i] - mean) * inv * g[i] + be[i]; yr[i] = v > 0.f ? v : 0.f; }
}";
    static IntPtr fScatter, fBias, fGather, fFirst, fTranspose, fAct, fAdMask, fBiasLn, fAddScale, fAdSparse;
    /// <summary>YOMI_HUB_AD_DENSE=1: the adapters as the two masked GEMMs over all slots (the hub before 2026-12-26).</summary>
    static readonly bool AdDense = Environment.GetEnvironmentVariable("YOMI_HUB_AD_DENSE") == "1";
    IntPtr stream, blas;   // the stream and cuBLAS handle its work goes to (Use: a lane of the hub, 2026-12-26)
    /// <summary>YOMI_HUB_SPARSE_FIRST=n (2026-12-31, speed; 0, the default: off): passes of at most n rows work the first layer out from the rows' features. An opponent has about
    /// ten rows in a batch, and a matrix product reads the whole first layer, 10 MB of a net's 19, for them; the GPU spends a main's batch mostly on reading weights (job 1292a).
    /// YOMI_HUB_SPARSE_CHECK=1: every eighth batch both ways are compared (Compare).</summary>
    public static readonly int SparseFirst = int.TryParse(Environment.GetEnvironmentVariable("YOMI_HUB_SPARSE_FIRST"), out var sf) ? sf : 0;
    public static readonly bool SparseCheck = SparseFirst > 0 && Environment.GetEnvironmentVariable("YOMI_HUB_SPARSE_CHECK") == "1";
    IntPtr dFirstT;   // the first layer's weights transposed [nf, out]
    readonly int nf, na, maxRows;
    readonly List<(IntPtr w, IntPtr b, int inF, int outF)> layers = new();
    readonly List<(IntPtr g, IntPtr b)> lns = new();   // each hidden layer's LayerNorm (body.3i+1), if the net has them
    int[] lnGroups = [];       // widths of the LayerNorm groups (ln_groups; one group, the whole layer, for an ordinary net)
    IntPtr dGoff;              // their offsets on the device, groups + 1 ints
    readonly IntPtr head, headB;   // pi and v stacked: [na + 1, hidden]
    readonly int hidden;
    // move-feature head (python Net with act=True): u = act.u(h), per row 4 verbs x actK; G = act.g(act.T) per
    // (character, gem, rank); logit[verb * nr + rank] += u[verb] . G[side's character and gem, rank]
    readonly IntPtr actU, actUB, actG, dU; readonly int actK, actNc, actNg, actNr;
    // character and gem adapters (python/char_adapter.py): for layers adFirst.., before the ReLU,
    // y += B ((A x) * mask(input one-hots)), S = 2 nc rc + 2 ng rg slots
    readonly List<(IntPtr a, IntPtr b, IntPtr bt)> ad = new(); readonly int adS, adNc, adNg, adRc, adRg, adFirst; readonly IntPtr dZ;   // bt: B transposed [S, out]
    IntPtr dX, dH0, dH1, dOut, dRow, dCol, dVal, hOut;
    int capNnz;

    public override int Features => nf; public override int Actions => na; public override int MaxRows => maxRows;

    public GpuMlp(Dictionary<string, (int[] shape, float[] data)> sd, int maxRows, IntPtr stream, IntPtr blas, string arch)
    {
        this.stream = stream; this.blas = blas; this.maxRows = maxRows;
        if (fScatter == IntPtr.Zero)
        {
            var mod = Cuda.Module(Src, arch);
            fScatter = Cuda.Function(mod, "scatter"); fBias = Cuda.Function(mod, "bias_act"); fGather = Cuda.Function(mod, "gather"); fFirst = Cuda.Function(mod, "first_sparse"); fTranspose = Cuda.Function(mod, "transpose");
            fAct = Cuda.Function(mod, "act_add"); fAdMask = Cuda.Function(mod, "ad_mask"); fBiasLn = Cuda.Function(mod, "bias_ln_relu"); fAddScale = Cuda.Function(mod, "addscale"); fAdSparse = Cuda.Function(mod, "ad_sparse");
        }
        var (L, stride) = BodyShape(sd);
        for (int i = 0; i < L; i++)
        {
            var (ws, w) = sd[$"body.{stride * i}.weight"]; var (_, b) = sd[$"body.{stride * i}.bias"];
            layers.Add((Upload(w), Upload(b), ws[1], ws[0]));
            if (stride == 3) lns.Add((Upload(sd[$"body.{3 * i + 1}.weight"].data), Upload(sd[$"body.{3 * i + 1}.bias"].data)));
        }
        nf = layers[0].inF; hidden = layers[^1].outF;
        if (stride == 3)
        {
            lnGroups = LnGroups(sd, hidden);
            var off = new int[lnGroups.Length + 1]; for (int k = 0; k < lnGroups.Length; k++) off[k + 1] = off[k] + lnGroups[k];
            dGoff = Cuda.Malloc(4L * off.Length);
            fixed (int* po = off) { Cuda.H2D(dGoff, (IntPtr)po, 4L * off.Length, stream); Cuda.Sync(stream); }
        }
        var (ps, pw) = sd["pi.weight"]; var (_, pb) = sd["pi.bias"]; var (_, vw) = sd["v.weight"]; var (_, vb) = sd["v.bias"];
        na = ps[0];
        head = Upload([.. pw, .. vw]); headB = Upload([.. pb, .. vb]);
        if (sd.TryGetValue("act.G", out var ag))
        {
            (actNc, actNg, actNr, actK) = (ag.shape[0], ag.shape[1], ag.shape[2], ag.shape[3]);
            actG = Upload(ag.data); actU = Upload(sd["act.u.weight"].data); actUB = Upload(sd["act.u.bias"].data);
            dU = Cuda.Malloc(4L * maxRows * 4 * actK);
        }
        if (sd.TryGetValue("ad.dims", out var ad0))
        {
            (adNc, adNg, adRc, adRg, adFirst) = ((int)ad0.data[0], (int)ad0.data[1], (int)ad0.data[2], (int)ad0.data[3], (int)ad0.data[4]);
            for (int k = 0; sd.ContainsKey($"ad.A.{k}"); k++)
            {
                adS = sd[$"ad.A.{k}"].shape[0];
                var (_, bd) = sd[$"ad.B.{k}"];
                ad.Add((Upload(sd[$"ad.A.{k}"].data), Upload(bd), Upload(Transposed(sd, k))));
            }
            if (adS != 2 * adNc * adRc + 2 * adNg * adRg) throw new InvalidDataException($"adapter slots {adS} != 2*{adNc}*{adRc} + 2*{adNg}*{adRg}");
            dZ = Cuda.Malloc(4L * maxRows * adS);
        }
        int wmax = Math.Max(hidden, layers.Max(l => l.outF));
        dX = Cuda.Malloc(4L * maxRows * nf);
        dH0 = Cuda.Malloc(4L * maxRows * wmax); dH1 = Cuda.Malloc(4L * maxRows * wmax);
        dOut = Cuda.Malloc(4L * maxRows * (na + 1));
        hOut = Cuda.MallocHost(4L * maxRows * (na + 1));
        dRow = Cuda.Malloc(4L * (maxRows + 1));
        Grow(maxRows * 128);
        TransposeFirst();
    }

    void TransposeFirst()
    {
        if (SparseFirst <= 0) return;
        var (w, _, inF, outF) = layers[0]; long tot = (long)inF * outF;
        if (dFirstT == IntPtr.Zero) dFirstT = Cuda.Malloc(4 * tot);
        IntPtr a0 = w, a1 = dFirstT; int a2 = outF, a3 = inF;
        Cuda.Launch(fTranspose, (uint)((tot + 255) / 256), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3)); Cuda.Sync(stream);
    }

    /// <summary>(hidden layers, body index stride): a net with LayerNorm (python Net(ln=True)) has body Linear, LayerNorm, ReLU
    /// per layer (stride 3, body.1.weight is a vector), one without Linear, ReLU (stride 2).</summary>
    internal static (int layers, int stride) BodyShape(Dictionary<string, (int[] shape, float[] data)> sd)
    {
        int stride = sd.TryGetValue("body.1.weight", out var w1) && w1.shape.Length == 1 ? 3 : 2, L = 0;
        while (sd.ContainsKey($"body.{stride * L}.weight")) L++;
        return (L, stride);
    }

    /// <summary>The LayerNorm group widths of a net's weights: the ln_groups tensor of a widened net (python nets.widen_ln), else
    /// one group of the whole width.</summary>
    internal static int[] LnGroups(Dictionary<string, (int[] shape, float[] data)> sd, int hidden)
    {
        if (!sd.TryGetValue("ln_groups", out var g)) return [hidden];
        var r = new int[g.data.Length]; for (int k = 0; k < r.Length; k++) r[k] = (int)Math.Round(g.data[k]);
        if (r.Sum() != hidden) throw new InvalidDataException($"ln_groups {string.Join("+", r)} do not add up to the hidden width {hidden}");
        return r;
    }

    /// <summary>New weights of the same shapes copied into this net's buffers (so graphs recorded with it stay valid).
    /// False if a shape differs.</summary>
    public override bool TryLoad(Dictionary<string, (int[] shape, float[] data)> sd)
    {
        var (L, stride) = BodyShape(sd);
        if (L != layers.Count || (stride == 3) != (lns.Count > 0)) return false;
        for (int i = 0; i < L; i++)
        {
            var (ws, _) = sd[$"body.{stride * i}.weight"];
            if (ws[1] != layers[i].inF || ws[0] != layers[i].outF) return false;
        }
        if (stride == 3 && !LnGroups(sd, layers[^1].outF).SequenceEqual(lnGroups)) return false;
        var (ps, pw) = sd["pi.weight"];
        if (ps[0] != na || ps[1] != hidden) return false;
        if (sd.TryGetValue("act.G", out var ag) != (actK > 0)) return false;
        if (actK > 0 && (ag.shape[3] != actK || ag.shape[0] != actNc || ag.shape[1] != actNg || ag.shape[2] != actNr)) return false;
        if (actK > 0) { Copy(actG, ag.data); Copy(actU, sd["act.u.weight"].data); Copy(actUB, sd["act.u.bias"].data); }
        if (sd.ContainsKey("ad.dims") != (adS > 0)) return false;
        for (int k = 0; k < ad.Count; k++)
        {
            if (!sd.TryGetValue($"ad.A.{k}", out var aa) || aa.shape[0] != adS) return false;
        }
        for (int k = 0; k < ad.Count; k++)
        {
            Copy(ad[k].a, sd[$"ad.A.{k}"].data); var (_, bd) = sd[$"ad.B.{k}"];
            Copy(ad[k].b, bd); Copy(ad[k].bt, Transposed(sd, k));
        }
        for (int i = 0; i < L; i++)
        {
            Copy(layers[i].w, sd[$"body.{stride * i}.weight"].data); Copy(layers[i].b, sd[$"body.{stride * i}.bias"].data);
            if (stride == 3) { Copy(lns[i].g, sd[$"body.{3 * i + 1}.weight"].data); Copy(lns[i].b, sd[$"body.{3 * i + 1}.bias"].data); }
        }
        TransposeFirst();
        Copy(head, [.. pw, .. sd["v.weight"].data]); Copy(headB, [.. sd["pi.bias"].data, .. sd["v.bias"].data]);
        return true;
    }

    /// <summary>A weights file as the hub loads it: read, widened to nf inputs, and with what costs CPU time worked out ("ad.BT.k", the adapters' B transposed). Touches no GPU, so several can run at once.</summary>
    public static Dictionary<string, (int[] shape, float[] data)> Prepare(string path, int nf, bool pooled = false)
    {
        var sd = new Dictionary<string, (int[] shape, float[] data)>(Widen(ReadWeights(path, pooled), nf, pooled));
        for (int k = 0; sd.TryGetValue($"ad.B.{k}", out var b); k++) sd[$"ad.BT.{k}"] = ([b.shape[1], b.shape[0]], Transpose(b.data, b.shape[0], b.shape[1], pooled));
        return sd;
    }

    // Weights read for LoadNets lie in arrays used again (2026-12-27): about 11 nets an iteration are several hundred MB of large arrays, which the garbage collector otherwise has to clear away in full
    // collections, with all of the hub's threads stopped.
    static readonly System.Collections.Concurrent.ConcurrentDictionary<int, System.Collections.Concurrent.ConcurrentBag<float[]>> pool = new();
    /// <summary>An array of exactly n floats with old values in it if pooled, else a new one.</summary>
    static float[] Rent(int n, bool pooled) => pooled && pool.TryGetValue(n, out var b) && b.TryTake(out var a) ? a : new float[n];
    static void Return(float[] a) => pool.GetOrAdd(a.Length, _ => new()).Add(a);
    /// <summary>Gives the arrays of a Prepare(pooled: true) back, once their values are on the GPU. Nothing may use them after.</summary>
    public static void Return(Dictionary<string, (int[] shape, float[] data)> sd) { foreach (var (_, data) in sd.Values) Return(data); }

    static float[] Transposed(Dictionary<string, (int[] shape, float[] data)> sd, int k) =>
        sd.TryGetValue($"ad.BT.{k}", out var t) ? t.data : Transpose(sd[$"ad.B.{k}"].data, sd[$"ad.B.{k}"].shape[0], sd[$"ad.B.{k}"].shape[1]);

    /// <summary>Equal for two nets exactly if one's buffers and recorded graphs can take the other's weights: names and shapes, and the values that set a layout.</summary>
    public static string ShapeOf(Dictionary<string, (int[] shape, float[] data)> sd) =>
        string.Join(";", sd.Where(e => !e.Key.StartsWith("ad.BT.")).OrderBy(e => e.Key, StringComparer.Ordinal)
                           .Select(e => $"{e.Key}[{string.Join(",", e.Value.shape)}]{(e.Key is "ad.dims" or "ln_groups" ? string.Join(",", e.Value.data) : "")}"));

    static float[] Transpose(float[] m, int rows, int cols, bool pooled = false)
    {
        var t = Rent(m.Length, pooled);
        for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) t[(long)c * rows + r] = m[(long)r * cols + c];
        return t;
    }

    void Copy(IntPtr d, float[] a)
    {
        fixed (float* p = a) { Cuda.H2D(d, (IntPtr)p, 4L * a.Length, stream); Cuda.Sync(stream); }
    }

    /// <summary>Change the input width (a checkpoint saved before the encoder grew is zero-padded on load).</summary>
    public static Dictionary<string, (int[] shape, float[] data)> Widen(Dictionary<string, (int[] shape, float[] data)> sd, int nf, bool pooled = false)
    {
        var (s, w) = sd["body.0.weight"];
        if (s[1] >= nf) return sd;
        var nw = Rent(s[0] * nf, pooled); Array.Clear(nw);
        for (int r = 0; r < s[0]; r++) Array.Copy(w, r * s[1], nw, r * nf, s[1]);
        if (pooled) Return(w);
        var o = new Dictionary<string, (int[], float[])>(sd) { ["body.0.weight"] = ([s[0], nf], nw) };
        return o;
    }

    void Grow(int nnz)
    {
        if (nnz <= capNnz) return;
        if (capNnz > 0) { Cuda.Free(dCol); Cuda.Free(dVal); }
        capNnz = Math.Max(nnz, capNnz * 2);
        dCol = Cuda.Malloc(4L * capNnz); dVal = Cuda.Malloc(4L * capNnz);
    }

    IntPtr Upload(float[] a)
    {
        var d = Cuda.Malloc(4L * a.Length);
        fixed (float* p = a) { Cuda.H2D(d, (IntPtr)p, 4L * a.Length, stream); Cuda.Sync(stream); }
        return d;
    }

    /// <summary>Forward n rows given in CSR form (rowptr has n + 1 entries). Returns a host span of n x (na + 1):
    /// logits then the raw value per row (valid until the next call).</summary>
    public override float* Forward(int n, int[] rowptr, int[] col, float[] val)
    {
        var o = Enqueue(n, rowptr, col, val); Cuda.Sync(stream); return o;
    }

    /// <summary>As Forward, without waiting: the output is ready after Cuda.Sync on the stream (the inputs may be
    /// reused at once, since copies from pageable memory are staged before the call returns).</summary>
    public float* Enqueue(int n, int[] rowptr, int[] col, float[] val)
    {
        if (n > maxRows) throw new ArgumentException("too many rows");
        int nnz = rowptr[n]; Grow(nnz);
        fixed (int* rp = rowptr) fixed (int* cp = col) fixed (float* vp = val)
        {
            Cuda.H2D(dRow, (IntPtr)rp, 4L * (n + 1), stream);
            if (nnz > 0) { Cuda.H2D(dCol, (IntPtr)cp, 4L * nnz, stream); Cuda.H2D(dVal, (IntPtr)vp, 4L * nnz, stream); }
            Cuda.Memset(dX, 4L * n * nf, stream);
            IntPtr a0 = dRow, a1 = dCol, a2 = dVal, a3 = dX; int a4 = n, a5 = nf;
            Cuda.Launch(fScatter, (uint)n, 64, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4), (IntPtr)(&a5));
            IntPtr x = Body(n);
            Cuda.Linear(blas, x, head, dOut, n, hidden, na + 1);
            BiasAct(dOut, headB, n, na + 1, 0);
            ActHead(x, n);
            Cuda.D2H(hOut, dOut, 4L * n * (na + 1), stream);
        }
        return (float*)hOut;
    }

    /// <summary>Send this net's work (and its ensemble members') to stream s with cuBLAS handle b from now on.</summary>
    public void Use(IntPtr s, IntPtr b)
    {
        stream = s; blas = b;
        if (Extra != null) foreach (GpuMlp m in Extra) m.Use(s, b);
    }

    /// <summary>Forward n rows already on the GPU: row j is row idx[j] of a CSR batch (int rowptr; uint16
    /// columns and float values at the places in block its first two numbers say, see HubBatch), with features at or past
    /// limit dropped (limit 0: none). Returns the device output, n x (na + 1), which
    /// stays on the GPU (see HubBatch.Sample).</summary>
    public IntPtr EnqueueGather(int n, IntPtr rowptr, IntPtr block, IntPtr idx, int limit) => EnqueueGather(n, rowptr, block, idx, limit, n <= SparseFirst);

    IntPtr EnqueueGather(int n, IntPtr rowptr, IntPtr block, IntPtr idx, int limit, bool sparse)
    {
        if (n > maxRows) throw new ArgumentException("too many rows");
        Cuda.Memset(dX, 4L * n * nf, stream);
        IntPtr a0 = rowptr, a1 = block, a2 = idx, a3 = dX; int a4 = n, a5 = nf, a6 = limit;
        Cuda.Launch(fGather, (uint)n, 64, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4),
                    (IntPtr)(&a5), (IntPtr)(&a6));
        if (sparse)
        {
            IntPtr b3 = dFirstT, b4 = dH0; int b6 = layers[0].outF;
            Cuda.Launch(fFirst, (uint)n, 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&b3), (IntPtr)(&b4), (IntPtr)(&a4), (IntPtr)(&b6), (IntPtr)(&a6));
        }
        IntPtr x = Body(n, sparse);
        Cuda.Linear(blas, x, head, dOut, n, hidden, na + 1);
        BiasAct(dOut, headB, n, na + 1, 0);
        ActHead(x, n);
        if (Extra != null)
        {
            long tot = (long)n * (na + 1);
            foreach (GpuMlp m in Extra) { IntPtr o = m.EnqueueGather(n, rowptr, block, idx, limit); AddScale(dOut, o, tot, 1f, 1f); }
            AddScale(dOut, dOut, tot, 1f / (Extra.Count + 1), 0f);
        }
        return dOut;
    }

    static long rowsSeen, sameBest; static double klSum, klMax, diffMax;
    /// <summary>Check mode: n rows of the batch (host lists idx, mask) both ways, over the legal actions.</summary>
    public void Compare(int n, IntPtr rowptr, IntPtr block, IntPtr idx, int limit, int* hostIdx, byte* mask)
    {
        int w = na + 1; var o = new float[n * w]; var g = new float[n * w];
        void Get(float[] to, bool sparse) { var d = EnqueueGather(n, rowptr, block, idx, limit, sparse); fixed (float* p = to) Cuda.D2H((IntPtr)p, d, 4L * to.Length, stream); Cuda.Sync(stream); }
        Get(o, false); Get(g, true);
        for (int j = 0; j < n; j++)
        {
            byte* m = mask + (long)hostIdx[j] * na; int at = j * w, pa = -1, pb = -1; double ma = -1e30, mb = -1e30, za = 0, zb = 0, kl = 0;
            for (int a = 0; a < na; a++) if (m[a] != 0) { if (o[at + a] > ma) { ma = o[at + a]; pa = a; } if (g[at + a] > mb) { mb = g[at + a]; pb = a; } }
            if (pa < 0) continue;
            for (int a = 0; a < na; a++) if (m[a] != 0) { za += Math.Exp(o[at + a] - ma); zb += Math.Exp(g[at + a] - mb); }
            for (int a = 0; a < na; a++)
                if (m[a] != 0) { double la = o[at + a] - ma - Math.Log(za), lb = g[at + a] - mb - Math.Log(zb); kl += Math.Exp(la) * (la - lb); diffMax = Math.Max(diffMax, Math.Abs(o[at + a] - g[at + a])); }
            diffMax = Math.Max(diffMax, Math.Abs(o[at + na] - g[at + na])); rowsSeen++; klSum += kl; klMax = Math.Max(klMax, kl); if (pa == pb) sameBest++;
        }
    }
    public static string Report() => FormattableString.Invariant($"sparse first layer: {rowsSeen} rows, largest logit difference {diffMax:E2}, KL mean {klSum / Math.Max(1, rowsSeen):E2} max {klMax:E2}, same first choice {100.0 * sameBest / Math.Max(1, rowsSeen):F3} %");

    void AddScale(IntPtr a, IntPtr b, long tot, float sa, float sb)
    {
        IntPtr a0 = a, a1 = b; long a2 = tot; float a3 = sa, a4 = sb;
        Cuda.Launch(fAddScale, (uint)((tot + 255) / 256), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4));
    }

    /// <summary>The hidden layers on dX (n rows); returns the buffer holding the last hidden layer.</summary>
    IntPtr Body(int n, bool firstDone = false)
    {
        IntPtr x = dX; IntPtr y = dH0; int i = 0;
        foreach (var (w, b, inF, outF) in layers)
        {
            if (i > 0 || !firstDone) Cuda.Linear(blas, x, w, y, n, inF, outF);   // firstDone: dH0 holds the first layer's product
            if (adS > 0 && i >= adFirst && i - adFirst < ad.Count)
            {
                var (aw, bw, bt) = ad[i - adFirst];
                if (!AdDense && 2 * adRc + 2 * adRg <= 1024)
                {
                    IntPtr p0 = x, p1 = aw, p2 = bt, p3 = dX, p4 = y; int q0 = n, q1 = inF, q2 = outF, q3 = nf, q4 = adNc, q5 = adRc, q6 = adNg, q7 = adRg;
                    Cuda.Launch(fAdSparse, (uint)n, 256, stream, (IntPtr)(&p0), (IntPtr)(&p1), (IntPtr)(&p2), (IntPtr)(&p3), (IntPtr)(&p4),
                                (IntPtr)(&q0), (IntPtr)(&q1), (IntPtr)(&q2), (IntPtr)(&q3), (IntPtr)(&q4), (IntPtr)(&q5), (IntPtr)(&q6), (IntPtr)(&q7));
                    goto adDone;
                }
                Cuda.Linear(blas, x, aw, dZ, n, inF, adS);
                long tot = (long)n * adS;
                IntPtr a0 = dZ, a1 = dX; int a2 = n, a3 = adS, a4 = nf, a5 = adNc, a6 = adRc, a7 = adRg;
                Cuda.Launch(fAdMask, (uint)((tot + 255) / 256), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2),
                            (IntPtr)(&a3), (IntPtr)(&a4), (IntPtr)(&a5), (IntPtr)(&a6), (IntPtr)(&a7));
                Cuda.Linear(blas, dZ, bw, y, n, adS, outF, accumulate: true);
            }
            adDone:
            if (lns.Count > 0) BiasLn(y, b, lns[i].g, lns[i].b, n, outF); else BiasAct(y, b, n, outF, 1);
            x = y; y = y == dH0 ? dH1 : dH0; i++;
        }
        return x;
    }

    void ActHead(IntPtr h, int n)
    {
        if (actK == 0) return;
        Cuda.Linear(blas, h, actU, dU, n, hidden, 4 * actK);
        BiasAct(dU, actUB, n, 4 * actK, 0);
        IntPtr a0 = dX, a1 = dOut, a2 = dU, a3 = actG; int a4 = n, a5 = nf, a6 = na, a7 = actNr, a8 = actK, a9 = actNc, a10 = actNg;
        Cuda.Launch(fAct, (uint)n, 64, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4),
                    (IntPtr)(&a5), (IntPtr)(&a6), (IntPtr)(&a7), (IntPtr)(&a8), (IntPtr)(&a9), (IntPtr)(&a10));
    }

    void BiasLn(IntPtr y, IntPtr b, IntPtr g, IntPtr be, int n, int w)
    {
        IntPtr a0 = y, a1 = b, a2 = g, a3 = be, a6 = dGoff; int a4 = n, a5 = w, a7 = lnGroups.Length;
        Cuda.Launch(fBiasLn, (uint)(n * a7), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4), (IntPtr)(&a5),
                    (IntPtr)(&a7), (IntPtr)(&a6));
    }

    void BiasAct(IntPtr y, IntPtr b, int n, int w, int relu)
    {
        long tot = (long)n * w;
        IntPtr a0 = y, a1 = b; int a2 = n, a3 = w, a4 = relu;
        Cuda.Launch(fBias, (uint)((tot + 255) / 256), 256, stream, (IntPtr)(&a0), (IntPtr)(&a1), (IntPtr)(&a2), (IntPtr)(&a3), (IntPtr)(&a4));
    }

    public override void Dispose()
    {
        if (Extra != null) foreach (var m in Extra) m.Dispose();
        foreach (var (w, b, _, _) in layers) { Cuda.Free(w); Cuda.Free(b); }
        foreach (var (g, b) in lns) { Cuda.Free(g); Cuda.Free(b); }
        if (dGoff != IntPtr.Zero) Cuda.Free(dGoff);
        if (dFirstT != IntPtr.Zero) Cuda.Free(dFirstT);
        foreach (var p in new[] { head, headB, dX, dH0, dH1, dOut, dRow, dCol, dVal }) Cuda.Free(p);
        if (actK > 0) foreach (var p in new[] { actU, actUB, actG, dU }) Cuda.Free(p);
        foreach (var (aw, bw, bt) in ad) { Cuda.Free(aw); Cuda.Free(bw); Cuda.Free(bt); }
        if (adS > 0) Cuda.Free(dZ);
        Cuda.FreeHost(hOut);
    }

    /// <summary>Weights written by python/hub.py save_weights: int32 count, then per tensor int32 name length,
    /// UTF-8 name, int32 ndim, int32 dims, float32 data.</summary>
    public static Dictionary<string, (int[] shape, float[] data)> ReadWeights(string path, bool pooled = false)
    {
        using var r = new BinaryReader(File.OpenRead(path));
        int n = r.ReadInt32(); var sd = new Dictionary<string, (int[], float[])>();
        for (int i = 0; i < n; i++)
        {
            string name = System.Text.Encoding.UTF8.GetString(r.ReadBytes(r.ReadInt32()));
            var shape = new int[r.ReadInt32()]; for (int j = 0; j < shape.Length; j++) shape[j] = r.ReadInt32();
            int cnt = shape.Aggregate(1, (x, y) => x * y);
            var data = Rent(cnt, pooled); r.BaseStream.ReadExactly(MemoryMarshal.AsBytes(data.AsSpan()));
            sd[name] = (shape, data);
        }
        return sd;
    }
}
