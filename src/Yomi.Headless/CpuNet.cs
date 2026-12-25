using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Yomi.Headless;

/// <summary>
/// The matrix product of the CPU networks. On macOS it is Apple's Accelerate (cblas_sgemm), which runs on the chip's
/// matrix units; elsewhere a plain SIMD loop, which gives the same numbers up to rounding and is only meant for checks.
/// </summary>
public static unsafe class CpuBlas
{
    const string Accelerate = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
    [DllImport(Accelerate)]
    static extern void cblas_sgemm(int order, int transA, int transB, int m, int n, int k, float alpha, float* a, int lda,
                                   float* b, int ldb, float beta, float* c, int ldc);

    /// <summary>YOMI_BLAS=managed: the plain loop on macOS too (to compare).</summary>
    public static readonly bool Native = OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("YOMI_BLAS") != "managed";

    /// <summary>Threads for the per-row work (YOMI_HUB_CPU_THREADS; the game workers need the other cores).</summary>
    public static readonly int Threads = int.TryParse(Environment.GetEnvironmentVariable("YOMI_HUB_CPU_THREADS"), out var t) && t > 0
        ? t : Math.Clamp(Environment.ProcessorCount / 4, 1, 4);

    public static string Name => (Native ? "Accelerate" : "managed") + $", {Threads} threads for the per-row work";

    /// <summary>Row-major Y[n, outF] = X[n, inF] * W[outF, inF]^T (torch Linear layout).</summary>
    public static void Linear(float* X, float* W, float* Y, int n, int inF, int outF)
    {
        if (n == 0) return;
        if (Native) { cblas_sgemm(101, 111, 112, n, outF, inF, 1, X, inF, W, inF, 0, Y, outF); return; }
        Rows(n, (a, b) =>
        {
            // blocks of W's rows that stay in the cache while the rows of X pass over them
            for (int o0 = 0; o0 < outF; o0 += 32)
                for (int j = a; j < b; j++)
                    for (int o = o0; o < Math.Min(outF, o0 + 32); o++) Y[(long)j * outF + o] = Dot(X + (long)j * inF, W + (long)o * inF, inF);
        });
    }

    /// <summary>body(first, end) over rows 0 .. n, split over the threads.</summary>
    public static void Rows(int n, Action<int, int> body)
    {
        int t = Math.Min(Threads, (n + 7) / 8);
        if (t <= 1) { body(0, n); return; }
        Parallel.For(0, t, new ParallelOptions { MaxDegreeOfParallelism = t }, i => body((int)((long)n * i / t), (int)((long)n * (i + 1) / t)));
    }

    static Vector256<float> Fma256(Vector256<float> a, Vector256<float> b, Vector256<float> c) => Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;
    static Vector128<float> Fma128(Vector128<float> a, Vector128<float> b, Vector128<float> c) =>
        AdvSimd.IsSupported ? AdvSimd.FusedMultiplyAdd(c, a, b) : a * b + c;

    public static float Dot(float* a, float* b, int n)
    {
        int i = 0; float s = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (; i + 32 <= n; i += 32)
            {
                s0 = Fma256(Vector256.Load(a + i), Vector256.Load(b + i), s0); s1 = Fma256(Vector256.Load(a + i + 8), Vector256.Load(b + i + 8), s1);
                s2 = Fma256(Vector256.Load(a + i + 16), Vector256.Load(b + i + 16), s2); s3 = Fma256(Vector256.Load(a + i + 24), Vector256.Load(b + i + 24), s3);
            }
            s = Vector256.Sum(s0 + s1 + (s2 + s3));
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            Vector128<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (; i + 16 <= n; i += 16)
            {
                s0 = Fma128(Vector128.Load(a + i), Vector128.Load(b + i), s0); s1 = Fma128(Vector128.Load(a + i + 4), Vector128.Load(b + i + 4), s1);
                s2 = Fma128(Vector128.Load(a + i + 8), Vector128.Load(b + i + 8), s2); s3 = Fma128(Vector128.Load(a + i + 12), Vector128.Load(b + i + 12), s3);
            }
            s = Vector128.Sum(s0 + s1 + (s2 + s3));
        }
        for (; i < n; i++) s += a[i] * b[i];
        return s;
    }

    /// <summary>r[i] = a[i, n] . x for m rows of a, four at a time (x is read once for them).</summary>
    public static void Dots(float* a, float* x, int n, int m, float* r)
    {
        int j = 0;
        for (; j + 4 <= m; j += 4, a += 4L * n)
        {
            float* a1 = a + n, a2 = a1 + n, a3 = a2 + n; int i = 0; float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                Vector256<float> v0 = default, v1 = default, v2 = default, v3 = default;
                for (; i + 8 <= n; i += 8)
                {
                    var w = Vector256.Load(x + i);
                    v0 = Fma256(Vector256.Load(a + i), w, v0); v1 = Fma256(Vector256.Load(a1 + i), w, v1); v2 = Fma256(Vector256.Load(a2 + i), w, v2); v3 = Fma256(Vector256.Load(a3 + i), w, v3);
                }
                s0 = Vector256.Sum(v0); s1 = Vector256.Sum(v1); s2 = Vector256.Sum(v2); s3 = Vector256.Sum(v3);
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                Vector128<float> v0 = default, v1 = default, v2 = default, v3 = default, u0 = default, u1 = default, u2 = default, u3 = default;
                for (; i + 8 <= n; i += 8)
                {
                    var w = Vector128.Load(x + i); var z = Vector128.Load(x + i + 4);
                    v0 = Fma128(Vector128.Load(a + i), w, v0); v1 = Fma128(Vector128.Load(a1 + i), w, v1); v2 = Fma128(Vector128.Load(a2 + i), w, v2); v3 = Fma128(Vector128.Load(a3 + i), w, v3);
                    u0 = Fma128(Vector128.Load(a + i + 4), z, u0); u1 = Fma128(Vector128.Load(a1 + i + 4), z, u1); u2 = Fma128(Vector128.Load(a2 + i + 4), z, u2); u3 = Fma128(Vector128.Load(a3 + i + 4), z, u3);
                }
                s0 = Vector128.Sum(v0 + u0); s1 = Vector128.Sum(v1 + u1); s2 = Vector128.Sum(v2 + u2); s3 = Vector128.Sum(v3 + u3);
            }
            for (; i < n; i++) { s0 += a[i] * x[i]; s1 += a1[i] * x[i]; s2 += a2[i] * x[i]; s3 += a3[i] * x[i]; }
            r[j] = s0; r[j + 1] = s1; r[j + 2] = s2; r[j + 3] = s3;
        }
        for (; j < m; j++, a += n) r[j] = Dot(a, x, n);
    }

    /// <summary>y += v[0] x[0] + .. + v[m-1] x[m-1], four at a time (y is read and written once for them).</summary>
    public static void Axpys(int m, float* v, float** x, float* y, int n)
    {
        int j = 0;
        for (; j + 4 <= m; j += 4)
        {
            float* x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3]; int i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var a = Vector256.Create(v[j]); var b = Vector256.Create(v[j + 1]); var c = Vector256.Create(v[j + 2]); var d = Vector256.Create(v[j + 3]);
                for (; i + 8 <= n; i += 8)
                    Fma256(d, Vector256.Load(x3 + i), Fma256(c, Vector256.Load(x2 + i), Fma256(b, Vector256.Load(x1 + i), Fma256(a, Vector256.Load(x0 + i), Vector256.Load(y + i))))).Store(y + i);
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var a = Vector128.Create(v[j]); var b = Vector128.Create(v[j + 1]); var c = Vector128.Create(v[j + 2]); var d = Vector128.Create(v[j + 3]);
                for (; i + 4 <= n; i += 4)
                    Fma128(d, Vector128.Load(x3 + i), Fma128(c, Vector128.Load(x2 + i), Fma128(b, Vector128.Load(x1 + i), Fma128(a, Vector128.Load(x0 + i), Vector128.Load(y + i))))).Store(y + i);
            }
            for (; i < n; i++) y[i] += v[j] * x0[i] + v[j + 1] * x1[i] + v[j + 2] * x2[i] + v[j + 3] * x3[i];
        }
        for (; j < m; j++) Axpy(v[j], x[j], y, n);
    }

    /// <summary>y += v * x.</summary>
    public static void Axpy(float v, float* x, float* y, int n)
    {
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            var w = Vector256.Create(v);
            for (; i + 8 <= n; i += 8) Fma256(w, Vector256.Load(x + i), Vector256.Load(y + i)).Store(y + i);
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var w = Vector128.Create(v);
            for (; i + 4 <= n; i += 4) Fma128(w, Vector128.Load(x + i), Vector128.Load(y + i)).Store(y + i);
        }
        for (; i < n; i++) y[i] += v * x[i];
    }
}

/// <summary>
/// The trainer's Net (python/nets.py) on the CPU, with every optional part GpuMlp has: LayerNorm (in groups), character
/// and gem adapters, the move-feature head. Two parts are cheaper than on the GPU because they stay sparse: the first
/// layer adds up the weights of a row's nonzero inputs only (about 100 of 2,500), and the adapters run only the slots of
/// the row's own characters and gems (40 of 800). What is left for the matrix product is the hidden layers and the heads.
/// </summary>
public sealed unsafe class CpuMlp : HubNet
{
    readonly int nf, na, maxRows, hidden, L, stride;
    readonly int[] outF;
    readonly float*[] w, b, lnG, lnB;       // w[0] is transposed, [nf, out]: a row per input column; the others [out, in]
    readonly float* head, headB;            // pi and v stacked: [na + 1, hidden]
    int[] lnGroups = [];
    readonly int actK, actNc, actNg, actNr; readonly float* actU, actUB, actG, bufU;
    readonly int adS, adNc, adNg, adRc, adRg, adFirst; readonly List<IntPtr> adA = new(), adB = new();   // A [S, in]; B transposed, [S, out]
    readonly float* h0, h1, output;
    readonly List<IntPtr> owned = new();

    public override int Features => nf; public override int Actions => na; public override int MaxRows => maxRows;

    /// <summary>Seconds since the start in the first layer, the matrix products, and the rest (adapters, LayerNorm), over all nets.</summary>
    public static double TFirst, TLinear, TRest;
    internal static double Lap(ref long t) { long now = System.Diagnostics.Stopwatch.GetTimestamp(); double d = (now - t) / (double)System.Diagnostics.Stopwatch.Frequency; t = now; return d; }

    float* Alloc(long n) { var p = (float*)NativeMemory.AlignedAlloc((nuint)(4 * Math.Max(1, n)), 64); owned.Add((IntPtr)p); return p; }
    static void Copy(float[] a, float* d) => a.AsSpan().CopyTo(new Span<float>(d, a.Length));
    static void CopyT(float[] a, float* d, int rows, int cols)   // a [rows, cols] -> d [cols, rows]
    {
        for (int r = 0; r < rows; r++) for (int c = 0; c < cols; c++) d[(long)c * rows + r] = a[(long)r * cols + c];
    }

    public CpuMlp(Dictionary<string, (int[] shape, float[] data)> sd, int maxRows)
    {
        this.maxRows = maxRows;
        (L, stride) = GpuMlp.BodyShape(sd);
        outF = new int[L]; w = new float*[L]; b = new float*[L]; lnG = new float*[L]; lnB = new float*[L];
        nf = sd["body.0.weight"].shape[1]; int wmax = 0;
        for (int i = 0; i < L; i++)
        {
            var s = sd[$"body.{stride * i}.weight"].shape; outF[i] = s[0]; wmax = Math.Max(wmax, s[0]);
            w[i] = Alloc((long)s[0] * s[1]); b[i] = Alloc(s[0]);
            if (stride == 3) { lnG[i] = Alloc(s[0]); lnB[i] = Alloc(s[0]); }
        }
        hidden = outF[^1]; na = sd["pi.weight"].shape[0];
        if (stride == 3) lnGroups = GpuMlp.LnGroups(sd, hidden);
        head = Alloc((long)(na + 1) * hidden); headB = Alloc(na + 1);
        if (sd.TryGetValue("act.G", out var ag))
        {
            (actNc, actNg, actNr, actK) = (ag.shape[0], ag.shape[1], ag.shape[2], ag.shape[3]);
            actG = Alloc(ag.data.Length); actU = Alloc(4L * actK * hidden); actUB = Alloc(4 * actK); bufU = Alloc((long)maxRows * 4 * actK);
        }
        if (sd.TryGetValue("ad.dims", out var d))
        {
            (adNc, adNg, adRc, adRg, adFirst) = ((int)d.data[0], (int)d.data[1], (int)d.data[2], (int)d.data[3], (int)d.data[4]);
            for (int k = 0; sd.TryGetValue($"ad.A.{k}", out var aa); k++)
            {
                adS = aa.shape[0]; adA.Add((IntPtr)Alloc(aa.data.Length)); adB.Add((IntPtr)Alloc(sd[$"ad.B.{k}"].data.Length));
            }
        }
        h0 = Alloc((long)maxRows * wmax); h1 = Alloc((long)maxRows * wmax); output = Alloc((long)maxRows * (na + 1));
        Fill(sd);
    }

    void Fill(Dictionary<string, (int[] shape, float[] data)> sd)
    {
        for (int i = 0; i < L; i++)
        {
            var (s, a) = sd[$"body.{stride * i}.weight"];
            if (i == 0) CopyT(a, w[0], s[0], s[1]); else Copy(a, w[i]);
            Copy(sd[$"body.{stride * i}.bias"].data, b[i]);
            if (stride == 3) { Copy(sd[$"body.{3 * i + 1}.weight"].data, lnG[i]); Copy(sd[$"body.{3 * i + 1}.bias"].data, lnB[i]); }
        }
        Copy(sd["pi.weight"].data, head); Copy(sd["v.weight"].data, head + (long)na * hidden);
        Copy(sd["pi.bias"].data, headB); Copy(sd["v.bias"].data, headB + na);
        if (actK > 0) { Copy(sd["act.G"].data, actG); Copy(sd["act.u.weight"].data, actU); Copy(sd["act.u.bias"].data, actUB); }
        for (int k = 0; k < adA.Count; k++)
        {
            Copy(sd[$"ad.A.{k}"].data, (float*)adA[k]);
            var (s, a) = sd[$"ad.B.{k}"]; CopyT(a, (float*)adB[k], s[0], s[1]);
        }
    }

    public override bool TryLoad(Dictionary<string, (int[] shape, float[] data)> sd)
    {
        if (GpuMlp.BodyShape(sd) != (L, stride)) return false;
        for (int i = 0; i < L; i++)
            if (!sd[$"body.{stride * i}.weight"].shape.SequenceEqual([outF[i], i == 0 ? nf : outF[i - 1]])) return false;
        if (stride == 3 && !GpuMlp.LnGroups(sd, hidden).SequenceEqual(lnGroups)) return false;
        if (!sd["pi.weight"].shape.SequenceEqual([na, hidden])) return false;
        if (sd.TryGetValue("act.G", out var ag) != (actK > 0) || (actK > 0 && !ag.shape.SequenceEqual([actNc, actNg, actNr, actK]))) return false;
        if (sd.TryGetValue("ad.dims", out var d) != (adS > 0)) return false;
        if (adS > 0 && !d.data.Take(5).Select(x => (int)x).SequenceEqual([adNc, adNg, adRc, adRg, adFirst])) return false;
        Fill(sd);
        return true;
    }

    public override float* Forward(int n, int[] rowptr, int[] col, float[] val)
    {
        var c16 = Array.ConvertAll(col, c => (ushort)c); var idx = Enumerable.Range(0, n).ToArray();
        fixed (int* rp = rowptr) fixed (ushort* cp = c16) fixed (float* vp = val) fixed (int* ip = idx) return Run(n, rp, cp, vp, ip, 0);
    }

    /// <summary>Forward n rows: row j is row idx[j] of a CSR batch, with features at or past limit dropped (0: none). With
    /// Extra, the mean over the ensemble. The output, n x (na + 1), stays valid until the next call.</summary>
    public float* Run(int n, int* rowptr, ushort* col, float* val, int* idx, int limit)
    {
        if (n > maxRows) throw new ArgumentException("too many rows");
        if (limit <= 0) limit = int.MaxValue;
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        CpuBlas.Rows(n, (r0, r1) =>
        {
            int W = outF[0]; float** px = stackalloc float*[64]; float* pv = stackalloc float[64];
            for (int j = r0; j < r1; j++)
            {
                float* y = h0 + (long)j * W; int g = idx[j];
                new Span<float>(b[0], W).CopyTo(new Span<float>(y, W));
                int m = 0;
                for (int i = rowptr[g]; i < rowptr[g + 1]; i++)
                    if (col[i] < limit)
                    {
                        px[m] = w[0] + (long)col[i] * W; pv[m++] = val[i];
                        if (m == 64) { CpuBlas.Axpys(m, pv, px, y, W); m = 0; }
                    }
                CpuBlas.Axpys(m, pv, px, y, W);
                Activate(y, 0);
            }
        });
        TFirst += Lap(ref t0);
        float* x = h0;
        for (int l = 1; l < L; l++)
        {
            float* y = x == h0 ? h1 : h0, xl = x; int inW = outF[l - 1], W = outF[l], k = l - adFirst, ll = l;
            CpuBlas.Linear(x, w[l], y, n, inW, W); TLinear += Lap(ref t0);
            CpuBlas.Rows(n, (r0, r1) =>
            {
                for (int j = r0; j < r1; j++)
                {
                    float* yr = y + (long)j * W;
                    if (k >= 0 && k < adA.Count) Adapt(k, idx[j], rowptr, col, val, limit, xl + (long)j * inW, yr, inW, W);
                    CpuBlas.Axpy(1, b[ll], yr, W);
                    Activate(yr, ll);
                }
            });
            x = y; TRest += Lap(ref t0);
        }
        CpuBlas.Linear(x, head, output, n, hidden, na + 1);
        if (actK > 0) CpuBlas.Linear(x, actU, bufU, n, hidden, 4 * actK);
        TLinear += Lap(ref t0);
        CpuBlas.Rows(n, (r0, r1) =>
        {
        for (int j = r0; j < r1; j++)
        {
            float* o = output + (long)j * (na + 1);
            CpuBlas.Axpy(1, headB, o, na + 1);
            if (actK > 0) ActHead(o, bufU + (long)j * 4 * actK, idx[j], rowptr, col, val, limit);
        }
        });
        TRest += Lap(ref t0);
        if (Extra != null)
        {
            int tot = n * (na + 1); float s = 1f / (Extra.Count + 1);
            foreach (CpuMlp m in Extra) CpuBlas.Axpy(1, m.Run(n, rowptr, col, val, idx, limit), output, tot);
            for (int i = 0; i < tot; i++) output[i] *= s;
        }
        return output;
    }

    /// <summary>y += B ((A x) * mask) over the slots whose key input (a character or gem one-hot column) is on.</summary>
    void Adapt(int k, int g, int* rowptr, ushort* col, float* val, int limit, float* x, float* y, int inW, int W)
    {
        float* A = (float*)adA[k], B = (float*)adB[k]; float* r = stackalloc float[64]; float** px = stackalloc float*[64];
        for (int i = rowptr[g]; i < rowptr[g + 1]; i++)
        {
            int c = col[i]; if (c >= 2 * (adNc + adNg) || c >= limit) continue;
            int s0 = c < 2 * adNc ? c * adRc : 2 * adNc * adRc + (c - 2 * adNc) * adRg, cnt = c < 2 * adNc ? adRc : adRg;
            for (int s = s0; s < s0 + cnt; s += 64)
            {
                int m = Math.Min(64, s0 + cnt - s);
                CpuBlas.Dots(A + (long)s * inW, x, inW, m, r);
                for (int t = 0; t < m; t++) { r[t] *= val[i]; px[t] = B + (long)(s + t) * W; }
                CpuBlas.Axpys(m, r, px, y, W);
            }
        }
    }

    /// <summary>logit[verb * nr + rank] += u[verb] . G[side's character and gem, rank] (GpuMlp's act_add).</summary>
    void ActHead(float* o, float* u, int g, int* rowptr, ushort* col, float* val, int limit)
    {
        for (int i = 0; i < 4 * actK; i++) u[i] += actUB[i];
        int c0 = 0, c1 = 0, g0 = 0, g1 = 0;
        for (int i = rowptr[g]; i < rowptr[g + 1]; i++)
        {
            int c = col[i]; if (val[i] <= 0.5f || c >= limit) continue;
            if (c < actNc) c0 = Math.Max(c0, c); else if (c < 2 * actNc) c1 = Math.Max(c1, c - actNc);
            else if (c < 2 * actNc + actNg) g0 = Math.Max(g0, c - 2 * actNc); else if (c < 2 * actNc + 2 * actNg) g1 = Math.Max(g1, c - 2 * actNc - actNg);
        }
        for (int a = 0; a < 4 * actNr; a++)
        {
            int v = a / actNr, rk = a % actNr, c = v < 2 ? c0 : c1, gm = v < 2 ? g0 : g1;
            o[a] += CpuBlas.Dot(u + v * actK, actG + (((long)c * actNg + gm) * actNr + rk) * actK, actK);
        }
    }

    /// <summary>y = relu(y), or relu(LayerNorm(y)) with torch's biased variance and eps 1e-5, each group on its own.</summary>
    void Activate(float* y, int l)
    {
        if (stride != 3) { Relu(y, outF[l]); return; }
        int o = 0;
        foreach (int n in lnGroups)
        {
            float* z = y + o, g = lnG[l] + o, be = lnB[l] + o; int i = 0;
            float mean = Sum(z, n) / n, q = 0;
            if (Vector128.IsHardwareAccelerated)
            {
                var m = Vector128.Create(mean); Vector128<float> q0 = default, q1 = default;
                for (; i + 8 <= n; i += 8) { var d0 = Vector128.Load(z + i) - m; var d1 = Vector128.Load(z + i + 4) - m; q0 += d0 * d0; q1 += d1 * d1; }
                q = Vector128.Sum(q0 + q1);
            }
            for (; i < n; i++) q += (z[i] - mean) * (z[i] - mean);
            float inv = 1 / MathF.Sqrt(q / n + 1e-5f); i = 0;
            if (Vector128.IsHardwareAccelerated)
            {
                var m = Vector128.Create(mean); var iv = Vector128.Create(inv);
                for (; i + 4 <= n; i += 4) Vector128.Max((Vector128.Load(z + i) - m) * iv * Vector128.Load(g + i) + Vector128.Load(be + i), Vector128<float>.Zero).Store(z + i);
            }
            for (; i < n; i++) z[i] = Math.Max(0, (z[i] - mean) * inv * g[i] + be[i]);
            o += n;
        }
    }

    static float Sum(float* z, int n)
    {
        int i = 0; float s = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            Vector128<float> a = default, c = default;
            for (; i + 8 <= n; i += 8) { a += Vector128.Load(z + i); c += Vector128.Load(z + i + 4); }
            s = Vector128.Sum(a + c);
        }
        for (; i < n; i++) s += z[i];
        return s;
    }

    static void Relu(float* z, int n) { for (int i = 0; i < n; i++) if (z[i] < 0) z[i] = 0; }

    public override void Dispose()
    {
        if (Extra != null) foreach (var m in Extra) m.Dispose();
        foreach (var p in owned) NativeMemory.AlignedFree((void*)p);
        owned.Clear();
    }
}
