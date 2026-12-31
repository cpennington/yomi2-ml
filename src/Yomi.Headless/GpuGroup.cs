namespace Yomi.Headless;

/// <summary>
/// The opponents' nets of a batch in one pass (2026-12-31, speed; YOMI_HUB_TOGETHER=1). A main draws about 11 opponents a call, and each has a handful of
/// rows in a batch. One graph a net means some 13 small kernels for each. Here the rows lie in blocks of R (YOMI_HUB_BLOCK, default 16), every block belongs to one net, and
/// each kernel runs once for all blocks: a batched GEMM with every block's own weights, and the kernels of GpuMlp and HubBatch with the weights looked up
/// by the row's block. The nets must have the same shape (GpuMlp.ShapeOf); their weights stay where GpuMlp keeps them. A recorded graph holds only the
/// tables' addresses, so it is good for any nets of the shape: a net that is new in a call needs no graphs of its own.
/// The same numbers as one net after another up to rounding, and the same draws (a row's place in its net's list picks its random number).
/// YOMI_HUB_TOGETHER=check: also runs each net by itself and prints how far apart the two are.
/// </summary>
public sealed unsafe class GpuGroup : IDisposable
{
    /// <summary>Most blocks of a batch.</summary>
    public const int Most = 64;
    public static readonly int R = int.TryParse(Environment.GetEnvironmentVariable("YOMI_HUB_BLOCK"), out var r) && r is >= 8 and <= 64 ? r : 16;
    static readonly string Mode = Environment.GetEnvironmentVariable("YOMI_HUB_TOGETHER");
    public static bool On => Mode is "1" or "check"; public static bool Check => Mode == "check";

    static IntPtr fPtrs, fGather, fAd, fLn, fBias, fAct, fSample;

    /// <summary>The kernels' source: those of GpuMlp and HubBatch with a prologue that finds the row's block and its net's weights, so the arithmetic is the same text.</summary>
    internal static string Source()
    {
        const string Args = "const Ent* ent, const float* const* tab, int P, int cap, int R, ";
        static string Kernel(string src, string name, params (string old, string now)[] subs)
        {
            src = src.Replace("\r\n", "\n");
            int a = src.IndexOf($"extern \"C\" __global__ void {name}("), b = src.IndexOf("\n}", a) + 2;
            string k = src[a..b];
            foreach (var (old, now) in subs.Prepend(($"void {name}(", $"void g_{name}({Args}")))
            {
                if (k.Split(old).Length != 2) throw new InvalidOperationException($"kernel {name}: \"{old}\" is there {k.Split(old).Length - 1} times");
                k = k.Replace(old, now);
            }
            return k;
        }
        string m = GpuMlp.Src, h = HubBatch.Src.Replace("\r\n", "\n");
        return @"
struct Ent { int net, first, count, place; };
#define BLOCK(r) const Ent en_ = ent[(r) / R]; if ((r) % R >= en_.count) return; const float* const* wt_ = tab + (long long)en_.net * P;
extern ""C"" __global__ void g_ptrs(const Ent* ent, const float* const* tab, int P, const int* which, int nw, int most, int n, const float** out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nw * n) return;
    int w = i / n, e = i % n; out[w * most + e] = tab[(long long)ent[e].net * P + which[w]];
}
extern ""C"" __global__ void g_bias(const Ent* ent, const float* const* tab, int P, int R, float* y, int ib, int n, int w) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (long long)n * w) return;
    y[i] = y[i] + tab[(long long)ent[(i / w) / R].net * P + ib][i % w];
}
" + Kernel(m, "gather", ("int g = idx[j]; if (g < 0) return;", "BLOCK(j) int g = idx[(long long)en_.place * cap + en_.first + j % R];"))
  + "\n" + Kernel(m, "ad_sparse", ("const float* A, const float* Bt,", "int iA, int iBt,"), ("if (r >= n) return;", "if (r >= n) return; BLOCK(r) const float* A = wt_[iA]; const float* Bt = wt_[iBt];"))
  + "\n" + Kernel(m, "bias_ln_relu", ("const float* b, const float* g, const float* be,", "int ib, int ig, int ibe,"),
                  ("if (r >= n) return;", "if (r >= n) return; BLOCK(r) const float* b = wt_[ib]; const float* g = wt_[ig]; const float* be = wt_[ibe];"))
  + "\n" + Kernel(m, "act_add", ("const float* G,", "int iG,"), ("if (r >= n) return;", "if (r >= n) return; BLOCK(r) const float* G = wt_[iG];"))
  + "\n" + h[h.IndexOf("__device__ double uniform")..h.IndexOf("extern \"C\"")]
  + Kernel(h, "sample", ("int g = idx[j]; if (g < 0) return;", "BLOCK(j) int g = idx[(long long)en_.place * cap + en_.first + j % R];"),
           ("ctr = prm[1 + ni];", "ctr = prm[1 + en_.place] + en_.first + j % R;"), ("uniform(seed, ctr + j)", "uniform(seed, ctr)")) + "\n";
    }

    readonly IntPtr stream, blas; readonly string shape; readonly int cap, L, nf, na, hidden, P, wmax;
    readonly (int[] inF, int[] outF, int[] ln, int hidden, int adS, int adFirst, int ads, int nc, int ng, int rc, int rg, int actK, int actNc, int actNg, int actNr) z;
    readonly int[] which;   // the weights the GEMMs read: each layer's, the head's, act.u's
    readonly IntPtr dTab, dWhich, dW, dX, dH0, dH1, dOut, dU, dGoff, pX, pH0, pH1, pOut, pU;
    readonly Dictionary<(HubBatch hb, int blocks, bool greedy), IntPtr> graphs = new(); readonly Dictionary<HubBatch, int> gen = new();
    GpuMlp[] nets = [];

    int IAd => 4 * L; int IHead => 4 * L + 2 * z.ads;

    /// <summary>Room for cap nets shaped as net; its work goes to stream s with cuBLAS handle h.</summary>
    public GpuGroup(GpuMlp net, int cap, IntPtr s, IntPtr h, string arch)
    {
        stream = s; blas = h; shape = net.Shape; this.cap = cap; z = net.Sizes; L = z.inF.Length; nf = net.Features; na = net.Actions; hidden = z.hidden; P = net.Weights().Length;
        wmax = z.outF.Max();
        if (fPtrs == IntPtr.Zero)
        {
            var mod = Cuda.Module(Source(), arch);
            fGather = Cuda.Function(mod, "g_gather"); fAd = Cuda.Function(mod, "g_ad_sparse"); fLn = Cuda.Function(mod, "g_bias_ln_relu"); fBias = Cuda.Function(mod, "g_bias");
            fAct = Cuda.Function(mod, "g_act_add"); fSample = Cuda.Function(mod, "g_sample"); fPtrs = Cuda.Function(mod, "g_ptrs");
        }
        which = [.. Enumerable.Range(0, L).Select(i => 4 * i), IHead, .. z.actK > 0 ? [IHead + 2] : Array.Empty<int>()];
        long rows = (long)Most * R;
        dTab = Cuda.Malloc(8L * cap * P); dW = Cuda.Malloc(8L * Most * which.Length);
        dX = Cuda.Malloc(4 * rows * nf); dH0 = Cuda.Malloc(4 * rows * wmax); dH1 = Cuda.Malloc(4 * rows * wmax); dOut = Cuda.Malloc(4 * rows * (na + 1));
        if (z.actK > 0) dU = Cuda.Malloc(4 * rows * 4 * z.actK);
        dWhich = Up(which); var off = new int[z.ln.Length + 1]; for (int k = 0; k < z.ln.Length; k++) off[k + 1] = off[k] + z.ln[k]; dGoff = Up(off);
        // a block's place in a buffer w wide
        IntPtr Blocks(IntPtr d, int w) => Up(Enumerable.Range(0, Most).Select(e => (long)d + 4L * e * R * w).ToArray());
        pX = Blocks(dX, nf); pH0 = Blocks(dH0, hidden); pH1 = Blocks(dH1, hidden); pOut = Blocks(dOut, na + 1); if (z.actK > 0) pU = Blocks(dU, 4 * z.actK);
    }

    IntPtr Up<T>(T[] a) where T : unmanaged { var d = Cuda.Malloc((long)sizeof(T) * a.Length); To(d, a); return d; }
    void To<T>(IntPtr d, T[] a) where T : unmanaged { fixed (T* p = a) { Cuda.H2D(d, (IntPtr)p, (long)sizeof(T) * a.Length, stream); Cuda.Sync(stream); } }

    /// <summary>Whether a net can be in a group at all: LayerNorm layers of one width, no ensemble.</summary>
    public static bool Takes(HubNet n) => n is GpuMlp g && g.Groups && g.Shape != null && g.Sizes.outF.All(w => w == g.Sizes.hidden);
    public bool Fits(GpuMlp n, int count) => n.Shape == shape && count <= cap;

    /// <summary>The nets of a call. Their weights' places go to the device; the recorded graphs stay.</summary>
    public void Set(GpuMlp[] nets) { this.nets = nets; To(dTab, nets.SelectMany(n => n.Weights()).ToArray()); }

    /// <summary>Puts nets' rows into blocks (hb.Ent), given each net's place in the batch and its row count. A net with more than 8 blocks of rows, or for which no block is left, runs by itself. Returns the blocks and who is in them.</summary>
    public int Fill(HubBatch hb, ReadOnlySpan<int> place, ReadOnlySpan<int> count, Span<bool> inside)
    {
        int n = 0;
        for (int k = 0; k < place.Length; k++)
        {
            int need = (count[k] + R - 1) / R; inside[k] = need is > 0 and <= 8 && n + need <= Most;
            if (!inside[k]) continue;
            for (int j = 0; j < need; j++, n++) { int* e = hb.Ent + 4 * n; e[0] = k; e[1] = j * R; e[2] = Math.Min(R, count[k] - j * R); e[3] = place[k]; }
        }
        for (int e = n; e < Blocks(n); e++) { hb.Ent[4 * e] = 0; hb.Ent[4 * e + 1] = 0; hb.Ent[4 * e + 2] = 0; hb.Ent[4 * e + 3] = 0; }   // empty blocks of the graph
        return n;
    }

    /// <summary>Blocks a graph runs for n: multiples of 4.</summary>
    static int Blocks(int n) => Math.Min(Most, (n + 3) / 4 * 4);

    /// <summary>The pass and the draws of n blocks, queued on the group's stream.</summary>
    public void Run(HubBatch hb, int n, bool greedy, bool useGraphs)
    {
        int b = Blocks(n);
        if (!useGraphs) { Enqueue(hb, b, greedy); return; }
        if (gen.GetValueOrDefault(hb, -1) != hb.Gen)   // the batch's buffers moved
        {
            foreach (var k in graphs.Keys.Where(k => k.hb == hb).ToList()) { Cuda.GraphExecDestroy(graphs[k]); graphs.Remove(k); }
            gen[hb] = hb.Gen;
        }
        if (!graphs.TryGetValue((hb, b, greedy), out var exec))
        {
            using var alone = Cuda.Alone();
            Cuda.BeginCapture(stream); Enqueue(hb, b, greedy); graphs[(hb, b, greedy)] = exec = Cuda.EndCapture(stream);
        }
        Cuda.GraphLaunch(exec, stream);
    }

    void Launch(IntPtr f, long blocks, int threads, params long[] args)   // ints and pointers, each in eight bytes (little-endian)
    {
        fixed (long* a = args) { var p = new IntPtr[args.Length]; for (int i = 0; i < p.Length; i++) p[i] = (IntPtr)(a + i); Cuda.Launch(f, (uint)blocks, (uint)threads, stream, p); }
    }

    void Enqueue(HubBatch hb, int blocks, bool greedy)
    {
        int n = blocks * R; var at = hb.Places; long ent = at.ent, tab = dTab;
        IntPtr W(int i) => dW + (nint)(8L * i * Most);
        Launch(fPtrs, (which.Length * blocks + 63) / 64, 64, ent, tab, P, dWhich, which.Length, Most, blocks, dW);
        Cuda.Memset(dX, 4L * n * nf, stream);
        Launch(fGather, n, 64, ent, tab, P, hb.CapRows, R, hb.DRow, hb.DIn, at.idx, dX, n, nf, 0);
        IntPtr x = dX, px = pX, y = dH0, py = pH0;
        for (int i = 0; i < L; i++)
        {
            Cuda.LinearBatched(blas, px, W(i), py, R, z.inF[i], z.outF[i], blocks);
            int k = i - z.adFirst;
            if (z.adS > 0 && k >= 0 && k < z.ads)
                Launch(fAd, n, 256, ent, tab, P, hb.CapRows, R, x, IAd + 2 * k, IAd + 2 * k + 1, dX, y, n, z.inF[i], z.outF[i], nf, z.nc, z.rc, z.ng, z.rg);
            Launch(fLn, (long)n * z.ln.Length, 256, ent, tab, P, hb.CapRows, R, y, 4 * i + 1, 4 * i + 2, 4 * i + 3, n, z.outF[i], z.ln.Length, dGoff);
            (x, px) = (y, py); (y, py) = y == dH0 ? (dH1, pH1) : (dH0, pH0);
        }
        void Bias(IntPtr d, int ib, int w) => Launch(fBias, ((long)n * w + 255) / 256, 256, ent, tab, P, R, d, ib, n, w);
        Cuda.LinearBatched(blas, px, W(L), pOut, R, hidden, na + 1, blocks); Bias(dOut, IHead + 1, na + 1);
        if (z.actK > 0)
        {
            Cuda.LinearBatched(blas, px, W(L + 1), pU, R, hidden, 4 * z.actK, blocks); Bias(dU, IHead + 3, 4 * z.actK);
            Launch(fAct, n, 64, ent, tab, P, hb.CapRows, R, dX, dOut, dU, IHead + 4, n, nf, na, z.actNr, z.actK, z.actNc, z.actNg);
        }
        Launch(fSample, (32L * n + 127) / 128, 128, ent, tab, P, hb.CapRows, R, dOut, na, n, at.idx, at.mask, greedy ? 1 : 0, at.prm, 0, at.pick, at.lp, at.v);
    }

    // ---- check mode: the same rows through each net by itself
    long rowsSeen, best; double klSum, klMax, diffMax;

    /// <summary>After Run and a wait for it: the logits of n blocks against those of each net by itself (EnqueueGather), over the legal actions.</summary>
    public void Compare(HubBatch hb, int n)
    {
        int w = na + 1; var g = new float[n * R * w]; fixed (float* p = g) Cuda.D2H((IntPtr)p, dOut, 4L * g.Length, stream);
        Cuda.Sync(stream);
        for (int e = 0; e < n; e++)
        {
            int* t = hb.Ent + 4 * e; if (t[1] != 0) continue;
            var net = nets[t[0]]; int cnt = 0; for (int f = e; f < n && hb.Ent[4 * f] == t[0]; f++) cnt += hb.Ent[4 * f + 2];
            var o = new float[cnt * w]; net.Use(stream, blas); var d = net.EnqueueGather(cnt, hb.DRow, hb.DIn, hb.DIdx(t[3]), 0);
            fixed (float* p = o) Cuda.D2H((IntPtr)p, d, 4L * o.Length, stream); Cuda.Sync(stream);
            for (int j = 0; j < cnt; j++)
            {
                byte* mask = hb.Mask + (long)hb.Idx[(long)t[3] * hb.CapRows + j] * na; int a0 = j * w, b0 = (e * R + j) * w; double za = 0, zb = 0, ma = -1e30, mb = -1e30; int pa = -1, pb = -1;
                for (int a = 0; a < na; a++) if (mask[a] != 0) { if (o[a0 + a] > ma) { ma = o[a0 + a]; pa = a; } if (g[b0 + a] > mb) { mb = g[b0 + a]; pb = a; } }
                if (pa < 0) continue;
                for (int a = 0; a < na; a++) if (mask[a] != 0) { za += Math.Exp(o[a0 + a] - ma); zb += Math.Exp(g[b0 + a] - mb); }
                double kl = 0;
                for (int a = 0; a < na; a++)
                    if (mask[a] != 0) { double la = o[a0 + a] - ma - Math.Log(za), lb = g[b0 + a] - mb - Math.Log(zb); kl += Math.Exp(la) * (la - lb); diffMax = Math.Max(diffMax, Math.Abs(o[a0 + a] - g[b0 + a])); }
                diffMax = Math.Max(diffMax, Math.Abs(o[a0 + na] - g[b0 + na])); rowsSeen++; klSum += kl; klMax = Math.Max(klMax, kl); if (pa == pb) best++;
            }
        }
    }
    public string Report() => FormattableString.Invariant($"together: {rowsSeen} rows, largest logit difference {diffMax:E2}, KL mean {klSum / Math.Max(1, rowsSeen):E2} max {klMax:E2}, same first choice {100.0 * best / Math.Max(1, rowsSeen):F3} %");

    public void Dispose()
    {
        foreach (var g in graphs.Values) Cuda.GraphExecDestroy(g);
        foreach (var p in new[] { dTab, dWhich, dW, dX, dH0, dH1, dOut, dU, dGoff, pX, pH0, pH1, pOut, pU }) if (p != IntPtr.Zero) Cuda.Free(p);
    }
}
