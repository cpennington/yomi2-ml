using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Yomi.Headless;

/// <summary>A dense feature row's nonzero columns and values, appended in column order (what selfplay-serve sends the
/// hub). 8 columns per compare: a bit mask of the nonzeros, then one step per set bit (2026-12-15, speed; the
/// same output as testing each column, -0 counted as zero as before).</summary>
public static class Sparse
{
    public static int Append(ReadOnlySpan<float> x, List<ushort> idx, List<float> val)
    {
        int c = 0, n = x.Length, i = 0;
        ref float r0 = ref MemoryMarshal.GetReference(x);
        if (Vector256.IsHardwareAccelerated)
        {
            for (; i + 8 <= n; i += 8)
            {
                uint bits = ~Vector256.Equals(Vector256.LoadUnsafe(ref r0, (nuint)i), Vector256<float>.Zero).ExtractMostSignificantBits() & 0xFFu;
                while (bits != 0)
                {
                    int j = i + BitOperations.TrailingZeroCount(bits);
                    idx.Add((ushort)j); val.Add(x[j]); c++;
                    bits &= bits - 1;
                }
            }
        }
        for (; i < n; i++) if (x[i] != 0) { idx.Add((ushort)i); val.Add(x[i]); c++; }
        return c;
    }
}
