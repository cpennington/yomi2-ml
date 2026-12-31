using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;

namespace Yomi.Headless;

public static unsafe partial class SelfPlayHub
{
    const int WriteThreads = 4, WritePiece = 4 << 20;

    /// <summary>The rows file's bytes into shared memory, by four threads at once (2026-12-30, speed). A main's update waits for them: through a stream, on one thread, its 230 MB took over 0.09 s
    /// (job 1237a). The threads are its own, not the pool's, which may start late (SideBySide.cs), nor SideBySide's, which the next call uses meanwhile.</summary>
    static void WriteRows(Rows rows, int n, MemoryMappedFile map, long bytes)
    {
        using var view = map.CreateViewAccessor(0, bytes); byte* p = null; view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        try
        {
            byte* to = p + view.PointerOffset; ((int*)to)[0] = n; ((int*)to)[1] = NF; ((int*)to)[2] = NA; long at = 12;
            var pieces = new List<Action>();
            void Put<T>(List<T> l) where T : unmanaged
            {
                int all = MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(l)).Length; byte* mine = to + at; at += all;
                for (int o = 0; o < all; o += WritePiece)
                {
                    int from = o, len = Math.Min(WritePiece, all - o);
                    pieces.Add(() => MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(l)).Slice(from, len).CopyTo(new Span<byte>(mine + from, len)));
                }
            }
            Put(rows.Key); Put(rows.Actor); Put(rows.Act); Put(rows.Lp); Put(rows.V); Put(rows.Nnz); Put(rows.Col); Put(rows.Val); Put(rows.Mask);
            if (at != bytes) throw new InvalidDataException($"rows of {at} bytes in a place for {bytes}");
            int next = -1; Exception error = null;
            void Work()
            {
                try { for (int i; (i = Interlocked.Increment(ref next)) < pieces.Count;) pieces[i](); }
                catch (Exception e) { Interlocked.CompareExchange(ref error, e, null); }
            }
            var threads = Enumerable.Range(1, WriteThreads - 1).Select(_ => new Thread(Work) { IsBackground = true, Name = "rows" }).ToList();
            foreach (var t in threads) t.Start(); Work(); foreach (var t in threads) t.Join();
            if (error != null) throw new InvalidOperationException("rows not copied", error);
        }
        finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
    }
}
