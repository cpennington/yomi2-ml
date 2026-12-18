using System.Text;

namespace Yomi.Mini;

/// <summary>Minimal writer for numpy .npy files (version 1.0, little-endian, C order).</summary>
public static class Npy
{
    public static void Write(string path, float[] data, params int[] shape) => WriteStream(path, "<f4", shape, data.LongLength, f =>
    {
        // in chunks: a single byte[] cannot hold more than 2 GB (hand-5 feature arrays are 4 GB)
        const int chunk = 1 << 22;
        for (long i = 0; i < data.LongLength; i += chunk)
            f.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan((int)i, (int)Math.Min(chunk, data.LongLength - i))));
    });

    /// <summary>float32 data stored as float16 ("<f2"): half the size; exact for the k/n feature values up to ~2e-4.</summary>
    public static void WriteHalf(string path, float[] data, params int[] shape) => WriteStream(path, "<f2", shape, data.LongLength, f =>
    {
        var b = new byte[1 << 24];
        for (long i = 0; i < data.LongLength; i += b.Length / 2)
        {
            int n = (int)Math.Min(b.Length / 2, data.LongLength - i);
            for (int k = 0; k < n; k++) BitConverter.TryWriteBytes(b.AsSpan(2 * k, 2), (Half)data[i + k]);
            f.Write(b, 0, n * 2);
        }
    });
    public static void Write(string path, sbyte[] data, params int[] shape) => Write(path, "|i1", shape, (byte[])(Array)data);
    public static void Write(string path, byte[] data, params int[] shape) => Write(path, "|u1", shape, data);
    public static void Write(string path, int[] data, params int[] shape)
    {
        var b = new byte[data.Length * 4];
        Buffer.BlockCopy(data, 0, b, 0, b.Length);
        Write(path, "<i4", shape, b);
    }

    static void Write(string path, string descr, int[] shape, byte[] bytes) => WriteStream(path, descr, shape, bytes.Length, f => f.Write(bytes));

    static void WriteStream(string path, string descr, int[] shape, long count, Action<FileStream> body)
    {
        string shp = shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";
        string header = $"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shp}, }}";
        int total = 10 + header.Length + 1;
        header += new string(' ', (64 - total % 64) % 64) + "\n";
        using var f = File.Create(path);
        f.Write([0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0]);
        f.Write(BitConverter.GetBytes((ushort)header.Length));
        f.Write(Encoding.ASCII.GetBytes(header));
        body(f);
    }
}
