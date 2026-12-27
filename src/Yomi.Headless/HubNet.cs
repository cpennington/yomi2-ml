namespace Yomi.Headless;

/// <summary>A loaded policy network of selfplay-hub, whatever runs it: GpuMlp (CUDA, Gpu.cs) or CpuMlp (CpuNet.cs; the
/// Mac's hub, and any PC without an NVIDIA GPU).</summary>
public abstract unsafe class HubNet : IDisposable
{
    /// <summary>An ensemble (2026-12-17): the other nets whose output logits and value are averaged with this net's (the mean of the logits is the normalized geometric mean of the move probabilities).</summary>
    public List<HubNet> Extra;
    /// <summary>The names and shapes of its weights (GpuMlp.ShapeOf): a net's buffers and graphs can take the weights of any net with the same; and its place among the nets of the call that used it last.</summary>
    public string Shape; public int Place = -1;
    public abstract int Features { get; }
    public abstract int Actions { get; }
    public abstract int MaxRows { get; }
    /// <summary>New weights of the same shapes copied into this net's buffers. False if a shape differs.</summary>
    public abstract bool TryLoad(Dictionary<string, (int[] shape, float[] data)> sd);
    /// <summary>Forward n rows given in CSR form: n x (actions + 1), logits then the raw value (valid until the next call).</summary>
    public abstract float* Forward(int n, int[] rowptr, int[] col, float[] val);
    public abstract void Dispose();
}
