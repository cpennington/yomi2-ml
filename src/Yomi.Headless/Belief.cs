namespace Yomi.Headless;

/// <summary>
/// Hand guesser for OpenerSearch (python/belief.py): from the public features at a combat opener, a logit correction
/// z[rank] over uniform dealing. When the search redraws the opponent's hidden hand, each candidate card of rank r is
/// drawn with weight exp(z[r]) (z = 0: today's uniform redraw). Loaded from YOMI_BELIEF (hub weights format: l0, l1,
/// out); YOMI_BELIEF_MIX (default 1) scales z, so 0.5 is halfway between uniform and the guesser.
/// </summary>
public sealed class Belief
{
    readonly List<(float[] w, float[] b, int nIn, int nOut)> layers = new();   // ReLU after each but the last
    readonly double mix;

    public static readonly Belief Shared = Load();

    static Belief Load()
    {
        var p = Environment.GetEnvironmentVariable("YOMI_BELIEF");
        if (string.IsNullOrEmpty(p)) return null;
        var mix = double.TryParse(Environment.GetEnvironmentVariable("YOMI_BELIEF_MIX"),
                                  System.Globalization.CultureInfo.InvariantCulture, out var m) ? m : 1.0;
        return new Belief(GpuMlp.ReadWeights(p), mix);
    }

    Belief(Dictionary<string, (int[] shape, float[] data)> sd, double mix)
    {
        // python/belief.py BeliefNet: body.0, body.2, ... then out (older files: l0, l1, out)
        var names = sd.ContainsKey("l0.weight") ? new List<string> { "l0", "l1" }
            : Enumerable.Range(0, 64).Select(i => $"body.{2 * i}").TakeWhile(n => sd.ContainsKey(n + ".weight")).ToList();
        names.Add("out");
        foreach (var n in names)
        {
            var (s, w) = sd[n + ".weight"];
            layers.Add((w, sd[n + ".bias"].data, s[1], s[0]));
        }
        this.mix = mix;
    }

    /// <summary>z per rank for features x (only the first columns the net takes are read; the first layer skips zeros).</summary>
    public double[] Z(float[] x)
    {
        var (w0, b0, nIn, nH) = layers[0];
        var h = (float[])b0.Clone();
        int n = Math.Min(nIn, x.Length);
        for (int c = 0; c < n; c++)
        {
            float v = x[c]; if (v == 0) continue;
            for (int i = 0; i < nH; i++) h[i] += w0[i * nIn + c] * v;
        }
        for (int l = 1; l < layers.Count; l++)
        {
            for (int i = 0; i < h.Length; i++) if (h[i] < 0) h[i] = 0;
            var (w, b, ni, no) = layers[l];
            var y = new float[no];
            for (int i = 0; i < no; i++) { float s = b[i]; int o = i * ni; for (int j = 0; j < ni; j++) s += w[o + j] * h[j]; y[i] = s; }
            h = y;
        }
        var z = new double[h.Length];
        for (int r = 0; r < h.Length; r++) z[r] = mix * Math.Clamp(h[r], -10f, 10f);
        return z;
    }
}
