using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using Yomi.Headless;

namespace Yomi.NetBot;

/// <summary>
/// A trained policy network playing one seat: FullEncoder features from the game object, a CPU forward pass of the
/// MLP (body of Linear [+ LayerNorm] + ReLU layers, then the policy head), and a move sampled from the softmax over
/// legal actions. Plays like a net seat in selfplay-serve: copies of one rank are one action (the first legal copy is
/// played); within a turn a move whose only follow-up was backing out is dropped, Bare Your Soul toggles stop after 8,
/// with no-backout cancel/undo are hidden while anything else is legal, and past the turn budget the caller lets the
/// built-in AI finish the turn (<see cref="Pick.Rescue"/>).
///
/// Two inputs, read through <c>open(name)</c> (files in a folder, or embedded resources):
///   net.bin   weights in the hub's format (python/export_netbot.py)
///   vocab.txt "P phase" and "M move template" lines from data/full/vocab.json, "C character" and "G gem" one-hot
///             orders as in training (the client changes the engine's gem list), "F n" the encoder width, "E NAME=value" environment settings the
///             encoder reads (e.g. YOMI_SPEED_INPUTS=1), "O name value" play options (no-backout, turn-budget, max-toggles)
/// </summary>
public sealed class NetBot
{
    FullEncoder enc;
    readonly (List<string> phases, List<string> moves) vocab;
    readonly List<YCharacter> charList = new();
    readonly List<YGemColor> gemList = new();
    int expectFeatures;
    readonly List<(float[] w, float[] b, float[] g, float[] s, int inF, int outF)> layers = new();
    float[] piW, piB, vW, vB;
    // Character and gem adapters (python/char_adapter.py): layer first+k gets B ((A h) * mask) added to its pre-activation, the mask picking
    // the four slots of the one-hot keys (my character, the opponent's, my gem, the opponent's); null when the net has none.
    float[][] adA, adB; int adS, adNc, adNg, adRc, adRg, adFirst;
    int nf, na, hidden;
    bool noBackout; int turnBudget = 200, maxToggles = 8;
    public float Temperature = 1f;
    public int Features => nf;
    public string Summary => $"{layers.Count} layers x {hidden}{(layers[0].g != null ? " (LayerNorm)" : "")}, {nf} inputs{(enc != null ? $" (encoder {enc.Features})" : "")}, " +
                             $"{na} actions; no-backout {noBackout}, turn budget {turnBudget}";

    // Per-game state (one match at a time in the client; the headless check keeps one bot per game).
    readonly Rules rules = new();

    /// <summary>The per-turn play rules' memory of one game: dead ends, Bare Your Soul toggles, moves this turn. The look-ahead planner gives every copy of the game its own.</summary>
    internal sealed class Rules
    {
        public readonly HashSet<string> Dead = new();
        public int Turn = -1, TurnMoves, Toggles;
        string prevKey; int prevActor = -1;

        public Rules Clone()
        {
            var c = new Rules { Turn = Turn, TurnMoves = TurnMoves, Toggles = Toggles, prevKey = prevKey, prevActor = prevActor };
            foreach (var k in Dead) c.Dead.Add(k);
            return c;
        }

        public void Reset() { Dead.Clear(); Turn = -1; TurnMoves = 0; Toggles = 0; prevKey = null; prevActor = -1; }

        void NewTurn(int t)
        {
            if (t < Turn) Reset();   // a new match
            if (t != Turn) { Dead.Clear(); Turn = t; TurnMoves = 0; Toggles = 0; }
        }

        /// <summary>A decision is reached: the last move is a dead end if its only follow-up is backing out.</summary>
        public void Enter(Actions.Decision d, int turnNumber)
        {
            NewTurn(turnNumber);
            if (prevKey != null && prevActor == d.Actor && OnlyBackOut(d.Moves)) Dead.Add(prevKey);
        }

        public void Observe(string phase, string move, int actor, int turnNumber)
        {
            NewTurn(turnNumber);
            TurnMoves++;
            if (move.StartsWith("c_toggle_")) Toggles++;
            prevKey = phase + "|" + move; prevActor = actor;
        }
    }

    public NetBot(string dir) : this(name => File.OpenRead(Path.Combine(dir, name))) { }

    public NetBot(Func<string, Stream> open)
    {
        var phases = new List<string>(); var moves = new List<string>();
        using (var r = new StreamReader(open("vocab.txt")))
            for (string line; (line = r.ReadLine()) != null;)
            {
                if (line.StartsWith("P ")) phases.Add(line.Substring(2));
                else if (line.StartsWith("M ")) moves.Add(line.Substring(2));
                else if (line.StartsWith("C ")) charList.Add((YCharacter)Enum.Parse(typeof(YCharacter), line.Substring(2)));
                else if (line.StartsWith("G ")) gemList.Add((YGemColor)Enum.Parse(typeof(YGemColor), line.Substring(2)));
                else if (line.StartsWith("F ")) expectFeatures = int.Parse(line.Substring(2));
                else if (line.StartsWith("E "))
                {
                    int eq = line.IndexOf('=');
                    Environment.SetEnvironmentVariable(line.Substring(2, eq - 2), line.Substring(eq + 1));
                }
                else if (line.StartsWith("O "))
                {
                    var p = line.Split(' ');
                    if (p[1] == "no-backout") noBackout = p[2] == "1";
                    else if (p[1] == "turn-budget") turnBudget = int.Parse(p[2]);
                    else if (p[1] == "max-toggles") maxToggles = int.Parse(p[2]);
                }
            }
        vocab = (phases, moves);
        Dictionary<string, (int[] shape, float[] data)> sd;
        using (var s = open("net.bin")) sd = LoadWeights(s);
        bool ln = sd.TryGetValue("body.1.weight", out var b1) && b1.shape.Length == 1;
        int stride = ln ? 3 : 2;
        for (int i = 0; sd.ContainsKey($"body.{stride * i}.weight"); i++)
        {
            var (ws, w) = sd[$"body.{stride * i}.weight"];
            if (ws.Length != 2) throw new InvalidDataException($"body.{stride * i}.weight is not a matrix");
            layers.Add((w, sd[$"body.{stride * i}.bias"].data,
                        ln ? sd[$"body.{stride * i + 1}.weight"].data : null, ln ? sd[$"body.{stride * i + 1}.bias"].data : null, ws[1], ws[0]));
        }
        if (sd.Keys.Any(k => k.StartsWith("act") || k == "ln_groups"))
            throw new InvalidDataException("net.bin has a move head or grouped LayerNorm, which NetBot does not run");
        if (sd.TryGetValue("ad.dims", out var dims))
        {
            adNc = (int)Math.Round(dims.data[0]); adNg = (int)Math.Round(dims.data[1]); adRc = (int)Math.Round(dims.data[2]); adRg = (int)Math.Round(dims.data[3]); adFirst = (int)Math.Round(dims.data[4]);
            adS = 2 * adNc * adRc + 2 * adNg * adRg;
            int nl = layers.Count - adFirst;
            adA = new float[nl][]; adB = new float[nl][];
            for (int k = 0; k < nl; k++) { adA[k] = sd[$"ad.A.{k}"].data; adB[k] = sd[$"ad.B.{k}"].data; }
        }
        nf = layers[0].inF; hidden = layers[layers.Count - 1].outF;
        piW = sd["pi.weight"].data; piB = sd["pi.bias"].data; vW = sd["v.weight"].data; vB = sd["v.bias"].data;
        na = sd["pi.weight"].shape[0];
    }

    /// <summary>
    /// The encoder, built on first use: its character and gem lists come from the rules engine's global init, which
    /// the game runs after the drop-in has loaded. Its layout switches are static fields read from the environment, so
    /// it is built only after the "E" lines are set, in a method of its own so the JIT does not initialize FullEncoder
    /// earlier. Throws if the network does not fit it.
    /// </summary>
    public FullEncoder Encoder
    {
        get
        {
            if (enc != null) return enc;
            var e = MakeEncoder(vocab.phases, vocab.moves, charList.Count > 0 ? charList : null, gemList.Count > 0 ? gemList : null);
            if (na != e.Actions) throw new InvalidDataException($"net has {na} actions, encoder {e.Actions}");
            if (nf > e.Features) throw new InvalidDataException($"net has {nf} inputs, encoder only {e.Features} (rules engine not initialized yet?)");
            // the gem block comes after a net's own inputs, so a net from before it plays the same beside one that has it (ReplayReview --also)
            if (expectFeatures > 0 && e.Features != expectFeatures && !(FullEncoder.GemInputs && e.Features == expectFeatures + FullEncoder.GemBlock))
                throw new InvalidDataException($"encoder builds {e.Features} features, the export says {expectFeatures}: a different input layout");
            return enc = e;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static FullEncoder MakeEncoder(List<string> phases, List<string> moves, List<YCharacter> cs, List<YGemColor> gs) => new FullEncoder((phases, moves), cs, gs);

    public static Dictionary<string, (int[] shape, float[] data)> LoadWeights(Stream stream)
    {
        var sd = new Dictionary<string, (int[], float[])>();
        using var r = new BinaryReader(stream);
        int n = r.ReadInt32();
        for (int t = 0; t < n; t++)
        {
            string name = System.Text.Encoding.UTF8.GetString(r.ReadBytes(r.ReadInt32()));
            var shape = new int[r.ReadInt32()];
            int size = 1;
            for (int i = 0; i < shape.Length; i++) { shape[i] = r.ReadInt32(); size *= shape[i]; }
            var data = new float[size];
            Buffer.BlockCopy(r.ReadBytes(4 * size), 0, data, 0, 4 * size);
            sd[name] = (shape, data);
        }
        return sd;
    }

    /// <summary>Logits for every action and the value (tanh) for features x (the first nf are used).</summary>
    public float[] Forward(float[] x, out float value)
    {
        // First layer from the nonzero inputs only (a few hundred of ~2,500).
        var (w0, b0, g0, s0, in0, out0) = layers[0];
        var h = (float[])b0.Clone();
        for (int j = 0; j < in0; j++)
        {
            float xj = x[j]; if (xj == 0) continue;
            for (int o = 0, k = j; o < out0; o++, k += in0) h[o] += w0[k] * xj;
        }
        Norm(h, g0, s0); Relu(h);
        for (int l = 1; l < layers.Count; l++)
        {
            var (w, b, g, s, inF, outF) = layers[l];
            var y = new float[outF];
            for (int o = 0; o < outF; o++) y[o] = b[o] + Dot(w, o * inF, h, inF);
            if (adA != null && l >= adFirst) AddAdapter(y, h, x, l - adFirst);
            Norm(y, g, s); Relu(y); h = y;
        }
        var logits = new float[na];
        for (int a = 0; a < na; a++) logits[a] = piB[a] + Dot(piW, a * hidden, h, hidden);
        value = (float)Math.Tanh(vB[0] + Dot(vW, 0, h, hidden));
        return logits;
    }

    /// <summary>y += B ((A h) * mask(x)) for adapter set k, over the slots whose key input is nonzero.</summary>
    void AddAdapter(float[] y, float[] h, float[] x, int k)
    {
        var A = adA[k]; var B = adB[k]; int n = h.Length;
        for (int col = 0; col < 2 * adNc + 2 * adNg; col++)
        {
            float m = x[col]; if (m == 0) continue;
            int r = col < 2 * adNc ? adRc : adRg, s0 = col < 2 * adNc ? col * adRc : 2 * adNc * adRc + (col - 2 * adNc) * adRg;
            for (int s = s0; s < s0 + r; s++)
            {
                float c = Dot(A, s * n, h, n) * m;
                if (c == 0) continue;
                for (int o = 0; o < y.Length; o++) y[o] += B[o * adS + s] * c;
            }
        }
    }

    /// <summary>torch.nn.LayerNorm (eps 1e-5, biased variance) in place; no-op without a gain.</summary>
    static void Norm(float[] a, float[] g, float[] s)
    {
        if (g == null) return;
        double m = 0; for (int i = 0; i < a.Length; i++) m += a[i];
        m /= a.Length;
        double v = 0; for (int i = 0; i < a.Length; i++) { double d = a[i] - m; v += d * d; }
        v /= a.Length;
        float inv = (float)(1 / Math.Sqrt(v + 1e-5)), mf = (float)m;
        for (int i = 0; i < a.Length; i++) a[i] = (a[i] - mf) * inv * g[i] + s[i];
    }

    static float Dot(float[] w, int off, float[] h, int n)
    {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0; int i = 0;
        for (; i + 3 < n; i += 4)
        {
            s0 += w[off + i] * h[i]; s1 += w[off + i + 1] * h[i + 1];
            s2 += w[off + i + 2] * h[i + 2]; s3 += w[off + i + 3] * h[i + 3];
        }
        for (; i < n; i++) s0 += w[off + i] * h[i];
        return s0 + s1 + s2 + s3;
    }

    static void Relu(float[] a) { for (int i = 0; i < a.Length; i++) if (a[i] < 0) a[i] = 0; }

    static bool IsBackOut(string m) => m.Contains("c_cancel") || m.EndsWith("c_undo");

    static bool OnlyBackOut(List<string> moves) =>
        moves.Count > 0 && moves.All(m => m.EndsWith("c_cancel") || m.EndsWith("c_undo"));

    /// <summary>Forget the per-game state (call at the start of a match).</summary>
    public void Reset() => rules.Reset();

    public sealed class Pick
    {
        public string Move; public float Value; public float Prob; public int Legal; public int TurnMoves;
        /// <summary>Past the turn budget: the built-in AI makes this decision (Move is null).</summary>
        public bool Rescue;
        /// <summary>For the look-ahead planner: the decision with the moves the play rules leave, and the rules' memory at it.</summary>
        internal Actions.Decision Decision; internal Rules Rules;
    }

    /// <summary>The move for player <paramref name="actor"/> in game <paramref name="g"/>, or null if it is not that
    /// player's decision. Every move played (both players, this bot's too) must be passed to <see cref="Observe"/>.</summary>
    public Pick Choose(YRulesGame g, int actor, Random rng)
    {
        var d = Actions.Legal(g);
        if (d == null || d.Moves.Count == 0 || d.Actor != actor) return null;
        rules.Enter(d, g.turnNumber);
        var pick = Choose(g, d, rules, rng);
        pick.Rules = rules.Clone();
        return pick;
    }

    /// <summary>The move for the decision d (already entered in the rules st). Reads the network only, so copies of a game can be played on several threads.</summary>
    internal Pick Choose(YRulesGame g, Actions.Decision d, Rules st, Random rng)
    {
        var dead = st.Dead; int turnMoves = st.TurnMoves, toggles = st.Toggles;
        if (turnMoves >= turnBudget) return new Pick { Rescue = true, Legal = d.Moves.Count, TurnMoves = turnMoves };
        bool noToggle = toggles >= maxToggles;
        if (dead.Count > 0 || noToggle || noBackout)
        {
            var keep = d.Moves.Where(m => !dead.Contains(d.Phase + "|" + m) && !(noToggle && m.StartsWith("c_toggle_"))
                                          && !(noBackout && IsBackOut(m))).ToList();
            if (keep.Count > 0 && keep.Count < d.Moves.Count) d = d with { Moves = keep };
        }

        var p = Weights(g, d, out var mask, out double z, out float value);
        string move = null; float prob = 0;
        if (z > 0)
        {
            double u = rng.NextDouble() * z; int pick = -1;
            for (int a = 0; a < na; a++) if (mask[a]) { pick = a; u -= p[a]; if (u <= 0) break; }
            move = d.Moves.FirstOrDefault(m => Encoder.ActionOf(m) == pick);
            prob = (float)(p[pick] / z);
        }
        move ??= d.Moves[rng.Next(d.Moves.Count)];
        return new Pick { Move = move, Value = value, Prob = prob, Legal = d.Moves.Count, TurnMoves = turnMoves, Decision = d };
    }

    /// <summary>The unscaled odds of every action at the decision d (their sum is z) and which actions are legal.</summary>
    double[] Weights(YRulesGame g, Actions.Decision d, out bool[] mask, out double z, out float value)
    {
        var enc = Encoder;
        var x = new float[enc.Features];
        enc.Encode(g, d.Actor, d, x);
        var logits = Forward(x, out value);
        mask = new bool[na];
        foreach (var m in d.Moves) { int a = enc.ActionOf(m); if (a >= 0) mask[a] = true; }
        float mx = float.NegativeInfinity;
        for (int a = 0; a < na; a++) if (mask[a] && logits[a] > mx) mx = logits[a];
        var p = new double[na]; z = 0;
        for (int a = 0; a < na; a++) if (mask[a]) { p[a] = Math.Exp((logits[a] - mx) / Math.Max(1e-3f, Temperature)); z += p[a]; }
        return p;
    }

    /// <summary>The network's odds over the legal moves of d, one move an action (copies of a rank are one), most likely first; moves that only back out are left out while there are others.
    /// For the replay review (src/Yomi.ReplayReview).</summary>
    internal List<(string Move, double Prob)> Odds(YRulesGame g, Actions.Decision d)
    {
        var keep = d.Moves.Where(m => !IsBackOut(m)).ToList();
        if (keep.Count > 0) d = d with { Moves = keep };
        var p = Weights(g, d, out var mask, out double z, out _);
        var o = new List<(string, double)>();
        for (int a = 0; a < na; a++) if (mask[a]) o.Add((d.Moves.First(m => Encoder.ActionOf(m) == a), z > 0 ? p[a] / z : 0));
        return o.OrderByDescending(x => x.Item2).ToList();
    }

    /// <summary>A move about to be played in the game (by anyone), with the turn number before it.</summary>
    public void Observe(string phase, string move, int actor, int turnNumber)
    {
        int bar = move.LastIndexOf('|');   // client prefixes such as "m1|"
        if (bar >= 0) move = move.Substring(bar + 1);
        rules.Observe(phase, move, actor, turnNumber);
    }
}
