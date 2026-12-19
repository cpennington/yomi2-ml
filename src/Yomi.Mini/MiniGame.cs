using System.Text;

namespace Yomi.Mini;

/// <summary>
/// Parameters of a mini-game: two small decks built from real character cards, short life, and
/// simplified Yomi 2 combat. See docs/mini-game.md for the rules and what they leave out.
/// </summary>
public sealed class MiniConfig
{
    public Card[][] Decks = new Card[2][];   // distinct kinds; Copies = how many of each
    public int Life = 12;
    public int Hand = 3;          // dealt at the start
    public int Draw = 0;          // cards drawn by each player after every combat
    public int Combo = 1;         // max follow-up Normal attacks after winning a combat
    public int MaxTurns = 20;     // time-out after this many combats
    public bool BlockDraws = false; // a successful block draws the blocker a card (v1 rule)

    public string Describe() =>
        $"life {Life}, hand {Hand}, draw {Draw}, combo {Combo}, maxTurns {MaxTurns}, blockDraws {BlockDraws}; " +
        $"P0 [{string.Join(",", Decks[0].Select(c => c.Copies > 1 ? $"{c.Id}x{c.Copies}" : c.Id))}] " +
        $"P1 [{string.Join(",", Decks[1].Select(c => c.Copies > 1 ? $"{c.Id}x{c.Copies}" : c.Id))}]";
}

/// <summary>
/// The explicit game tree of a mini-game. Simultaneous opener choices are modelled as P0 choosing,
/// then P1 choosing without seeing P0's choice (P1's info-set key omits it). Information sets are
/// keyed by the acting player's private history (dealt hand, drawn cards) plus the public history
/// (revealed openers, combo cards), so the game has perfect recall.
/// </summary>
public sealed class GameTree
{
    public const byte Terminal = 0, ChanceNode = 1, Decision = 2;

    // Nodes
    public byte[] Type;
    public sbyte[] Player;      // decision nodes
    public int[] Infoset;       // decision nodes
    public int[] EdgeStart, EdgeCount;
    public float[] Value;       // terminal payoff to P0 (+1 / 0 / -1)
    public int[] Depth;
    // Edges
    public int[] Child;
    public double[] Prob;       // chance edges only
    // Info sets
    public string[] Key;
    public sbyte[] IsPlayer;
    public int[] IsActionOffset, IsActionCount;
    public string[][] IsActions;
    public int[][] IsNodes;     // decision nodes in each info set
    public float[][] IsFeatures; // what the acting player sees, see Features.Names
    public int NumActionsTotal;
    public MiniConfig Config;

    public int Nodes => Type.Length;
    public int Infosets => Key.Length;
    public Dictionary<string, int> KeyIndex;
}

/// <summary>Builds the full tree of a <see cref="MiniConfig"/>.</summary>
public sealed class TreeBuilder
{
    readonly MiniConfig cfg;
    readonly List<byte> type = new();
    readonly List<sbyte> player = new();
    readonly List<int> infoset = new(), edgeStart = new(), edgeCount = new(), depth = new();
    readonly List<float> value = new();
    readonly List<int> child = new();
    readonly List<double> prob = new();
    readonly Dictionary<string, int> isIndex = new();
    readonly List<string> isKey = new();
    readonly List<sbyte> isPlayer = new();
    readonly List<string[]> isActions = new();
    readonly List<List<int>> isNodes = new();
    readonly List<float[]> isFeat = new();
    readonly int[] K;

    public long MaxNodes = 60_000_000;
    public bool CheckFeatures;   // verify every node of an info set yields the same features (selftest)

    public TreeBuilder(MiniConfig cfg)
    {
        this.cfg = cfg;
        K = [cfg.Decks[0].Length, cfg.Decks[1].Length];
    }

    internal sealed class S
    {
        public int[] Life = new int[2];
        public byte[][] Hand = new byte[2][], Deck = new byte[2][], Disc = new byte[2][];
        public int Last0 = -2, Last1 = -2;   // last revealed kinds (-1 pass, -2 none yet)
        // Per-turn history for features (first Features.H turns): reveal (0 none, 1 pass, kind+2),
        // combo cards and own draws as per-kind counts [turn * K + kind].
        public byte[][] HRev = new byte[2][], HCombo = new byte[2][], HDraw = new byte[2][];
        public int Active, Turn;
        public string[] Priv = ["", ""];
        public string Pub = "";
        public S Copy()
        {
            var s = (S)MemberwiseClone();
            s.Life = (int[])Life.Clone();
            s.Hand = [(byte[])Hand[0].Clone(), (byte[])Hand[1].Clone()];
            s.Deck = [(byte[])Deck[0].Clone(), (byte[])Deck[1].Clone()];
            s.Disc = [(byte[])Disc[0].Clone(), (byte[])Disc[1].Clone()];
            s.Priv = (string[])Priv.Clone();
            s.HRev = [(byte[])HRev[0].Clone(), (byte[])HRev[1].Clone()];
            s.HCombo = [(byte[])HCombo[0].Clone(), (byte[])HCombo[1].Clone()];
            s.HDraw = [(byte[])HDraw[0].Clone(), (byte[])HDraw[1].Clone()];
            return s;
        }
    }

    public GameTree Build()
    {
        var s = new S();
        for (int p = 0; p < 2; p++)
        {
            s.Life[p] = cfg.Life;
            s.Hand[p] = new byte[K[p]];
            s.Deck[p] = cfg.Decks[p].Select(c => (byte)c.Copies).ToArray();
            s.Disc[p] = new byte[K[p]];
            s.HRev[p] = new byte[Features.H];
            s.HCombo[p] = new byte[Features.H * K[p]];
            s.HDraw[p] = new byte[Features.H * K[p]];
        }
        Deal(s, 0, 0);
        var t = new GameTree
        {
            Type = type.ToArray(), Player = player.ToArray(), Infoset = infoset.ToArray(),
            EdgeStart = edgeStart.ToArray(), EdgeCount = edgeCount.ToArray(), Value = value.ToArray(), Depth = depth.ToArray(),
            Child = child.ToArray(), Prob = prob.ToArray(),
            Key = isKey.ToArray(), IsPlayer = isPlayer.ToArray(), IsActions = isActions.ToArray(),
            IsNodes = isNodes.Select(l => l.ToArray()).ToArray(), Config = cfg, KeyIndex = isIndex,
            IsFeatures = isFeat.ToArray(),
        };
        t.IsActionCount = t.IsActions.Select(a => a.Length).ToArray();
        t.IsActionOffset = new int[t.Infosets];
        int off = 0;
        for (int i = 0; i < t.Infosets; i++) { t.IsActionOffset[i] = off; off += t.IsActionCount[i]; }
        t.NumActionsTotal = off;
        return t;
    }

    int NewNode(byte ty, int d)
    {
        if (type.Count >= MaxNodes) throw new InvalidOperationException($"tree exceeds {MaxNodes:N0} nodes; shrink the game");
        type.Add(ty); player.Add(-1); infoset.Add(-1); edgeStart.Add(0); edgeCount.Add(0); value.Add(0); depth.Add(d);
        return type.Count - 1;
    }

    void SetEdges(int node, List<int> kids, List<double> probs)
    {
        edgeStart[node] = child.Count;
        edgeCount[node] = kids.Count;
        child.AddRange(kids);
        if (probs != null) prob.AddRange(probs); else for (int i = 0; i < kids.Count; i++) prob.Add(0);
    }

    int Term(float v, int d) { int n = NewNode(GameTree.Terminal, d); value[n] = v; return n; }

    int InfosetFor(int p, string key, string[] actions, Func<float[]> features)
    {
        if (!isIndex.TryGetValue(key, out int i))
        {
            i = isKey.Count;
            isIndex[key] = i; isKey.Add(key); isPlayer.Add((sbyte)p); isActions.Add(actions); isNodes.Add(new List<int>());
            isFeat.Add(features());
        }
        else if (CheckFeatures && !isFeat[i].AsSpan().SequenceEqual(features())) throw new InvalidOperationException($"info set {key}: features differ between its nodes");
        else if (!isActions[i].SequenceEqual(actions)) throw new InvalidOperationException($"info set {key} has inconsistent actions");
        return i;
    }

    int DecisionNode(int p, string key, string[] actions, int d, Func<float[]> features, Func<int, int> build)
    {
        int n = NewNode(GameTree.Decision, d);
        int i = InfosetFor(p, key, actions, features);
        player[n] = (sbyte)p; infoset[n] = i; isNodes[i].Add(n);
        var kids = new List<int>(actions.Length);
        for (int a = 0; a < actions.Length; a++) kids.Add(build(a));
        SetEdges(n, kids, null);
        return n;
    }

    // ---- chance: multiset draws -------------------------------------------------------------

    static double Choose(int n, int k)
    {
        if (k < 0 || k > n) return 0;
        double r = 1;
        for (int i = 1; i <= k; i++) r = r * (n - k + i) / i;
        return r;
    }

    /// <summary>All multisets of size n from deck counts, with hypergeometric probabilities.</summary>
    static List<(byte[] take, double p)> Multisets(byte[] deck, int n)
    {
        int total = deck.Sum(x => x);
        n = Math.Min(n, total);
        var res = new List<(byte[], double)>();
        var cur = new byte[deck.Length];
        double denom = Choose(total, n);
        void Rec(int k, int left, double num)
        {
            if (k == deck.Length) { if (left == 0) res.Add(((byte[])cur.Clone(), num / denom)); return; }
            for (int m = 0; m <= Math.Min(left, deck[k]); m++)
            {
                cur[k] = (byte)m;
                Rec(k + 1, left - m, num * Choose(deck[k], m));
            }
            cur[k] = 0;
        }
        Rec(0, n, 1);
        return res;
    }

    string MultisetString(int p, byte[] m)
    {
        var sb = new StringBuilder();
        for (int k = 0; k < m.Length; k++) for (int j = 0; j < m[k]; j++) sb.Append(cfg.Decks[p][k].Id);
        return sb.ToString();
    }

    /// <summary>Chance node: player p draws n cards (as one multiset outcome), then continues.</summary>
    int DrawChance(S s, int p, int n, int d, string tag, Func<S, int> next)
    {
        var outcomes = Multisets(s.Deck[p], n);
        if (outcomes.Count == 1 && outcomes[0].take.All(x => x == 0)) return next(s);
        int node = NewNode(GameTree.ChanceNode, d);
        var kids = new List<int>(); var probs = new List<double>();
        foreach (var (take, pr) in outcomes)
        {
            var s2 = s.Copy();
            for (int k = 0; k < take.Length; k++) { s2.Deck[p][k] -= take[k]; s2.Hand[p][k] += take[k]; }
            s2.Priv[p] += tag + MultisetString(p, take);
            int slot = tag == "+" ? s2.Turn - 1 : s2.Turn;   // "+" draws happen after the turn counter moved on
            if (tag != "d" && slot >= 0 && slot < Features.H)
                for (int k = 0; k < take.Length; k++) s2.HDraw[p][slot * K[p] + k] += take[k];
            kids.Add(next(s2)); probs.Add(pr);
        }
        SetEdges(node, kids, probs);
        return node;
    }

    int Deal(S s, int p, int d) =>
        p == 2 ? TurnStart(s, d) : DrawChance(s, p, cfg.Hand, d, "d", s2 => Deal(s2, p + 1, d + 1));

    // ---- turn structure ------------------------------------------------------------------------

    float TimeoutValue(S s) => s.Life[0] > s.Life[1] ? 1 : s.Life[0] < s.Life[1] ? -1 : 0;

    int TurnStart(S s, int d)
    {
        if (s.Turn >= cfg.MaxTurns) return Term(TimeoutValue(s), d);
        if (s.Hand[0].All(x => x == 0) && s.Hand[1].All(x => x == 0)) return Term(TimeoutValue(s), d);
        var a0 = HandActions(s, 0);
        return Choice(s, 0, s.Priv[0], a0, d, i0 =>
        {
            var a1 = HandActions(s, 1);
            return Choice(s, 1, s.Priv[1], a1, d + 1, i1 => Resolve(s, a0[i0], a1[i1], d + 2));
        });
    }

    /// <summary>Kinds in hand (index into the deck), or [-1] (pass) if the hand is empty.</summary>
    List<int> HandActions(S s, int p)
    {
        var l = new List<int>();
        for (int k = 0; k < K[p]; k++) if (s.Hand[p][k] > 0) l.Add(k);
        if (l.Count == 0) l.Add(-1);
        return l;
    }

    string Label(int p, int k) => k < 0 ? "-" : cfg.Decks[p][k].Id;

    /// <summary>A decision, or a direct continuation when there is only one action.</summary>
    int Choice(S s, int p, string priv, List<int> acts, int d, Func<int, int> build)
    {
        if (acts.Count == 1) return build(0);
        string key = $"{p}|{priv}|{s.Pub}";
        return DecisionNode(p, key, acts.Select(k => Label(p, k)).ToArray(), d, () => Features.Of(cfg, s, p, -1), build);
    }

    /// <summary>Simplified Yomi 2 combat (see docs/mini-game.md). Returns (winner or -1, damage to loser, chip to p0, chip to p1).</summary>
    public static (int winner, int dmg, int chip0, int chip1) Combat(Card c0, Card c1, int active)
    {
        Card[] c = [c0, c1];
        if (c0 == null && c1 == null) return (-1, 0, 0, 0);
        for (int p = 0; p < 2; p++)
            if (c[1 - p] == null)
                return c[p].Kind is Kind.Attack or Kind.Throw ? (p, c[p].Damage, 0, 0) : (-1, 0, 0, 0);
        int Faster(Card a, Card b) => a.Speed > b.Speed ? 0 : b.Speed > a.Speed ? 1 : active == 0 ? 0 : 1;
        for (int p = 0; p < 2; p++)
        {
            Card me = c[p], op = c[1 - p];
            if (me.Kind == Kind.Attack && op.Kind == Kind.Attack)
            {
                int w = Faster(c0, c1);
                return (w, c[w].Damage, 0, 0);
            }
            if (me.Kind == Kind.Throw && op.Kind == Kind.Throw)
            {
                int w = Faster(c0, c1);
                return (w, c[w].Damage, 0, 0);
            }
            if (me.Kind == Kind.Attack && op.Kind == Kind.Throw) return (p, me.Damage, 0, 0);
            if (me.Kind == Kind.Throw && op.IsDefense) return (p, me.Damage, 0, 0);
            if (me.Kind == Kind.Attack && op.IsBlock)
            {
                bool through = (me.High && op.Kind == Kind.LowBlock) || (me.Low && op.Kind == Kind.HighBlock);
                if (through) return (p, me.Damage, 0, 0);
                return (-2 - (1 - p), 0, p == 1 ? me.BlockDamage : 0, p == 0 ? me.BlockDamage : 0); // -2/-3: blocked by p0/p1
            }
            if (me.Kind == Kind.Attack && op.Kind == Kind.Dodge) return (1 - p, 0, 0, 0); // dodger wins, no damage
        }
        return (-1, 0, 0, 0); // defense vs defense
    }

    int Resolve(S s0, int k0, int k1, int d)
    {
        var s = s0.Copy();
        if (k0 >= 0) { s.Hand[0][k0]--; s.Disc[0][k0]++; }
        if (k1 >= 0) { s.Hand[1][k1]--; s.Disc[1][k1]++; }
        s.Last0 = k0; s.Last1 = k1;
        if (s.Turn < Features.H) { s.HRev[0][s.Turn] = (byte)(k0 + 2); s.HRev[1][s.Turn] = (byte)(k1 + 2); }
        s.Pub += $"r{Label(0, k0)}{Label(1, k1)}";
        var c0 = k0 >= 0 ? cfg.Decks[0][k0] : null;
        var c1 = k1 >= 0 ? cfg.Decks[1][k1] : null;
        var (w, dmg, chip0, chip1) = Combat(c0, c1, s.Active);
        s.Life[0] -= chip0; s.Life[1] -= chip1;
        int blocker = w <= -2 ? -2 - w : -1;
        if (w >= 0)
        {
            s.Life[1 - w] -= dmg;
            if (s.Life[1 - w] <= 0) return Term(w == 0 ? 1 : -1, d);
            return ComboStep(s, w, cfg.Combo, d);
        }
        if (s.Life[0] <= 0 || s.Life[1] <= 0) return Term(s.Life[0] <= 0 && s.Life[1] <= 0 ? 0 : s.Life[0] <= 0 ? -1 : 1, d);
        if (blocker >= 0 && cfg.BlockDraws)
            return DrawChance(s, blocker, 1, d, "b", s2 => AfterCombat(s2, d + 1));
        return AfterCombat(s, d);
    }

    int ComboStep(S s, int w, int left, int d)
    {
        if (left <= 0) return AfterCombat(s, d);
        var acts = new List<int> { -1 };
        for (int k = 0; k < K[w]; k++)
            if (s.Hand[w][k] > 0 && cfg.Decks[w][k].Kind == Kind.Attack && cfg.Decks[w][k].Normal) acts.Add(k);
        if (acts.Count == 1) return AfterCombat(s, d);
        string key = $"{w}|{s.Priv[w]}|{s.Pub}c";
        return DecisionNode(w, key, acts.Select(k => Label(w, k)).ToArray(), d, () => Features.Of(cfg, s, w, left), a =>
        {
            var s2 = s.Copy();
            int k = acts[a];
            // Declining is private: the opponent cannot tell "chose not to combo" from "had no combo card".
            if (k < 0)
            {
                s2.Priv[w] += "k-";
                if (s2.Turn < Features.H) s2.HRev[w][s2.Turn] |= 0x80;   // own feature: declined a combo this turn
                return AfterCombat(s2, d + 1);
            }
            s2.Hand[w][k]--; s2.Disc[w][k]++;
            if (s2.Turn < Features.H) s2.HCombo[w][s2.Turn * K[w] + k]++;
            s2.Pub += "k" + Label(w, k);
            s2.Life[1 - w] -= cfg.Decks[w][k].Damage;
            if (s2.Life[1 - w] <= 0) return Term(w == 0 ? 1 : -1, d + 1);
            return ComboStep(s2, w, left - 1, d + 1);
        });
    }

    int AfterCombat(S s, int d)
    {
        var s2 = s.Copy();
        s2.Pub += ";";
        s2.Turn++;
        s2.Active = 1 - s.Active;
        if (cfg.Draw <= 0) return TurnStart(s2, d);
        return DrawChance(s2, 0, cfg.Draw, d, "+", s3 => DrawChance(s3, 1, cfg.Draw, d + 1, "+", s4 => TurnStart(s4, d + 2)));
    }
}

/// <summary>
/// Fixed-size feature vector of an info set: only what the acting player can see. Card counts are over a
/// fixed vocabulary so decks of any characters share one layout. Combo decisions set "combo" and the
/// number of follow-ups left.
/// </summary>
public static class Features
{
    public static readonly string[] Vocab = ["A", "B", "C", "D", "E", "T", "L", "H", "G", "X", "Y", "Z"];
    public static readonly string[] Actions = [.. Vocab, "-"];   // policy head layout
    public static int V => Vocab.Length;
    public const int H = 8;   // turns of history encoded

    public static readonly string[] Names = BuildNames();
    static string[] BuildNames()
    {
        var n = new List<string>();
        foreach (var g in new[] { "myHand", "myDeck", "myDisc", "opDisc", "opUnseen", "myLastCard", "opLastCard" })
            foreach (var v in Vocab) n.Add($"{g}_{v}");
        n.AddRange(["myLastPass", "opLastPass", "noLastReveal", "myLife", "opLife", "myHandN", "opHandN", "myDeckN", "opDeckN",
                    "iAmActive", "turn", "combo", "comboLeft", "iAmP0"]);
        for (int t = 0; t < H; t++)
        {
            foreach (var a in Actions) n.Add($"t{t}_myCard_{a}");
            foreach (var a in Actions) n.Add($"t{t}_opCard_{a}");
            foreach (var v in Vocab) n.Add($"t{t}_myCombo_{v}");
            foreach (var v in Vocab) n.Add($"t{t}_opCombo_{v}");
            foreach (var v in Vocab) n.Add($"t{t}_myDraw_{v}");
            n.Add($"t{t}_myComboDeclined");
        }
        return n.ToArray();
    }

    internal static float[] Of(MiniConfig cfg, TreeBuilder.S s, int me, int comboLeft)
    {
        int op = 1 - me, V = Vocab.Length;
        var f = new float[Names.Length];
        int Ix(int p, int k) => Array.IndexOf(Vocab, cfg.Decks[p][k].Id);
        float total = cfg.Decks.Max(d => d.Sum(c => c.Copies));
        for (int k = 0; k < cfg.Decks[me].Length; k++)
        {
            int v = Ix(me, k);
            f[0 * V + v] += s.Hand[me][k]; f[1 * V + v] += s.Deck[me][k]; f[2 * V + v] += s.Disc[me][k];
        }
        for (int k = 0; k < cfg.Decks[op].Length; k++)
        {
            int v = Ix(op, k);
            f[3 * V + v] += s.Disc[op][k];
            f[4 * V + v] += cfg.Decks[op][k].Copies - s.Disc[op][k];
        }
        int myLast = me == 0 ? s.Last0 : s.Last1, opLast = me == 0 ? s.Last1 : s.Last0;
        int b = 7 * V;
        if (myLast >= 0) f[5 * V + Ix(me, myLast)] = 1; else if (myLast == -1) f[b + 0] = 1;
        if (opLast >= 0) f[6 * V + Ix(op, opLast)] = 1; else if (opLast == -1) f[b + 1] = 1;
        if (myLast == -2) f[b + 2] = 1;
        f[b + 3] = s.Life[me] / (float)cfg.Life; f[b + 4] = s.Life[op] / (float)cfg.Life;
        f[b + 5] = s.Hand[me].Sum(x => x) / total; f[b + 6] = s.Hand[op].Sum(x => x) / total;
        f[b + 7] = s.Deck[me].Sum(x => x) / total; f[b + 8] = s.Deck[op].Sum(x => x) / total;
        f[b + 9] = s.Active == me ? 1 : 0;
        f[b + 10] = s.Turn / (float)Math.Max(1, cfg.MaxTurns);
        f[b + 11] = comboLeft >= 0 ? 1 : 0;
        f[b + 12] = Math.Max(0, comboLeft) / (float)Math.Max(1, cfg.Combo);
        f[b + 13] = me == 0 ? 1 : 0;
        for (int i = 0; i < 5 * V; i++) f[i] /= Math.Max(1, cfg.Decks.Max(d => d.Max(c => c.Copies)));
        // Per-turn history: the order of plays matters for what the opponent's choices reveal.
        int A = Actions.Length, per = 2 * A + 3 * V + 1, h0 = b + 14;
        for (int t = 0; t < H; t++)
        {
            int o = h0 + t * per;
            int rm = s.HRev[me][t] & 0x7F, ro = s.HRev[op][t] & 0x7F;
            if ((s.HRev[me][t] & 0x80) != 0) f[o + 2 * A + 3 * V] = 1;
            if (rm > 0) f[o + (rm == 1 ? V : Ix(me, rm - 2))] = 1;
            if (ro > 0) f[o + A + (ro == 1 ? V : Ix(op, ro - 2))] = 1;
            for (int k = 0; k < cfg.Decks[me].Length; k++)
            {
                f[o + 2 * A + Ix(me, k)] += s.HCombo[me][t * cfg.Decks[me].Length + k];
                f[o + 2 * A + 2 * V + Ix(me, k)] += s.HDraw[me][t * cfg.Decks[me].Length + k];
            }
            for (int k = 0; k < cfg.Decks[op].Length; k++)
                f[o + 2 * A + V + Ix(op, k)] += s.HCombo[op][t * cfg.Decks[op].Length + k];
        }
        return f;
    }
}
