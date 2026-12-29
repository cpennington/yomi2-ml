using System.Text;

namespace Yomi.Headless;

/// <summary>
/// enginetrace: plays games and writes every decision (state, legal moves, net inputs, the move made) to standard
/// output, for checking another engine against this one. A game is a pure function of its seed (and the nets).
///   enginetrace --games 100 --seed 1 [--noinputs]  characters and gems: --chars Grave,Troq --gems Blue,Green
///     [--net a.bin,b.bin [--width 64]]  moves drawn from these networks (on the CPU) instead of at random
///     [--try 10]     at one decision in ten also every legal move, each on a copy of the game
///     [--change 20]  unusual positions: in one main phase in twenty life, meter, edge or cards are changed
/// Frames: 'G' int seed, 4 bytes c0 g0 c1 g1 (the enums' numbers); 'M' bytes kind player a b (a change, see Change);
/// 'D' byte actor (2: game over), then state, moves (one per line, with the net's action number) and the move made as
/// int length + UTF-8, then int n, n ushort columns, n floats; 'T' int n, then n states after each legal move.
/// </summary>
public static unsafe class EngineTrace
{
    sealed class Play
    {
        public int Seed, Steps, Net0, Net1; public Random Rng; public YRulesGame G; public Actions.Decision D; public bool Over;
        public readonly MemoryStream Out = new(); public BinaryWriter W;
        public readonly List<ushort> Idx = new(); public readonly List<float> Val = new();
        public int NetOf(int p) => p == 0 ? Net0 : Net1;
    }

    static void Text(BinaryWriter w, string s) { var b = Encoding.UTF8.GetBytes(s); w.Write(b.Length); w.Write(b); }

    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "100")), seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        int tryAll = int.Parse(opts.GetValueOrDefault("try", "0")), change = int.Parse(opts.GetValueOrDefault("change", "0"));
        var chars = opts.GetValueOrDefault("chars", "Grave,Troq").Split(',').Select(x => Enum.Parse<YCharacter>(x, true)).ToArray();
        var gems = opts.GetValueOrDefault("gems", "Blue,Green").Split(',').Select(x => Enum.Parse<YGemColor>(x, true)).ToArray();
        var enc = opts.ContainsKey("noinputs") ? null : new FullEncoder(Path.Combine(repoRoot, "data", "full", "vocab.json"));
        var x = enc == null ? null : new float[enc.Features];
        int width = opts.ContainsKey("net") ? int.Parse(opts.GetValueOrDefault("width", "64")) : 1;
        var nets = opts.TryGetValue("net", out var paths) ? paths.Split(',').Select(p => new CpuMlp(GpuMlp.ReadWeights(p), width)).ToArray() : [];
        using var output = new BufferedStream(Console.OpenStandardOutput(), 1 << 20);

        Play Start(int seed)
        {
            var p = new Play { Seed = seed, Rng = new Random(seed) }; var rng = p.Rng; p.W = new BinaryWriter(p.Out);
            int c0 = rng.Next(chars.Length), g0 = rng.Next(gems.Length), c1 = rng.Next(chars.Length), g1 = rng.Next(gems.Length);
            if (nets.Length > 0) { p.Net0 = rng.Next(nets.Length); p.Net1 = rng.Next(nets.Length); }
            p.W.Write((byte)'G'); p.W.Write(seed); p.W.Write((byte)chars[c0]); p.W.Write((byte)gems[g0]); p.W.Write((byte)chars[c1]); p.W.Write((byte)gems[g1]);
            p.G = Match.Create(new MatchSetup(chars[c0], gems[g0], chars[c1], gems[g1], AIDifficulty.Hard, AIDifficulty.Hard, seed));
            Look(p);
            return p;
        }
        void Look(Play p)
        {
            var g = p.G;
            if (change > 0 && g.phaseStack.Count == 1 && g.phaseStack[0].Id() == YPhase_Main.Id_() && p.Rng.Next(change) == 0)
            {
                for (int k = p.Rng.Next(1, 9); k > 0; k--) Change(p);
                g.UpdateCachedLegalCards();
            }
            p.D = Actions.Legal(g); p.Over = p.D == null || p.D.Moves.Count == 0 || p.Steps++ >= 3000;
            p.Idx.Clear(); p.Val.Clear();
            if (enc != null && p.D != null) { enc.Encode(g, p.D.Actor, p.D, x); Sparse.Append(x, p.Idx, p.Val); }
        }
        void Write(Play p, string mv)
        {
            var (w, d) = (p.W, p.D);
            w.Write((byte)'D'); w.Write((byte)(d == null ? 2 : d.Actor));
            Text(w, State(p.G)); Text(w, d == null ? "" : string.Join('\n', d.Moves.Select(m => enc == null ? m : $"{m} #{enc.ActionOf(m)}"))); Text(w, mv);
            w.Write(p.Idx.Count); foreach (var c in p.Idx) w.Write(c); foreach (var v in p.Val) w.Write(v);
        }
        void Move(Play p, string mv)
        {
            Write(p, mv);
            if (tryAll > 0 && p.Rng.Next(tryAll) == 0)
            {
                p.W.Write((byte)'T'); p.W.Write(p.D.Moves.Count);
                foreach (var m in p.D.Moves) { var c = new YRulesGame(p.G) { noiseSeed = p.G.noiseSeed }; c.HandleMove(m, p.D.Actor, false, out _); Text(p.W, State(c)); }
            }
            p.G.HandleMove(mv, p.D.Actor, false, out _);
            Look(p);
        }
        // back-outs are legal but would dominate the games: one time in ten
        List<string> Pool(Play p)
        {
            var l = p.Rng.Next(10) == 0 ? p.D.Moves : p.D.Moves.Where(m => m != "c_cancel").ToList();
            return l.Count > 0 ? l : p.D.Moves;
        }
        string Draw(Play p, float* logits)
        {
            var pool = Pool(p);
            var w = pool.Select(m => (double)logits[enc.ActionOf(m)]).ToArray(); double max = w.Max(), sum = 0;
            for (int i = 0; i < w.Length; i++) sum += w[i] = Math.Exp(w[i] - max);
            double u = p.Rng.NextDouble() * sum;
            for (int i = 0; i < w.Length; i++) if ((u -= w[i]) < 0) return pool[i];
            return pool[^1];
        }

        int next = seed0; var live = new List<Play>();
        while (true)
        {
            while (live.Count < width && next < seed0 + games) live.Add(Start(next++));
            if (live.Count == 0) break;
            foreach (var p in live.Where(p => p.Over)) { Write(p, ""); p.W.Flush(); p.Out.WriteTo(output); }
            live.RemoveAll(p => p.Over);
            if (nets.Length == 0) foreach (var p in live) { var pool = Pool(p); Move(p, pool[p.Rng.Next(pool.Count)]); }
            else for (int k = 0; k < nets.Length; k++)
            {
                var rows = live.Where(p => !p.Over && p.NetOf(p.D.Actor) == k && p.Steps > 0).ToList(); if (rows.Count == 0) continue;
                var ptr = new int[rows.Count + 1]; var col = new List<int>(); var val = new List<float>();
                for (int r = 0; r < rows.Count; r++)
                {
                    for (int i = 0; i < rows[r].Idx.Count; i++) if (rows[r].Idx[i] < nets[k].Features) { col.Add(rows[r].Idx[i]); val.Add(rows[r].Val[i]); }
                    ptr[r + 1] = col.Count;
                }
                float* o = nets[k].Forward(rows.Count, ptr, col.ToArray(), val.ToArray());
                for (int r = 0; r < rows.Count; r++) Move(rows[r], Draw(rows[r], o + (long)r * (nets[k].Actions + 1)));
            }
        }
        return 0;
    }

    /// <summary>One random change to the position, which the other engine makes too.</summary>
    static void Change(Play play)
    {
        var rng = play.Rng; int kind = rng.Next(8), i = rng.Next(2), a = 0, b = 0; var p = play.G.players[i];
        switch (kind)
        {
            case 0: p.life = a = rng.Next(1, rng.Next(2) == 0 ? 15 : 80); break;
            case 1: p.superMeter = a = rng.Next(4); break;
            case 2: p.hasTheEdgeForCombats = a = rng.Next(2); if (a > 0) play.G.players[1 - i].hasTheEdgeForCombats = 0; break;
            case 3: p.usedGemStorm = (a = rng.Next(2)) > 0; break;
            default:   // a card changes places: kind 4 deck to hand, 5 deck to discard, 6 discard to hand, 7 hand to discard
                var from = p.zones[kind < 6 ? 2 : kind == 6 ? 3 : 0]; var to = p.zones[kind is 5 or 7 ? 3 : 0];
                if (from.Count < 2 || (to == p.zones[0] && to.Count >= 12)) return;
                a = rng.Next(from.Count); play.G.MoveCard(i, from[a], to == p.zones[0] ? CardZone.Hand : CardZone.Discard); break;
        }
        play.W.Write((byte)'M'); play.W.Write((byte)kind); play.W.Write((byte)i); play.W.Write((byte)a); play.W.Write((byte)b);
    }

    /// <summary>Everything that can influence the rest of the game, without the client's parts.</summary>
    static string State(YRulesGame g)
    {
        var o = new StringBuilder();
        o.Append($"{g.activePlayerIdx} {g.gemStormActiveTurns} {g.gemStormActivePlayerIdx} {(g.comboContinuer < 0 ? 2 : g.comboContinuer)} {g.turnNumber} {(g.gemStormActiveTurns > 0 ? g.gemStormActiveColor.ToChar() : '-')} {g.noiseSeed} {g.randomGen._rng._state}\n");
        foreach (var p in g.players)
        {
            o.Append($"{p.life} {p.superMeter} {p.hasTheEdgeForCombats} {(p.isKnockedDown ? 1 : 0)} {p.reshuffledDeckTimes} {(p.usedGemStorm ? 1 : 0)} {p.wins} {p.damageTakenThisTurn} {p.damageTakenThisCombo} {p.blockDamageTakenThisTurn} {p.selfDamageTakenThisTurn}");
            for (int z = 0; z < 11; z++) { o.Append("|Z").Append(z); foreach (var c in p.zones[z]) o.Append(c.RankSuit()); }
            o.Append("|R"); foreach (var c in p.revealedHandCards) o.Append(c.RankSuit());
            o.Append("|E"); foreach (var e in p.effects) if (!e.StartsWith("AI")) o.Append(e).Append(',');
            o.Append("|C"); foreach (var e in p.combatEffects) o.Append(e).Append(',');
            o.Append('\n');
        }
        foreach (var h in g.comboHits) o.Append(h.Serialize()).Append(' ');
        foreach (var f in g.phaseStack) o.Append('\n').Append(f.Serialize());
        return o.ToString();
    }
}
