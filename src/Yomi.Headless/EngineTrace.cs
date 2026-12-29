using System.Text;

namespace Yomi.Headless;

/// <summary>
/// enginetrace: plays random games and writes every decision (state, legal moves, net inputs, the move made) to
/// standard output, for checking another engine against this one. A game is a pure function of its seed.
///   enginetrace --games 100 --seed 1 [--noinputs]  characters and gems: --chars Grave,Troq --gems Blue,Green
/// Frames: 'G' int seed, 4 bytes c0 g0 c1 g1 (places in the lists); 'D' byte actor (2: game over), then state,
/// moves (one per line, with the net's action number) and the move made as int length + UTF-8, then int n, n ushort columns, n floats.
/// </summary>
public static class EngineTrace
{
    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "100")), seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        var chars = opts.GetValueOrDefault("chars", "Grave,Troq").Split(',').Select(x => Enum.Parse<YCharacter>(x, true)).ToArray();
        var gems = opts.GetValueOrDefault("gems", "Blue,Green").Split(',').Select(x => Enum.Parse<YGemColor>(x, true)).ToArray();
        var enc = opts.ContainsKey("noinputs") ? null : new FullEncoder(Path.Combine(repoRoot, "data", "full", "vocab.json"));
        var x = enc == null ? null : new float[enc.Features];
        var idx = new List<ushort>(); var val = new List<float>();
        using var w = new BinaryWriter(new BufferedStream(Console.OpenStandardOutput(), 1 << 20));
        void Text(string s) { var b = Encoding.UTF8.GetBytes(s); w.Write(b.Length); w.Write(b); }
        for (int seed = seed0; seed < seed0 + games; seed++)
        {
            var rng = new Random(seed);
            int c0 = rng.Next(chars.Length), g0 = rng.Next(gems.Length), c1 = rng.Next(chars.Length), g1 = rng.Next(gems.Length);
            w.Write((byte)'G'); w.Write(seed); w.Write((byte)c0); w.Write((byte)g0); w.Write((byte)c1); w.Write((byte)g1);
            var g = Match.Create(new MatchSetup(chars[c0], gems[g0], chars[c1], gems[g1], AIDifficulty.Hard, AIDifficulty.Hard, seed));
            for (int i = 0; ; i++)
            {
                var d = Actions.Legal(g);
                bool over = d == null || d.Moves.Count == 0 || i >= 3000;
                string mv = "";
                if (!over)
                {
                    // back-outs are legal but would dominate random play: one time in ten
                    var pool = rng.Next(10) == 0 ? d.Moves : d.Moves.Where(m => m != "c_cancel").ToList();
                    mv = pool[rng.Next(pool.Count)];
                }
                w.Write((byte)'D'); w.Write((byte)(d == null ? 2 : d.Actor));
                Text(State(g)); Text(d == null ? "" : string.Join('\n', d.Moves.Select(m => enc == null ? m : $"{m} #{enc.ActionOf(m)}"))); Text(mv);
                idx.Clear(); val.Clear();
                if (enc != null && d != null) { enc.Encode(g, d.Actor, d, x); Sparse.Append(x, idx, val); }
                w.Write(idx.Count); foreach (var c in idx) w.Write(c); foreach (var v in val) w.Write(v);
                if (over) break;
                g.HandleMove(mv, d.Actor, false, out _);
            }
        }
        return 0;
    }

    /// <summary>Everything that can influence the rest of the game, without the client's parts.</summary>
    static string State(YRulesGame g)
    {
        var o = new StringBuilder();
        o.Append($"{g.activePlayerIdx} {g.gemStormActiveTurns} {g.gemStormActivePlayerIdx} {(g.comboContinuer < 0 ? 2 : g.comboContinuer)} {g.turnNumber} {(g.gemStormActiveTurns > 0 ? g.gemStormActiveColor.ToChar() : '-')} {g.noiseSeed} {g.randomGen._rng._state}\n");
        foreach (var p in g.players)
        {
            o.Append($"{p.life} {p.superMeter} {p.hasTheEdgeForCombats} {(p.isKnockedDown ? 1 : 0)} {p.reshuffledDeckTimes} {(p.usedGemStorm ? 1 : 0)} {p.wins} {p.damageTakenThisTurn} {p.damageTakenThisCombo} {p.blockDamageTakenThisTurn}");
            for (int z = 0; z < 7; z++) { o.Append("|Z").Append(z); foreach (var c in p.zones[z]) o.Append(c.RankSuit()); }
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
