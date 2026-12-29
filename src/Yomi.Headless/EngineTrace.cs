using System.Text;

namespace Yomi.Headless;

/// <summary>
/// enginetrace: plays games and writes every decision (state, legal moves, net inputs, the move made) to standard
/// output, for checking another engine against this one. A game is a pure function of its seed (and the nets).
///   enginetrace --games 100 --seed 1 [--noinputs]  characters and gems: --chars Grave,Troq --gems Blue,Green
///     [--net a.bin,b.bin [--width 64]]  moves drawn from these networks (on the CPU) instead of at random
///     [--try 10]     at one decision in ten also every legal move, each on a copy of the game
///     [--change 20]  unusual positions: in one main phase in twenty life, meter, edge or cards are changed
///     [--stale 10]   at one decision in ten also moves that are not legal now: this decision's by the other player, the last decision's by both
///     [--ai 1]       at one decision in this many also what the Hard AI would do
///     [--hard 50]    in this percentage of the games both sides follow the Hard AI (with --ai 1), but for one move in ten
///   enginetrace --cards  every card in the order of the card list, for the other engine's table
///     [--script f]   constructed positions instead of random games, see Script
/// Frames: 'G' int seed, 4 bytes c0 g0 c1 g1 (the enums' numbers); 'M' bytes kind player a b (a change, see Change);
/// 'D' byte actor (2: game over), then state, moves (one per line, with the net's action number) and the move made as
/// int length + UTF-8, then int n, n ushort columns, n floats; 'T' int n, then n states after each legal move;
/// 'A' text move, long the random state after it, then text: the AI's own description of its openers;
/// 't' the same for the position just written without a move; 'W' int n, then n times byte player, byte list (0 this decision's moves, 1 the last one's), byte place, state after it.
/// </summary>
public static unsafe class EngineTrace
{
    sealed class Play
    {
        public int Seed, Steps, Net0, Net1; public bool Hard; public string Ai, AiWhy; public ulong AiRandom; public Random Rng; public YRulesGame G; public Actions.Decision D; public bool Over; public Actions.Decision Last;
        public readonly MemoryStream Out = new(); public BinaryWriter W;
        public readonly List<ushort> Idx = new(); public readonly List<float> Val = new();
        public int NetOf(int p) => p == 0 ? Net0 : Net1;
    }

    static void Text(BinaryWriter w, string s) { var b = Encoding.UTF8.GetBytes(s); w.Write(b.Length); w.Write(b); }

    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "100")), seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        if (opts.ContainsKey("cards")) return Cards();
        int ai = int.Parse(opts.GetValueOrDefault("ai", "0")), hard = int.Parse(opts.GetValueOrDefault("hard", "0")); if (ai > 0) FastAI.AITimer.Desc = true;
        int tryAll = int.Parse(opts.GetValueOrDefault("try", "0")), change = int.Parse(opts.GetValueOrDefault("change", "0")), stale = int.Parse(opts.GetValueOrDefault("stale", "0"));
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
            p.Hard = hard > 0 && rng.Next(100) < hard;
            if (nets.Length > 0) { p.Net0 = rng.Next(nets.Length); p.Net1 = rng.Next(nets.Length); }
            return Deal(p, seed, chars[c0], gems[g0], chars[c1], gems[g1]);
        }
        Play StartAs(int seed, YCharacter c0, YGemColor g0, YCharacter c1, YGemColor g1) { var p = new Play { Seed = seed, Rng = new Random(seed) }; p.W = new BinaryWriter(p.Out); return Deal(p, seed, c0, g0, c1, g1); }
        Play Deal(Play p, int seed, YCharacter c0, YGemColor g0, YCharacter c1, YGemColor g1)
        {
            p.W.Write((byte)'G'); p.W.Write(seed); p.W.Write((byte)c0); p.W.Write((byte)g0); p.W.Write((byte)c1); p.W.Write((byte)g1);
            p.G = Match.Create(new MatchSetup(c0, g0, c1, g1, AIDifficulty.Hard, AIDifficulty.Hard, seed));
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
            p.Ai = null; if (ai == 0 || p.D == null || p.D.Moves.Count == 0 || (!p.Hard && p.Rng.Next(ai) != 0)) return;
            var a = new YRulesGame(g) { noiseSeed = g.noiseSeed }; a.players[p.D.Actor].lastAIDesc = "";
            p.Ai = FastAI.OpenerAI.AIMove(a, p.D.Actor); p.AiRandom = a.randomGen._rng._state; p.AiWhy = a.players[p.D.Actor].lastAIDesc ?? "";
        }
        string Any(Play p)
        {
            if (p.Hard && p.Ai != null && p.Rng.Next(10) > 0 && Batch.IsLegal(p.D, p.Ai)) return p.Ai;
            var pool = Pool(p); return pool[p.Rng.Next(pool.Count)];
        }
        void Write(Play p, string mv)
        {
            var (w, d) = (p.W, p.D);
            w.Write((byte)'D'); w.Write((byte)(d == null ? 2 : d.Actor));
            Text(w, State(p.G)); Text(w, d == null ? "" : string.Join('\n', d.Moves.Select(m => enc == null ? m : $"{m} #{enc.ActionOf(m)}"))); Text(w, mv);
            w.Write(p.Idx.Count); foreach (var c in p.Idx) w.Write(c); foreach (var v in p.Val) w.Write(v);
            if (p.Ai == null) return;
            w.Write((byte)'A'); Text(w, p.Ai); w.Write(p.AiRandom); Text(w, p.AiWhy);
        }
        void Move(Play p, string mv)
        {
            Write(p, mv);
            if (tryAll > 0 && p.Rng.Next(tryAll) == 0)
            {
                p.W.Write((byte)'T'); p.W.Write(p.D.Moves.Count);
                foreach (var m in p.D.Moves) { var c = new YRulesGame(p.G) { noiseSeed = p.G.noiseSeed }; c.HandleMove(m, p.D.Actor, false, out _); Text(p.W, State(c)); }
            }
            p.Last = p.D; p.G.HandleMove(mv, p.D.Actor, false, out _);
            Look(p);
            if (stale > 0 && !p.Over && p.Rng.Next(stale) == 0) Stale(p);
        }
        void Stale(Play p)
        {
            var l = new List<(int by, int list, int at, string mv)>();
            for (int i = 0; i < p.D.Moves.Count; i++) l.Add((1 - p.D.Actor, 0, i, p.D.Moves[i]));
            if (p.Last != null) for (int i = 0; i < p.Last.Moves.Count; i++) for (int by = 0; by < 2; by++) l.Add((by, 1, i, p.Last.Moves[i]));
            p.W.Write((byte)'W'); p.W.Write(l.Count);
            foreach (var (by, list, at, mv) in l)
            {
                var c = new YRulesGame(p.G) { noiseSeed = p.G.noiseSeed }; c.HandleMove(mv, by, false, out _);
                p.W.Write((byte)by); p.W.Write((byte)list); p.W.Write((byte)at); Text(p.W, State(c));
            }
        }
        void Try(Play p)
        {
            Write(p, "");   // the position itself, no move made
            p.W.Write((byte)'t'); p.W.Write(p.D.Moves.Count);
            foreach (var m in p.D.Moves) { var c = new YRulesGame(p.G) { noiseSeed = p.G.noiseSeed }; c.HandleMove(m, p.D.Actor, false, out _); Text(p.W, State(c)); }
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

        if (opts.TryGetValue("script", out var script)) return Script(File.ReadAllLines(script));

        // One command a line, # for comments; players 0 and 1, a (active) or o (the other); zones by their number (0 hand,
        // 1 table, 2 deck, 3 discard, 4 in play, 7 destroyed, 8 items); ranks in the engine's letters, ^ for all but these:
        //   game <seed> <char> <gem> <char> <gem>     until <phase id> [active player]    play <n>      (random moves)
        //   life|meter|edge|reshuffled|down|known (cards on the deck) <player> <n>    cards <player> <from> <to> <ranks|all> [how many]
        //   do <start of a legal move>     try (every legal move on a copy)     stale (see --stale)     end (random moves to the end)
        int Script(string[] lines)
        {
            Play p = null; int bad = 0, no = 0;
            void Flush() { if (p == null) return; Write(p, ""); p.W.Flush(); p.Out.WriteTo(output); p = null; }
            void Random1() { var pool = Pool(p); Move(p, pool[p.Rng.Next(pool.Count)]); }
            void Edit(int kind, int i, int a, int b) { p.W.Write((byte)'M'); p.W.Write((byte)kind); p.W.Write((byte)i); p.W.Write((byte)a); p.W.Write((byte)b); }
            foreach (var line in lines)
            {
                no++; var t = line.Split('#')[0].Split(' ', StringSplitOptions.RemoveEmptyEntries); if (t.Length == 0) continue;
                void Fail(string why) { Console.Error.WriteLine($"line {no}: {line.Trim()}: {why}"); bad++; }
                int Who(string x) => x == "a" ? p.G.activePlayerIdx : x == "o" ? 1 - p.G.activePlayerIdx : int.Parse(x);
                if (t[0] == "game")
                {
                    Flush(); chars = [Enum.Parse<YCharacter>(t[2], true), Enum.Parse<YCharacter>(t[4], true)]; gems = [Enum.Parse<YGemColor>(t[3], true), Enum.Parse<YGemColor>(t[5], true)];
                    p = StartAs(int.Parse(t[1]), chars[0], gems[0], chars[1], gems[1]); continue;
                }
                if (t[0] == "end" && p?.Over == true) continue;
                if (p == null || p.Over) { Fail("no game running"); continue; }
                try { Do(); }
                catch (Exception e) when (e is NullReferenceException or ArgumentException or IndexOutOfRangeException or InvalidOperationException)   // the old engine itself fails: that game is left out
                { Fail($"THE ENGINE FAILED: {e.Message} {e.StackTrace?.Split('\n')[0].Trim()}"); p = null; }
                void Do() { switch (t[0])
                {
                    case "until":
                        bool There() => p.G.phaseStack[^1].Id() == t[1] && (t.Length < 3 || p.G.activePlayerIdx == int.Parse(t[2]));
                        while (!p.Over && !There()) Random1();
                        if (p.Over) Fail("not reached"); break;
                    case "play": for (int k = int.Parse(t[1]); k > 0 && !p.Over; k--) Random1(); break;
                    case "end": while (!p.Over) Random1(); break;
                    case "try": Try(p); break;
                    case "stale": Stale(p); break;
                    case "do":
                        var want = string.Join(' ', t[1..]); var m = p.D.Moves.FirstOrDefault(x => x.StartsWith(want));
                        if (m == null) Fail("legal: " + string.Join(", ", p.D.Moves)); else Move(p, m); break;
                    case "cards":
                    {
                        int i = Who(t[1]), from = int.Parse(t[2]), to = int.Parse(t[3]), left = t.Length > 5 ? int.Parse(t[5]) : 99, n = 0; bool not = t[4][0] == '^';
                        var z = p.G.players[i].zones[from];
                        for (int k = 0; k < z.Count && n < left;)
                        {
                            if (t[4] != "all" && t[4].Contains(z[k].RankSuit()[0]) == not) { k++; continue; }
                            int was = z.Count; Edit(8, i, from << 4 | to, k); p.G.MoveCard(i, z[k], (CardZone)to); n++;
                            if (z.Count == was) k++;
                        }
                        if (n == 0) Fail("no such card"); Again(); break;
                    }
                    default:
                    {
                        int i = Who(t[1]), a = int.Parse(t[2]); var q = p.G.players[i]; int kind = Array.IndexOf(["life", "meter", "edge", "", "", "", "", "", "", "reshuffled", "down", "known"], t[0]);
                        switch (kind)
                        {
                            case 0: q.life = a; break;
                            case 1: q.superMeter = a; break;
                            case 2: q.hasTheEdgeForCombats = a; if (a > 0) p.G.players[1 - i].hasTheEdgeForCombats = 0; break;
                            case 9: q.reshuffledDeckTimes = a; break;
                            case 10: q.isKnockedDown = a > 0; break;
                            case 11: q.SetTopdeckCounterForSuspendedKnownHandCards(p.G, a); break;
                            default: Fail("unknown"); return;
                        }
                        Edit(kind, i, a, 0); Again(); break;
                    }
                } }
            }
            Flush(); return bad;
            void Again() { p.G.UpdateCachedLegalCards(); Look(p); }
        }

        int next = seed0; var live = new List<Play>();
        while (true)
        {
            while (live.Count < width && next < seed0 + games) live.Add(Start(next++));
            if (live.Count == 0) break;
            foreach (var p in live.Where(p => p.Over)) { Write(p, ""); p.W.Flush(); p.Out.WriteTo(output); }
            live.RemoveAll(p => p.Over);
            if (nets.Length == 0) foreach (var p in live) Move(p, Any(p));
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

    static int Cards()
    {
        void All(int row, IEnumerable<CardData> l) { foreach (var d in l) Console.WriteLine($"{row} {(int)d.rank} {(int)d.type} {d.amountInDeck} {d.speed} {(d.abilityTextPhrased[0] != "" ? 1 : 0)} {(int)d.fromCharacter} {(int)d.fromGemColor}"); }
        for (int i = 0; i < 23; i++) if (CardData.definitions.TryGetValue((YCharacter)i, out var v)) All(i, v.Values);
        for (int i = 0; i < 8; i++) if (CardData.definitionsGemCards.TryGetValue((YGemColor)i, out var v)) All(23 + i, v.Values);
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
