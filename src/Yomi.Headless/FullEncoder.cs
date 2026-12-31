#if !NO_JSON
using System.Text.Json;
#endif

namespace Yomi.Headless;

/// <summary>
/// Fixed-size features and action ids for the full game, built straight from engine objects (no JSON).
/// Features are from the viewer's side and use only what <see cref="Observation"/> exposes to them.
/// Actions: verb (play, click, opp_play, opp_click) x card rank, plus button choices (c_*, opp_c_*) from the
/// vocabulary file; copies of one rank are one action (the first legal copy is played).
/// </summary>
public sealed class FullEncoder
{
    public static readonly int NR = (int)Rank.MAX;
    const int EffHash = 128, CombatHash = 64;
    /// <summary>Past combats encoded, most recent first.</summary>
    public const int History = 6;
    static readonly string[] Verbs = ["play", "click", "opp_play", "opp_click"];

    readonly Dictionary<YCharacter, int> chars = new();
    readonly Dictionary<YGemColor, int> gems = new();
    readonly Dictionary<string, int> phases = new();
    readonly Dictionary<string, int> choices = new();
    public readonly int Features, Actions;
    readonly int offPhase, offGlobal, offEff, offZones, offUnseen, offHist, offProps, offSummary, offSet = -1, nPhase;
    /// <summary>YOMI_SET_INPUTS=1: append a block with how each player played the earlier games of this set (the same
    /// totals as the game summary, plus the set score). A different feature layout: only for set-trained networks.</summary>
    public static readonly bool SetInputs = Environment.GetEnvironmentVariable("YOMI_SET_INPUTS") == "1";
    const int SetBlock = 2 * SummaryBlock + 3;
    /// <summary>YOMI_ORACLE=1: append hidden information (the opponent's hand and face-down card, both players' next
    /// draws) for a training-only critic. The policy must never see these columns.</summary>
    public static readonly bool Oracle = Environment.GetEnvironmentVariable("YOMI_ORACLE") == "1";
    readonly int offOracle = -1;
    /// <summary>YOMI_SPEED_INPUTS=1: append breakpoint inputs: my fastest attack and throw, and by card counting the
    /// chance the opponent's hidden hand holds one faster (or as fast). A different layout, before set/oracle blocks.</summary>
    public static readonly bool SpeedInputs = Environment.GetEnvironmentVariable("YOMI_SPEED_INPUTS") == "1";
    internal const int SpeedBlock = 12;
    readonly int offSpeed = -1;
    /// <summary>YOMI_GEM_INPUTS=1 (2026-12-17): the expansion gems Orange and Diamond get inputs of their own, six columns after the speed block (my gem, the opponent's, the active storm's, each Orange then Diamond),
    /// and the one-hot gem blocks keep the six base gems whatever list the game uses, so every net trained without it loads with zeros here and plays as before.</summary>
    public static readonly bool GemInputs = Environment.GetEnvironmentVariable("YOMI_GEM_INPUTS") == "1";
    internal const int GemBlock = 6;
    readonly int offGem = -1;
    /// <summary>YOMI_OPTION_INPUTS=1 (2026-12-23): what the opponent can still do. For any block, dodge, throw and reversal (attack or throw above speed 10), the chance by card counting that they hold at least one:
    /// four chances, then their log-odds (cut at +-6, divided by 6). The nets only know these roughly (docs/results/2026-12-23-what-the-opponent-can-still-do.md). After the gem block; older nets load with zeros here.</summary>
    public static readonly bool OptionInputs = Environment.GetEnvironmentVariable("YOMI_OPTION_INPUTS") == "1";
    internal const int OptionKinds = 4, OptionBlock = 2 * OptionKinds;
    readonly int offOption = -1;
    /// <summary>First oracle column (the public features end here), or -1.</summary>
    public int OracleStart => offOracle;
    /// <summary>Per-player game summary: opener-type rates in 5 situations, then outcome and other counts.</summary>
    const int Situations = 5, OpenerTypes = 6, SummaryBlock = Situations * (OpenerTypes + 1) + 10;
    /// <summary>Card-property block per card group: attack speeds, throw speeds (1-15), then the counts in Props.</summary>
    const int Speeds = 16, PropCount = 14, PropBlock = 2 * Speeds + PropCount, PropGroups = 4;
    public readonly List<string> ActionNames = new();

#if !NO_JSON
    public FullEncoder(string vocabPath) : this(VocabLists(vocabPath)) { }

    /// <summary>The vocabulary's phase ids and move templates (what the encoder reads from vocab.json).</summary>
    public static (List<string> phases, List<string> moves) VocabLists(string vocabPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(vocabPath));
        var r = doc.RootElement;
        return (r.GetProperty("phases").EnumerateObject().Select(p => p.Name).ToList(),
                r.GetProperty("move_templates").EnumerateObject().Select(p => p.Name).ToList());
    }
#endif

    /// <param name="charList">Character one-hot order; default the engine's list. The game client replaces the gem
    /// list (8 gems with the expansion, against 6 in training), so the in-game bot passes the training lists.</param>
    public FullEncoder((List<string> phases, List<string> moves) vocab, IList<YCharacter> charList = null, IList<YGemColor> gemList = null)
    {
        foreach (var c in charList ?? YRulesGame.validCharactersForRandomSelect) chars[c] = chars.Count;
        foreach (var g in gemList ?? (GemInputs ? YGemColorEx.All6Base : YRulesGame.validGemsForRandomSelect)) gems[g] = gems.Count;
        foreach (var p in vocab.phases.OrderBy(x => x, StringComparer.Ordinal)) phases[p] = phases.Count;
        nPhase = phases.Count + 1;
        foreach (var v in Verbs) for (int k = 0; k < NR; k++) ActionNames.Add($"{v} {((Rank)k)}");
        foreach (var m in vocab.moves.Where(IsChoice).OrderBy(x => x, StringComparer.Ordinal))
        {
            choices[m] = ActionNames.Count; ActionNames.Add(m);
        }
        ActionNames.Add("other_choice");
        Actions = ActionNames.Count;

        int f = 2 * chars.Count + 2 * gems.Count + 2 * 10;
        offZones = f; f += 15 * NR;
        offPhase = f; f += 2 * nPhase;
        offGlobal = f; f += 12 + gems.Count;
        offEff = f; f += 2 * EffHash + 2 * CombatHash;
        // Appended after the original 1,413 so older networks can be widened with zero weights.
        offUnseen = f; f += 2 * NR;                 // copies per rank I can't see: my deck; their hand + deck + face-down
        offHist = f; f += History * (2 * NR + 3);   // last combats: my opener rank, theirs, and I won / they won / neither
        offProps = f; f += PropGroups * PropBlock;  // card properties of my hand, my deck, their revealed cards, their unseen cards
        offSummary = f; f += 2 * SummaryBlock;      // how each player has played this game (me, then the opponent)
        if (SpeedInputs) { offSpeed = f; f += SpeedBlock; }   // breakpoints vs the opponent's unseen cards
        if (GemInputs) { offGem = f; f += GemBlock; }   // Orange and Diamond gems (before the set and oracle blocks, so the public inputs stay one prefix)
        if (OptionInputs) { offOption = f; f += OptionBlock; }   // the chances that the opponent holds each kind of answer
        if (SetInputs) { offSet = f; f += SetBlock; }   // earlier games of this set
        if (Oracle) { offOracle = f; f += 4 * NR + PropBlock; }
        Features = f;
    }

    /// <summary>Which part of the input feature i belongs to, for messages (LeakCheck).</summary>
    public string Place(int i)
    {
        string[] zones = ["my hand", "my discard", "my table", "my ongoing", "my items", "my stance zone", "my destroyed", "my shown cards", "their shown cards", "their discard", "their table", "their ongoing", "their items",
            "their stance zone", "their destroyed"];
        if (i < offZones) return "players"; if (i < offPhase) return zones[(i - offZones) / NR]; if (i < offGlobal) return "phase"; if (i < offEff) return "globals";
        if (i < offUnseen) return i < offEff + EffHash ? "my effects" : i < offEff + 2 * EffHash ? "their effects" : "combat effects";
        if (i < offHist) return i < offUnseen + NR ? "my deck" : "their unseen cards"; if (i < offProps) return "history"; if (i < offSummary) return "card properties";
        return i < offSummary + 2 * SummaryBlock ? "summary" : "later blocks";
    }

    [ThreadStatic] static List<CardData> setAside;

    /// <summary>In Finesse and Hyper Finesse the engine keeps River's normal hand in RiverStanceCards, beside the public stance cards. The opponent must not see it (until 2026-12-31 every net did): these are its
    /// cards but for those shown before the stance (the effect BK), counted by rank. They count as unseen; the shown ones stay in the stance zone. Empty outside a stance.</summary>
    internal static void SetAside(YPlayer p, List<CardData> cards)
    {
        cards.Clear(); if (p.RiverStanceCards.Count == 0) return;
        foreach (var c in p.RiverStanceCards) if (!c.data.rank.IsRiverStanceCard()) cards.Add(c.data);
        if (cards.Count == 0) return;
        foreach (var e in p.effects)
            if (e.StartsWith("BK", StringComparison.Ordinal))
                for (int k = 2; k + 1 < e.Length; k += 2) { var r = RankEx.FromCharacter(e[k]); int at = cards.FindIndex(c => c.rank == r); if (at >= 0) cards.RemoveAt(at); }
    }

    /// <summary>The text of an effect that is hashed. Dragon Midori keeps the human hand and deck in HH and HD, card by card; only the tag counts.</summary>
    internal static string Tag(string e) => e.StartsWith("HH", StringComparison.Ordinal) ? "HH" : e.StartsWith("HD", StringComparison.Ordinal) ? "HD" : e;

    static bool IsChoice(string m) => !m.Contains(' ');

    /// <summary>Action id of a move string, or -1 if it is not a known move shape.</summary>
    public int ActionOf(string m)
    {
        int sp = m.IndexOf(' ');
        if (sp < 0) return choices.TryGetValue(m, out int c) ? c : Actions - 1;
        int v = Array.IndexOf(Verbs, m[..sp]);
        if (v < 0) return -1;
        var rank = RankEx.FromCharacter(m[sp + 1]);
        return v * NR + (int)rank;
    }

    public void Encode(YRulesGame g, int me, Actions.Decision d, float[] x)
    {
        Array.Clear(x, 0, x.Length);
        var self = g.players[me]; var opp = g.players[1 - me];
        bool oppHidden = g.IsOppTableFaceDown();
        int o = 0;
        x[o + chars.GetValueOrDefault(self.character)] = 1; o += chars.Count;
        x[o + chars.GetValueOrDefault(opp.character)] = 1; o += chars.Count;
        if (gems.TryGetValue(self.gemColor, out var gs) || !GemInputs) x[o + gs] = 1; o += gems.Count;
        if (gems.TryGetValue(opp.gemColor, out var go) || !GemInputs) x[o + go] = 1; o += gems.Count;
        for (int pi = 0; pi < 2; pi++)
        {
            var p = pi == 0 ? self : opp;
            x[o++] = p.life / 100f; x[o++] = p.superMeter / 10f; x[o++] = p.hasTheEdgeForCombats;
            x[o++] = p.isKnockedDown ? 1 : 0; x[o++] = p.usedGemStorm ? 1 : 0; x[o++] = p.reshuffledDeckTimes / 3f;
            x[o++] = p.Hand.Count / 10f; x[o++] = p.Deck.Count / 40f; x[o++] = p.Table.Count / 3f; x[o++] = p.ShenanigansCards.Count / 3f;
        }
        SetAside(opp, setAside ??= new List<CardData>(16));   // River's hand while a stance has replaced it
        int z = offZones;
        void Zone(List<CardInstance> cards) { foreach (var c in cards) x[z + (int)c.data.rank] += 0.25f; z += NR; }   // List: no boxed enumerator
        Zone(self.Hand); Zone(self.Discard); Zone(self.Table); Zone(self.Ongoing); Zone(self.ItemCards); Zone(self.RiverStanceCards);
        Zone(self.DestroyedCards); Zone(self.revealedHandCards);
        Zone(opp.revealedHandCards); Zone(opp.Discard); if (oppHidden) z += NR; else Zone(opp.Table); Zone(opp.Ongoing); Zone(opp.ItemCards);
        int zs = z; Zone(opp.RiverStanceCards); foreach (var c in setAside) x[zs + (int)c.rank] -= 0.25f;
        Zone(opp.DestroyedCards);

        if (g.phaseStack.Count > 0) x[offPhase + phases.GetValueOrDefault(g.phaseStack[^1].Id(), nPhase - 1)] = 1;
        foreach (var ph in g.phaseStack) x[offPhase + nPhase + phases.GetValueOrDefault(ph.Id(), nPhase - 1)] = 1;

        o = offGlobal;
        x[o++] = g.turnNumber / 30f; x[o++] = g.activePlayerIdx == me ? 1 : 0;
        x[o++] = d != null && d.Target == me ? 1 : 0; x[o++] = d != null && d.Target != d.Actor ? 1 : 0;
        x[o++] = g.gemStormActiveTurns / 3f; x[o++] = g.gemStormActiveTurns > 0 && g.gemStormActivePlayerIdx == me ? 1 : 0;
        x[o++] = g.gemStormActiveTurns > 0 && g.gemStormActivePlayerIdx != me ? 1 : 0;
        x[o++] = g.comboContinuer == me ? 1 : 0; x[o++] = g.comboContinuer == 1 - me ? 1 : 0; x[o++] = g.comboHits.Count / 5f;
        x[o++] = self.life <= opp.life ? 1 : 0; x[o++] = 1;   // bias
        if (g.gemStormActiveTurns > 0 && (gems.TryGetValue(g.gemStormActiveColor, out var gc) || !GemInputs)) x[o + gc] = 1;
        if (offGem >= 0)
        {
            if (self.gemColor == YGemColor.Orange) x[offGem] = 1; else if (self.gemColor == YGemColor.Diamond) x[offGem + 1] = 1;
            if (opp.gemColor == YGemColor.Orange) x[offGem + 2] = 1; else if (opp.gemColor == YGemColor.Diamond) x[offGem + 3] = 1;
            if (g.gemStormActiveTurns > 0) { if (g.gemStormActiveColor == YGemColor.Orange) x[offGem + 4] = 1; else if (g.gemStormActiveColor == YGemColor.Diamond) x[offGem + 5] = 1; }
        }

        o = offEff;
        foreach (var e in self.effects) if (!e.StartsWith("AI")) x[o + Hash(Tag(e), EffHash)] = 1;
        o += EffHash;
        foreach (var e in opp.effects) if (!e.StartsWith("AI")) x[o + Hash(Tag(e), EffHash)] = 1;
        o += EffHash;
        foreach (var e in self.combatEffects) x[o + Hash(e, CombatHash)] = 1;
        o += CombatHash;
        if (!oppHidden) foreach (var e in opp.combatEffects) x[o + Hash(e, CombatHash)] = 1;

        // Card counting, as Hard AI does it: what is left unseen, per rank. For the opponent that is their hand, deck,
        // face-down table and shenanigans, minus cards revealed from their hand (the deck list is public).
        o = offUnseen;
        foreach (var c in self.Deck) x[o + (int)c.data.rank] += 0.25f;
        o += NR;
        foreach (var c in opp.Hand) x[o + (int)c.data.rank] += 0.25f;
        foreach (var c in opp.Deck) x[o + (int)c.data.rank] += 0.25f;
        foreach (var c in opp.ShenanigansCards) x[o + (int)c.data.rank] += 0.25f;
        foreach (var c in setAside) x[o + (int)c.rank] += 0.25f;
        if (oppHidden) foreach (var c in opp.Table) x[o + (int)c.data.rank] += 0.25f;
        foreach (var c in opp.revealedHandCards) x[o + (int)c.data.rank] = Math.Max(0, x[o + (int)c.data.rank] - 0.25f);

        // History: the last combats from the game log, newest first.
        o = offHist; int seen = 0;
        for (int i = g.log.Count - 1; i >= 0 && seen < History; i--)
        {
            var ev = g.log[i];
            if (ev.type != LogEventType.Combat || ev.cards == null || ev.cards.Count < 2) continue;
            var mine = ev.cards[me]; var theirs = ev.cards[1 - me];
            if (mine != null) x[o + (int)mine.data.rank] = 1;
            if (theirs != null) x[o + NR + (int)theirs.data.rank] = 1;
            x[o + 2 * NR + (ev.playerIdx == me ? 0 : ev.playerIdx == 1 - me ? 1 : 2)] = 1;
            o += 2 * NR + 3; seen++;
        }

        // Card properties, so speeds compare across characters: my hand, my deck, their revealed hand, their unseen cards.
        o = offProps;
        foreach (var c in self.Hand) Props(x, o, c.data, 1);
        o += PropBlock;
        foreach (var c in self.Deck) Props(x, o, c.data, 1);
        o += PropBlock;
        foreach (var c in opp.revealedHandCards) Props(x, o, c.data, 1);
        o += PropBlock;
        foreach (var c in opp.Hand) Props(x, o, c.data, 1);
        foreach (var c in opp.Deck) Props(x, o, c.data, 1);
        foreach (var c in opp.ShenanigansCards) Props(x, o, c.data, 1);
        foreach (var c in setAside) Props(x, o, c, 1);
        if (oppHidden) foreach (var c in opp.Table) Props(x, o, c.data, 1);
        foreach (var c in opp.revealedHandCards) Props(x, o, c.data, -1);

        Summary(g, me, x, offSummary);
        if (offSpeed >= 0) Breakpoints(self, opp, oppHidden, x, offSpeed);
        if (offOption >= 0) Options(opp, oppHidden, x, offOption);
        if (offOracle >= 0)
        {
            int q = offOracle;
            foreach (var c in opp.Hand) x[q + (int)c.data.rank] += 0.25f;
            q += NR;
            foreach (var c in opp.Table) x[q + (int)c.data.rank] += 1f;
            q += NR;
            for (int i = 0; i < Math.Min(3, self.Deck.Count); i++) x[q + (int)self.Deck[self.Deck.Count - 1 - i].data.rank] += 1f / 3;   // drawn from the end
            q += NR;
            for (int i = 0; i < Math.Min(3, opp.Deck.Count); i++) x[q + (int)opp.Deck[opp.Deck.Count - 1 - i].data.rank] += 1f / 3;
            q += NR;
            foreach (var c in opp.Hand) Props(x, q, c.data, 1);
        }
        if (offSet >= 0 && setPriors.TryGetValue(g, out var sp))
        {
            Write(sp.Cnt, sp.Tot, sp.Other, me, x, offSet);
            int b = offSet + 2 * SummaryBlock;
            x[b] = sp.Wins[me] / 4f; x[b + 1] = sp.Wins[1 - me] / 4f; x[b + 2] = sp.Played / 7f;
        }
    }

    /// <summary>Totals of the earlier games in a set (player-indexed, like SumState) and the score.</summary>
    public sealed class SetPrior
    {
        public readonly float[] Cnt = new float[2 * Situations * OpenerTypes], Tot = new float[2 * Situations], Other = new float[2 * 10];
        public readonly int[] Wins = new int[2]; public int Played;
        public SetPrior Clone()
        {
            var c = new SetPrior { Played = Played };
            Cnt.CopyTo(c.Cnt, 0); Tot.CopyTo(c.Tot, 0); Other.CopyTo(c.Other, 0); Wins.CopyTo(c.Wins, 0);
            return c;
        }
    }
    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<YRulesGame, SetPrior> setPriors = new();
    public static void AttachSet(YRulesGame g, SetPrior p) => setPriors.AddOrUpdate(g, p);
    /// <summary>Add a finished game to the set's totals.</summary>
    public static void AddGame(SetPrior p, YRulesGame g, int winner)
    {
        bool[] kd = new bool[2], edge = new bool[2];
        foreach (var ev in g.log) Accumulate(ev, p.Cnt, p.Tot, p.Other, kd, edge);
        if (winner == 0 || winner == 1) p.Wins[winner]++;
        p.Played++;
    }

    static int OpenerType(CardInstance c) => c == null ? 5 : c.data.type switch
    {
        CardType.Attack => 0, CardType.Throw => 1, CardType.Dodge => 3, CardType.Ability => 4, _ => 2,   // 2: any block
    };

    /// <summary>
    /// How each player has played so far this game, from the game log: for each situation at a combat (neutral, I'm
    /// knocked down, they're knocked down, I have the edge, they have the edge), the share of each opener type I chose
    /// (attack, throw, block, dodge, ability, none) and how many such combats there were; then combats won / lost /
    /// neither, power-ups, exchanges, combos, combo hits, combo damage, draws from blocking and gem storms.
    /// Knockdown and edge are tracked from the events that cause them and last until the next combat.
    /// </summary>
    /// <summary>Summary's running totals for one game. The log is appended to, and the only event changed later is
    /// the most recent combat (DoLogCombo sets its knockdown / edge once a single-hit combo resolves), so the totals
    /// are kept up to the last combat event and each call adds that event and the ones after it. A log that was
    /// replaced or shortened, or whose kept part changed, is read again from the start. YOMI_ENC_CHECK=1 also reads
    /// the whole log every time and fails on any difference.</summary>
    sealed class SumState
    {
        public readonly float[] Cnt = new float[2 * Situations * OpenerTypes], Tot = new float[2 * Situations], Other = new float[2 * 10];
        public readonly bool[] Kd = new bool[2], Edge = new bool[2];
        public List<LogEvent> Log; public int Done; public LogEvent Last;
        public void Reset(List<LogEvent> log)
        {
            Array.Clear(Cnt, 0, Cnt.Length); Array.Clear(Tot, 0, Tot.Length); Array.Clear(Other, 0, Other.Length); Kd[0] = Kd[1] = Edge[0] = Edge[1] = false;
            Log = log; Done = 0; Last = null;
        }
        public void CopyTo(SumState o)
        {
            Cnt.CopyTo(o.Cnt, 0); Tot.CopyTo(o.Tot, 0); Other.CopyTo(o.Other, 0); Kd.CopyTo(o.Kd, 0); Edge.CopyTo(o.Edge, 0);
        }
        public void Add(LogEvent ev) => Accumulate(ev, Cnt, Tot, Other, Kd, Edge);
        public bool SameTotals(SumState o) => Cnt.AsSpan().SequenceEqual(o.Cnt) && Tot.AsSpan().SequenceEqual(o.Tot) &&
            Other.AsSpan().SequenceEqual(o.Other) && Kd.AsSpan().SequenceEqual(o.Kd) && Edge.AsSpan().SequenceEqual(o.Edge);
    }
    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<YRulesGame, SumState> sums = new();
    [ThreadStatic] static SumState sumTmp;
    static readonly bool encCheck = Environment.GetEnvironmentVariable("YOMI_ENC_CHECK") == "1";

    static void Summary(YRulesGame g, int me, float[] x, int off)
    {
        var st = sums.GetValue(g, _ => new SumState());
        var log = g.log;
        if (st.Log != log || st.Done > log.Count || (st.Done > 0 && !ReferenceEquals(log[st.Done - 1], st.Last))) st.Reset(log);
        // keep everything before the last combat event
        int last = -1;
        for (int i = log.Count - 1; i >= st.Done; i--) if (log[i].type == LogEventType.Combat) { last = i; break; }
        if (last > st.Done)
        {
            for (int i = st.Done; i < last; i++) st.Add(log[i]);
            st.Done = last; st.Last = log[last - 1];
        }
        var t = sumTmp ??= new SumState();
        st.CopyTo(t);
        for (int i = st.Done; i < log.Count; i++) t.Add(log[i]);
        Write(t.Cnt, t.Tot, t.Other, me, x, off);
        if (encCheck)
        {
            var full = new SumState();
            foreach (var ev in log) full.Add(ev);
            if (!full.SameTotals(t)) throw new InvalidOperationException("FullEncoder.Summary: running totals differ from the log");
        }
    }
    static void Accumulate(LogEvent ev, float[] cnt, float[] tot, float[] other, bool[] kd, bool[] edge)
    {
        int p = ev.playerIdx;
        switch (ev.type)
        {
            case LogEventType.Combat:
                if (ev.cards == null || ev.cards.Count < 2) break;
                for (int q = 0; q < 2; q++)
                {
                    int sit = kd[q] ? 1 : kd[1 - q] ? 2 : edge[q] ? 3 : edge[1 - q] ? 4 : 0;
                    cnt[(q * Situations + sit) * OpenerTypes + OpenerType(ev.cards[q])] += 1;
                    tot[q * Situations + sit] += 1;
                    other[q * 10 + (p == q ? 0 : p == 1 - q ? 1 : 2)] += 1;
                }
                kd[0] = kd[1] = edge[0] = edge[1] = false;
                // a combat won by a single hit (no combo) carries its knockdown / edge itself
                if (p >= 0 && p <= 1)
                {
                    if (ev.endsWithKnockdown || ev.cards[p]?.data.type == CardType.Throw) kd[1 - p] = true;   // throws knock down
                    if (ev.endsWithEdge) edge[p] = true;
                }
                break;
            case LogEventType.Combo:
                if (p < 0 || p > 1) break;
                other[p * 10 + 5] += 1;
                other[p * 10 + 6] += ev.comboHits?.Count ?? 0;
                other[p * 10 + 7] += ev.totalDamage;
                if (ev.endsWithKnockdown) kd[1 - p] = true;
                if (ev.endsWithEdge) edge[p] = true;
                break;
            case LogEventType.Ability: case LogEventType.AbilityTrigger: case LogEventType.InnateTrigger: case LogEventType.Misc:
                if (p < 0 || p > 1) break;
                if (ev.endsWithKnockdown) kd[1 - p] = true;
                if (ev.endsWithEdge) edge[p] = true;
                break;
            case LogEventType.Powerup: if (p >= 0 && p <= 1) other[p * 10 + 3] += 1; break;
            case LogEventType.Exchange: if (p >= 0 && p <= 1) other[p * 10 + 4] += 1; break;
            case LogEventType.DrawFromBlock: if (p >= 0 && p <= 1) other[p * 10 + 8] += 1; break;
            case LogEventType.GemStorm: if (p >= 0 && p <= 1) other[p * 10 + 9] += 1; break;
        }
    }

    static void Write(float[] cnt, float[] tot, float[] other, int me, float[] x, int off)
    {
        for (int side = 0; side < 2; side++)
        {
            int q = side == 0 ? me : 1 - me, o = off + side * SummaryBlock;
            for (int sit = 0; sit < Situations; sit++)
            {
                float t = tot[q * Situations + sit];
                for (int k = 0; k < OpenerTypes; k++) x[o++] = t > 0 ? cnt[(q * Situations + sit) * OpenerTypes + k] / t : 0;
                x[o++] = t / 10f;
            }
            for (int k = 0; k < 10; k++)
                x[o++] = other[q * 10 + k] / (k == 7 ? 100f : k == 6 ? 20f : 10f);
        }
    }

    [ThreadStatic] static List<CardData> bpPool, bpRevealed;   // reused: Breakpoints runs on every decision (2026-12-15, speed)

    internal static void Breakpoints(YPlayer self, YPlayer opp, bool oppHidden, float[] x, int o)
    {
        int h = Unseen(opp, oppHidden, out var pool, out var revealed), n = pool.Count;
        for (int ki = 0; ki < 2; ki++)
        {
            var kind = ki == 0 ? CardType.Attack : CardType.Throw;
            int mine = int.MaxValue;
            foreach (var c in self.Hand) if (c.data.type == kind) mine = Math.Min(mine, c.data.speed);
            bool has = mine != int.MaxValue;
            x[o++] = has ? 1 : 0; x[o++] = has ? Math.Min(mine, 15) / 15f : 0;
            for (int si = 0; si < 2; si++)
            {
                bool strict = si == 0;
                int known = 0, k = 0;
                foreach (var d in revealed) if (d.type == kind && (!has || (strict ? d.speed < mine : d.speed <= mine))) known++;
                foreach (var d in pool) if (d.type == kind && (!has || (strict ? d.speed < mine : d.speed <= mine))) k++;
                double none = 1;
                for (int i = 0; i < h && n - i > 0; i++) none *= Math.Max(0, n - k - i) / (double)(n - i);
                x[o++] = known > 0 ? 1f : (float)(1 - none);
                x[o++] = (float)((known + (n > 0 ? h * (double)k / n : 0)) / 2);
            }
        }
    }

    /// <summary>The opponent's cards as I can count them: `pool` holds the ones I cannot place (hand, deck, face-down), `revealed` the hand cards I have seen. Returns how many of the pool are in the hand or face down.</summary>
    static int Unseen(YPlayer opp, bool oppHidden, out List<CardData> pool, out List<CardData> revealed)
    {
        pool = bpPool ??= new List<CardData>(64); pool.Clear();
        foreach (var c in opp.Hand) pool.Add(c.data);
        foreach (var c in opp.Deck) pool.Add(c.data);
        foreach (var c in opp.ShenanigansCards) pool.Add(c.data);
        if (oppHidden) foreach (var c in opp.Table) pool.Add(c.data);
        revealed = bpRevealed ??= new List<CardData>(16); revealed.Clear();
        foreach (var c in opp.revealedHandCards)
        {
            revealed.Add(c.data);
            for (int j = 0; j < pool.Count; j++) if (pool[j].rank == c.data.rank) { pool.RemoveAt(j); break; }
        }
        return Math.Max(0, opp.Hand.Count - opp.revealedHandCards.Count + (oppHidden ? opp.Table.Count : 0));
    }

    /// <summary>Which of the answers in the option inputs a card is: any block, dodge, throw, reversal (a fast throw is both of the last two).</summary>
    internal static bool IsOption(CardData d, int kind) => kind switch
    {
        0 => d.type is CardType.LowBlock or CardType.HighBlock or CardType.FullBlock,
        1 => d.type == CardType.Dodge,
        2 => d.type == CardType.Throw,
        _ => d.type is CardType.Attack or CardType.Throw && d.speed > 10,
    };

    internal static void Options(YPlayer opp, bool oppHidden, float[] x, int o)
    {
        int h = Unseen(opp, oppHidden, out var pool, out var revealed), n = pool.Count;
        for (int kind = 0; kind < OptionKinds; kind++)
        {
            bool known = false; int k = 0;
            foreach (var d in revealed) known |= IsOption(d, kind);
            foreach (var d in pool) if (IsOption(d, kind)) k++;
            double none = known ? 0 : 1;
            for (int i = 0; i < h && n - i > 0; i++) none *= Math.Max(0, n - k - i) / (double)(n - i);
            x[o + kind] = (float)(1 - none);
            x[o + OptionKinds + kind] = (float)(none <= 0 ? 1 : none >= 1 ? -1 : Math.Clamp(Math.Log((1 - none) / none), -6, 6) / 6);
        }
    }

    static void Props(float[] x, int o, CardData d, int sign)
    {
        float w = 0.25f * sign;
        if (d.type == CardType.Attack) x[o + Math.Clamp(d.speed, 0, Speeds - 1)] += w;
        if (d.type == CardType.Throw) x[o + Speeds + Math.Clamp(d.speed, 0, Speeds - 1)] += w;
        o += 2 * Speeds;
        switch (d.type)
        {
            case CardType.Dodge: x[o] += w; break;
            case CardType.LowBlock: x[o + 1] += w; break;
            case CardType.HighBlock: x[o + 2] += w; break;
            case CardType.FullBlock: x[o + 3] += w; break;
            case CardType.Ability: x[o + 4] += w; break;
        }
        if (d.isHighAttack) x[o + 5] += w;
        if (d.isLowAttack) x[o + 6] += w;
        if (d.projectileLevel > 0) x[o + 7] += w;
        if (d.IsArmored(false)) x[o + 8] += w;
        if (d.IsUndodgeable()) x[o + 9] += w;
        if (d.IsSuper()) x[o + 10] += w;
        if (d.isUnsafeOnBlock) x[o + 11] += w;
        x[o + 12] += w * d.damage / 10f;
        x[o + 13] += w * d.comboPoints / 4f;
    }

    /// <summary>Static card features per (character, gem, rank), for a move head that scores a "play X" by what X
    /// is for that character (DouZero-style move features). Rows are in this encoder's character and gem order (the
    /// one-hot blocks at the start of a row); a rank with no card is all zeros.</summary>
    public const int ActFeatures = 1 + 7 + 2 * Speeds + 9 + 16 + 6;
    public float[] ActionTable()
    {
        var t = new float[chars.Count * gems.Count * NR * ActFeatures];
        foreach (var (c, ci) in chars) foreach (var (g, gi) in gems) for (int r = 0; r < NR; r++)
        {
            CardData d = null;
            try { d = CardData.DefinitionFor(c, g, (Rank)r); } catch { }
            if (d == null) continue;
            int o = ((ci * gems.Count + gi) * NR + r) * ActFeatures;
            t[o++] = 1;
            t[o + Math.Clamp((int)d.type, 0, 6)] = 1; o += 7;
            if (d.type == CardType.Attack) t[o + Math.Clamp(d.speed, 0, Speeds - 1)] = 1;
            if (d.type == CardType.Throw) t[o + Speeds + Math.Clamp(d.speed, 0, Speeds - 1)] = 1;
            o += 2 * Speeds;
            t[o++] = d.damage / 10f; t[o++] = d.blockDamage / 10f; t[o++] = d.comboPoints / 4f; t[o++] = d.maxPumps / 4f;
            t[o++] = d.pumpDamage / 10f; t[o++] = d.pumpDamage2 / 10f; t[o++] = d.superMeterCost / 4f;
            t[o++] = d.projectileLevel / 3f; t[o++] = d.amountInDeck / 4f;
            bool F(Func<bool> f) { try { return f(); } catch { return false; } }
            foreach (var b in new[] { d.isUnsafeOnBlock, d.isKdOnHit, d.gainsTheEdgeOnBlockOrHit, d.isHighAttack, d.isLowAttack,
                                      d.isExchangeable, d.isLeafNormal, d.isFinalNormal, F(() => d.IsArmored(false)),
                                      F(d.IsLightArmored), F(() => d.IsUndodgeable()), F(d.IsSuper), F(d.IsNormal),
                                      F(d.IsSpecial), F(d.IsGemRank), F(d.IsLockdown) })
                t[o++] = b ? 1 : 0;
            t[o + Math.Clamp((int)d.comboProperty, 0, 5)] = 1;
        }
        return t;
    }

    /// <summary>(characters, gems) in the one-hot order.</summary>
    public (int, int) CharGemCounts => (chars.Count, gems.Count);

    static int Hash(string s, int n)
    {
        uint h = 2166136261;
        foreach (char c in s) { h ^= c; h *= 16777619; }
        return (int)(h % (uint)n);
    }
}
