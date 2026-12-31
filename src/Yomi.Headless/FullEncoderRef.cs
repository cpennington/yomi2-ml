using System.Text.Json;

namespace Yomi.Headless;

/// <summary>
/// Fixed-size features and action ids for the full game, built straight from engine objects (no JSON).
/// Features are from the viewer's side and use only what <see cref="Observation"/> exposes to them.
/// Actions: verb (play, click, opp_play, opp_click) x card rank, plus button choices (c_*, opp_c_*) from the
/// vocabulary file; copies of one rank are one action (the first legal copy is played).
/// </summary>
/// (Reference copy of FullEncoder as of commit 3aca94e, for encbench's identity check.)
public sealed class FullEncoderRef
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
    readonly int offPhase, offGlobal, offEff, offZones, offUnseen, offHist, offProps, offSummary, nPhase;
    /// <summary>Per-player game summary: opener-type rates in 5 situations, then outcome and other counts.</summary>
    const int Situations = 5, OpenerTypes = 6, SummaryBlock = Situations * (OpenerTypes + 1) + 10;
    /// <summary>Card-property block per card group: attack speeds, throw speeds (1-15), then the counts in Props.</summary>
    const int Speeds = 16, PropCount = 14, PropBlock = 2 * Speeds + PropCount, PropGroups = 4;
    public readonly List<string> ActionNames = new();

    public FullEncoderRef(string vocabPath)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(vocabPath));
        var r = doc.RootElement;
        foreach (var c in YRulesGame.validCharactersForRandomSelect) chars[c] = chars.Count;
        foreach (var g in YRulesGame.validGemsForRandomSelect) gems[g] = gems.Count;
        foreach (var p in r.GetProperty("phases").EnumerateObject().Select(p => p.Name).OrderBy(x => x, StringComparer.Ordinal)) phases[p] = phases.Count;
        nPhase = phases.Count + 1;
        foreach (var v in Verbs) for (int k = 0; k < NR; k++) ActionNames.Add($"{v} {((Rank)k)}");
        foreach (var m in r.GetProperty("move_templates").EnumerateObject().Select(p => p.Name).Where(IsChoice).OrderBy(x => x, StringComparer.Ordinal))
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
        Features = f;
    }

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
        Array.Clear(x);
        var self = g.players[me]; var opp = g.players[1 - me];
        bool oppHidden = g.IsOppTableFaceDown();
        int o = 0;
        x[o + chars.GetValueOrDefault(self.character)] = 1; o += chars.Count;
        x[o + chars.GetValueOrDefault(opp.character)] = 1; o += chars.Count;
        x[o + gems.GetValueOrDefault(self.gemColor)] = 1; o += gems.Count;
        x[o + gems.GetValueOrDefault(opp.gemColor)] = 1; o += gems.Count;
        foreach (var (p, full) in new[] { (self, true), (opp, false) })
        {
            x[o++] = p.life / 100f; x[o++] = p.superMeter / 10f; x[o++] = p.hasTheEdgeForCombats;
            x[o++] = p.isKnockedDown ? 1 : 0; x[o++] = p.usedGemStorm ? 1 : 0; x[o++] = p.reshuffledDeckTimes / 3f;
            x[o++] = p.Hand.Count / 10f; x[o++] = p.Deck.Count / 40f; x[o++] = p.Table.Count / 3f; x[o++] = p.ShenanigansCards.Count / 3f;
        }
        var setAside = new List<CardData>(); FullEncoder.SetAside(opp, setAside);   // River's hand while a stance has replaced it
        int z = offZones;
        void Zone(IEnumerable<CardInstance> cards) { foreach (var c in cards) x[z + (int)c.data.rank] += 0.25f; z += NR; }
        Zone(self.Hand); Zone(self.Discard); Zone(self.Table); Zone(self.Ongoing); Zone(self.ItemCards); Zone(self.RiverStanceCards);
        Zone(self.DestroyedCards); Zone(self.revealedHandCards);
        Zone(opp.revealedHandCards); Zone(opp.Discard); Zone(oppHidden ? [] : opp.Table); Zone(opp.Ongoing); Zone(opp.ItemCards);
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
        if (g.gemStormActiveTurns > 0) x[o + gems.GetValueOrDefault(g.gemStormActiveColor)] = 1;

        o = offEff;
        foreach (var e in self.effects) if (!e.StartsWith("AI")) x[o + Hash(FullEncoder.Tag(e), EffHash)] = 1;
        o += EffHash;
        foreach (var e in opp.effects) if (!e.StartsWith("AI")) x[o + Hash(FullEncoder.Tag(e), EffHash)] = 1;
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
    static void Summary(YRulesGame g, int me, float[] x, int off)
    {
        Span<float> cnt = stackalloc float[2 * Situations * OpenerTypes];
        Span<float> tot = stackalloc float[2 * Situations];
        Span<float> other = stackalloc float[2 * 10];
        bool[] kd = new bool[2], edge = new bool[2];
        foreach (var ev in g.log)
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

    static int Hash(string s, int n)
    {
        uint h = 2166136261;
        foreach (char c in s) { h ^= c; h *= 16777619; }
        return (int)(h % (uint)n);
    }

    /// <summary>FullEncoder.Breakpoints as it was before it reused its lists (2026-12-15): encbench's reference for the
    /// YOMI_SPEED_INPUTS block, which this encoder does not have.</summary>
    public static void BreakpointsRef(YPlayer self, YPlayer opp, bool oppHidden, float[] x, int o)
    {
        var pool = new List<CardData>();
        foreach (var c in opp.Hand) pool.Add(c.data);
        foreach (var c in opp.Deck) pool.Add(c.data);
        foreach (var c in opp.ShenanigansCards) pool.Add(c.data);
        if (oppHidden) foreach (var c in opp.Table) pool.Add(c.data);
        var revealed = new List<CardData>();
        foreach (var c in opp.revealedHandCards)
        {
            revealed.Add(c.data);
            int i = pool.FindIndex(d => d.rank == c.data.rank);
            if (i >= 0) pool.RemoveAt(i);
        }
        int h = Math.Max(0, opp.Hand.Count - opp.revealedHandCards.Count + (oppHidden ? opp.Table.Count : 0));
        int n = pool.Count;
        foreach (var kind in new[] { CardType.Attack, CardType.Throw })
        {
            int mine = int.MaxValue;
            foreach (var c in self.Hand) if (c.data.type == kind) mine = Math.Min(mine, c.data.speed);
            bool has = mine != int.MaxValue;
            x[o++] = has ? 1 : 0; x[o++] = has ? Math.Min(mine, 15) / 15f : 0;
            foreach (bool strict in new[] { true, false })
            {
                bool Beats(CardData d) => d.type == kind && (!has || (strict ? d.speed < mine : d.speed <= mine));
                int known = revealed.Count(Beats), k = pool.Count(Beats);
                double none = 1;
                for (int i = 0; i < h && n - i > 0; i++) none *= Math.Max(0, n - k - i) / (double)(n - i);
                x[o++] = known > 0 ? 1f : (float)(1 - none);
                x[o++] = (float)((known + (n > 0 ? h * (double)k / n : 0)) / 2);
            }
        }
    }

}
