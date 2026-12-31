namespace Yomi.Headless;

/// <summary>
/// leakcheck: does the encoder's input tell a player anything it cannot know? (Cale, 2026-12-30, after nets were found to see River's hand in a stance.)
///   leakcheck --games 440 [--seed 1]
/// At every decision everything the mover cannot see is dealt again (HiddenCards.Redraw) and the input must stay the same; and at every first opener the mover's other choices are played too: the
/// second player, who sees a face-down card, must get the same input after each. Every character sits in both seats. New hidden places (a zone, an effect tag that lists cards) belong in Redraw.
/// </summary>
public static class LeakCheck
{
    public static int Run(IReadOnlyDictionary<string, string> opts, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "440")), seed0 = int.Parse(opts.GetValueOrDefault("seed", "1"));
        var enc = new FullEncoder(Path.Combine(repoRoot, "data", "full", "vocab.json"));
        var a = new float[enc.Features]; var b = new float[enc.Features]; var chars = YRulesGame.validCharactersForRandomSelect; var gems = YRulesGame.validGemsForRandomSelect;
        long redraws = 0, changedDeals = 0, openers = 0, failed = 0; var leaks = new SortedDictionary<string, (long N, string First)>(StringComparer.Ordinal); var states = new SortedDictionary<string, long>(StringComparer.Ordinal);
        for (int gi = 0; gi < games; gi++)
        {
            int s = seed0 + gi; var rng = new Random(s); var dice = new Random(s * 31);
            var g = Match.Create(new MatchSetup(chars[gi % chars.Count], gems[rng.Next(gems.Count)], chars[(gi / 2 + gi / chars.Count) % chars.Count], gems[rng.Next(gems.Count)], AIDifficulty.Hard, AIDifficulty.Hard, s));
            for (int i = 0; i < 3000; i++)
            {
                var d = Actions.Legal(g); if (d == null || d.Moves.Count == 0) break;
                int me = d.Actor; var opp = g.players[1 - me];
                enc.Encode(g, me, d, a); var r = HiddenCards.Redraw(g, me, dice, out bool changed); enc.Encode(r, me, d, b); redraws++; if (changed) changedDeals++;
                string state = opp.character + (opp.effects.Contains("FS") ? " in Finesse" : opp.effects.Contains("HS") ? " in Hyper Finesse" : "");
                states[state] = states.GetValueOrDefault(state) + 1;
                if (See(g) != See(r)) { string k = $"cards dealt again: {state}, Observation.For"; var old = leaks.GetValueOrDefault(k, (0, $"first in game {gi} move {i}, {d.Phase}")); leaks[k] = (old.Item1 + 1, old.Item2); failed++; }
                string See(YRulesGame q) { var v = Observation.For(q, me); v.Remove("legal"); return System.Text.Json.JsonSerializer.Serialize(v); }
                Compare("cards dealt again", state, d.Phase, gi, i);
                if (d.Phase == OpenerSearch.FirstOpener)
                {
                    string first = null; Actions.Decision seen = null;
                    foreach (string m in d.Moves.Where(m => m.Contains(' ')).OrderBy(_ => dice.Next()).Take(4))
                    {
                        var c = g.Clone(); c.undoStates.Clear(); c.HandleMove(m, me, false, out _); var n = Actions.Legal(c); if (n == null || n.Actor == me || n.Phase != OpenerSearch.SecondOpener) continue;
                        if (first == null) { first = m; seen = n; enc.Encode(c, n.Actor, n, a); continue; }
                        openers++; enc.Encode(c, n.Actor, n, b); Compare("another face-down card", g.players[me].character.ToString(), d.Phase, gi, i);
                    }
                }
                string mv = rng.Next(5) == 0 ? "" : BuiltinAgent.Instance.Choose(g, d, rng);
                if (mv == "" || !Batch.IsLegal(d, mv))
                {
                    var pool = d.Moves.Where(m => !m.EndsWith("c_cancel") && !m.EndsWith("c_undo")).ToList(); mv = (pool.Count > 0 ? pool : d.Moves)[rng.Next((pool.Count > 0 ? pool : d.Moves).Count)];
                }
                g.HandleMove(mv, d.Actor, false, out _);
            }
        }
        void Compare(string how, string who, string phase, int gi, int i)
        {
            var blocks = new HashSet<string>();
            for (int j = 0; j < a.Length; j++) if (Math.Abs(a[j] - b[j]) > 1e-3f) blocks.Add(enc.Place(j));   // sums of the same cards in another order may differ in the last bits
            foreach (string p in blocks)
            {
                string k = $"{how}: {who}, {p}"; var old = leaks.GetValueOrDefault(k, (0, $"first in game {gi} move {i}, {phase}")); leaks[k] = (old.Item1 + 1, old.Item2);
            }
            if (blocks.Count > 0) failed++;
        }
        Console.WriteLine($"looked at: {string.Join(", ", states.Select(x => $"{x.Key} {x.Value}"))}");
        foreach (var (k, v) in leaks) Console.WriteLine($"LEAK {k}: {v.N} times, {v.First}");
        Console.WriteLine($"{games} games, {redraws} decisions with the hidden cards dealt again ({changedDeals} really changed), {openers} other face-down cards; {failed} inputs changed");
        return failed == 0 ? 0 : 1;
    }
}

/// <summary>What a player cannot see, dealt again.</summary>
public static class HiddenCards
{
    /// <summary>A copy of the game in which everything `viewer` cannot know is dealt again: the order of both decks; the opponent's hand but for the cards already shown, against the deck; River's hand while it is
    /// set aside in a stance (RiverStanceCards; the shown cards are in the effect BK); the human hand and deck that Dragon Midori keeps in the effects HH and HD (shown: HK); and a face-down card, which may be
    /// any card of the hand.</summary>
    public static YRulesGame Redraw(YRulesGame g, int viewer, Random rng, out bool changed)
    {
        var c = g.Clone(); c.undoStates.Clear(); Shuffle(c.players[viewer].Deck, rng);
        var p = c.players[1 - viewer]; string before = Text(p);
        bool stance = p.effects.Contains("FS") || p.effects.Contains("HS"); var zone = stance ? p.RiverStanceCards : p.Hand;
        var shown = stance ? Pairs(p.effects.FirstOrDefault(e => e.StartsWith("BK")), 2) : p.revealedHandCards.Select(x => x.RankSuit()).ToList();
        var slots = Enumerable.Range(0, zone.Count).Where(i => !zone[i].data.rank.IsRiverStanceCard() && !shown.Contains(zone[i].RankSuit())).ToList();
        var pool = slots.Select(i => zone[i]).Concat(p.Deck).ToList(); Shuffle(pool, rng); int k = 0;
        foreach (int i in slots) zone[i] = pool[k++];
        for (int i = 0; i < p.Deck.Count; i++) p.Deck[i] = pool[k++];
        if (g.IsOppTableFaceDown() && p.Table.Count == 1 && p.Hand.Count > 0) { int i = rng.Next(p.Hand.Count + 1); if (i < p.Hand.Count) (p.Table[0], p.Hand[i]) = (p.Hand[i], p.Table[0]); }
        int hh = p.effects.FindIndex(e => e.StartsWith("HH")), hd = p.effects.FindIndex(e => e.StartsWith("HD"));
        if (hh >= 0 && hd >= 0)
        {
            var known = Pairs(p.effects.FirstOrDefault(e => e.StartsWith("HK")), 2); var hand = Pairs(p.effects[hh], 2); var all = hand.Where(x => !known.Contains(x)).ToList(); int n = all.Count;
            all.AddRange(Pairs(p.effects[hd], 2)); Shuffle(all, rng);
            p.effects[hh] = "HH" + string.Concat(hand.Where(known.Contains).Concat(all.Take(n))); p.effects[hd] = "HD" + string.Concat(all.Skip(n));
        }
        changed = Text(p) != before; return c;
    }

    static string Text(YPlayer p) => string.Concat(new[] { p.Hand, p.Deck, p.Table, p.RiverStanceCards }.Select(z => YPlayer.GetZoneString(z) + "|")) + string.Join("|", p.effects);
    static List<string> Pairs(string s, int from) { var o = new List<string>(); for (int i = from; s != null && i + 1 < s.Length; i += 2) o.Add(s.Substring(i, 2)); return o; }
    static void Shuffle<T>(IList<T> l, Random rng) { for (int i = l.Count - 1; i > 0; i--) { int j = rng.Next(i + 1); (l[i], l[j]) = (l[j], l[i]); } }
}
