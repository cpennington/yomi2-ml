using System.Text.Json;

namespace Yomi.Headless;

/// <summary>
/// vocab: play a balanced batch (random and built-in agents, interleaved) and count every phase id, effect,
/// combat effect, card type, card rank character and move template seen, as the vocabulary for full-game
/// features and the action space. Writes data/full/vocab.json.
///
///   vocab --games 3000 [--out data/full/vocab.json]
/// </summary>
public static class Vocab
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup, string repoRoot)
    {
        int games = int.Parse(opts.GetValueOrDefault("games", "3000"));
        string outPath = opts.GetValueOrDefault("out", Path.Combine(repoRoot, "data", "full", "vocab.json"));
        var phases = new Dictionary<string, long>(); var effects = new Dictionary<string, long>();
        var combat = new Dictionary<string, long>(); var cardTypes = new Dictionary<string, long>();
        var ranks = new Dictionary<string, long>(); var moves = new Dictionary<string, long>();
        var rankType = new Dictionary<string, Dictionary<string, long>>();
        long decisions = 0; int maxLegal = 0;
        void Inc(Dictionary<string, long> d, string k) => d[k] = d.GetValueOrDefault(k) + 1;
        string Template(string m)
        {
            // "play E0" -> "play E", "opp_click 10" -> "opp_click 1", "c_done" -> "c_done"
            int sp = m.IndexOf(' ');
            return sp < 0 ? m : m[..(sp + 2)];
        }
        var agentNames = new[] { "random", "builtin" };
        var rngs = new Dictionary<int, Random>();
        var live = new List<(YRulesGame g, Random rng, IAgent[] ag, int moves)>();
        int next = 0;
        while (next < games || live.Count > 0)
        {
            while (live.Count < 64 && next < games)
            {
                var s = setup(1 + next);
                var ag = new[] { Batch.AgentFor(agentNames[next % 2]), Batch.AgentFor(agentNames[(next / 2) % 2]) };
                live.Add((Match.Create(s), new Random(s.Seed ^ 0x5EED), ag, 0));
                next++;
            }
            for (int i = 0; i < live.Count; i++)
            {
                var (g, rng, ag, mv) = live[i];
                Actions.Decision d = null;
                try { d = Actions.Legal(g); } catch { }
                if (d == null || d.Moves.Count == 0 || mv > 20000) { live[i] = (null, null, null, -1); continue; }
                decisions++;
                maxLegal = Math.Max(maxLegal, d.Moves.Count);
                foreach (var p in g.phaseStack) Inc(phases, p.Id());
                foreach (var pl in g.players)
                {
                    foreach (var e in pl.effects) if (!e.StartsWith("AI")) Inc(effects, e);
                    foreach (var e in pl.combatEffects) Inc(combat, e);
                    foreach (var c in pl.Hand.Concat(pl.Discard).Concat(pl.Table).Concat(pl.Ongoing).Concat(pl.ItemCards))
                    {
                        string data = c.data.ToString();
                        string type = data[(data.IndexOf('-') + 1)..];
                        Inc(cardTypes, type);
                        string rk = c.RankSuit()[..1];
                        Inc(ranks, rk);
                        if (!rankType.TryGetValue(rk, out var rt)) rankType[rk] = rt = new();
                        Inc(rt, type);
                    }
                }
                foreach (var m in d.Moves) Inc(moves, Template(m));
                string mm;
                try
                {
                    mm = ag[d.Actor].Choose(g, d, rng);
                    if (!Batch.IsLegal(d, mm)) mm = d.Moves.Contains("c_done") ? "c_done" : d.Moves[rng.Next(d.Moves.Count)];
                    g.HandleMove(mm, d.Actor, false, out _);
                    live[i] = (g, rng, ag, mv + 1);
                }
                catch { live[i] = (null, null, null, -1); }
            }
            live.RemoveAll(x => x.moves < 0);
        }
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
        static Dictionary<string, long> Sorted(Dictionary<string, long> d) => d.OrderByDescending(kv => kv.Value).ToDictionary(kv => kv.Key, kv => kv.Value);
        var doc = new Dictionary<string, object>
        {
            ["games"] = games, ["decisions"] = decisions, ["max_legal"] = maxLegal,
            ["characters"] = YRulesGame.validCharactersForRandomSelect.Select(c => c.ToString()).ToList(),
            ["gems"] = YRulesGame.validGemsForRandomSelect.Select(c => c.ToString()).ToList(),
            ["phases"] = Sorted(phases), ["effects"] = Sorted(effects), ["combat_effects"] = Sorted(combat),
            ["card_types"] = Sorted(cardTypes), ["ranks"] = Sorted(ranks), ["move_templates"] = Sorted(moves),
            ["rank_types"] = rankType.ToDictionary(kv => kv.Key, kv => Sorted(kv.Value)),
        };
        File.WriteAllText(outPath, JsonSerializer.Serialize(doc, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"{games} games, {decisions:N0} decisions, max {maxLegal} legal moves; {phases.Count} phases, {effects.Count} effects, " +
                          $"{combat.Count} combat effects, {cardTypes.Count} card types, {ranks.Count} ranks, {moves.Count} move templates -> {outPath}");
        return 0;
    }
}
