namespace Yomi.Headless;

/// <summary>Which characters and gems a game has: a function of its seed and the options (moved from Program.cs 2026-12-29, unchanged, as the hub deals its own games with the compact engine).</summary>
public static class Deal
{
    public static MatchSetup SetupWith(int seed, IReadOnlyDictionary<string, string> opts) => ForceChar(SetupDealt(seed, opts), seed, opts);

    // YOMI_FORCE_CHAR=Gwen (specialist experiments): one seat plays that character. Against the built-in AI it is the
    // other seat (the net's); otherwise the seat alternates with the seed. The opponent's character is dealt as usual.
    static MatchSetup ForceChar(MatchSetup s, int seed, IReadOnlyDictionary<string, string> opts)
    {
        var fc = Environment.GetEnvironmentVariable("YOMI_FORCE_CHAR");
        var fo = Environment.GetEnvironmentVariable("YOMI_FORCE_OPP_CHAR");   // matchup specialists (2026-12-18): the other seat plays this character
        if (string.IsNullOrEmpty(fc)) return s;
        var c = Enum.Parse<YCharacter>(fc, true);
        bool b0 = opts.GetValueOrDefault("agent0", "") == "builtin", b1 = opts.GetValueOrDefault("agent1", "") == "builtin";
        int seat = b0 != b1 ? (b0 ? 1 : 0) : (seed & 1);
        s = seat == 0 ? s with { C0 = c } : s with { C1 = c };
        if (!string.IsNullOrEmpty(fo))
        {
            var o = Enum.Parse<YCharacter>(fo, true);
            s = seat == 0 ? s with { C1 = o } : s with { C0 = o };
        }
        return s;
    }

    static MatchSetup SetupDealt(int seed, IReadOnlyDictionary<string, string> opts)
    {
        // Unspecified characters/gems are picked from a seed-derived RNG so runs are reproducible.
        // (Seeds are hashed first: System.Random's first outputs are correlated for consecutive seeds.)
        ulong h = (ulong)seed * 0x9E3779B97F4A7C15UL; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9UL; h ^= h >> 29;
        var rng = new Random((int)(h & 0x7FFFFFFF));
        var chars = YRulesGame.validCharactersForRandomSelect;
        var gems = YRulesGame.validGemsForRandomSelect;
        AIDifficulty A(string k) => Enum.Parse<AIDifficulty>(opts.GetValueOrDefault(k, "Hard"), true);
        if (opts.GetValueOrDefault("schedule", "random") == "balanced")
        {
            // Balanced schedule: game i = seed - base walks every (c0, c1, g0, g1) combination exactly once per
            // C^2 * G^2 games, so character pairs, both seat orders and gems are equally represented. Within a
            // cycle, each block of C^2 games covers every ordered character pair once, and gems advance by a
            // stride coprime to G^2 so a partial cycle still spreads gems evenly.
            var (c0, g0, c1, g1) = Balanced(seed - int.Parse(opts.GetValueOrDefault("schedule-base", "1")), chars, gems);
            YCharacter Cf(string k, YCharacter d) => opts.TryGetValue(k, out var v) ? Enum.Parse<YCharacter>(v, true) : d;
            YGemColor Gf(string k, YGemColor d) => opts.TryGetValue(k, out var v) ? Enum.Parse<YGemColor>(v, true) : d;
            return new MatchSetup(Cf("c0", c0), Gf("g0", g0), Cf("c1", c1), Gf("g1", g1), A("ai0"), A("ai1"), seed);
        }
        YCharacter C(string k) => opts.TryGetValue(k, out var v) ? Enum.Parse<YCharacter>(v, true) : chars[rng.Next(chars.Count)];
        YGemColor G(string k) => opts.TryGetValue(k, out var v) ? Enum.Parse<YGemColor>(v, true) : gems[rng.Next(gems.Count)];
        return new MatchSetup(C("c0"), G("g0"), C("c1"), G("g1"), A("ai0"), A("ai1"), seed);
    }

    static (YCharacter c0, YGemColor g0, YCharacter c1, YGemColor g1) Balanced(int i, IList<YCharacter> chars, IList<YGemColor> gems)
    {
        int C = chars.Count, G = gems.Count, CC = C * C, GG = G * G;
        int k = ((i % (CC * GG)) + CC * GG) % (CC * GG);
        int p = k % CC, r = k / CC;
        int m = CC + 1;
        while (Gcd(m, GG) != 1) m++;
        int gi = (int)(((long)r * m + p) % GG);
        return (chars[p % C], gems[gi % G], chars[p / C], gems[gi / G]);
        static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);
    }
}
