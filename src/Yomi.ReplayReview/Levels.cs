using Yomi.Headless;

namespace Yomi.ReplayReview;

/// <summary>One yomi level of a combat: the player's best card when the opponent plays Beats, and the opponent's best kind of card against the player's card one level down.</summary>
sealed record Level(int N, string Move, string Beats, string Answer);

/// <summary>The yomi levels of one combat. Played and Answered are the levels of what the two players chose (null: none of them); Net is how often the net plays each level here,
/// ByMove the level of each of the player's cards.</summary>
sealed record Levels(List<Level> Ladder, int? Played, int? Answered, string AnswerKind, Dictionary<int, double> Net, Dictionary<string, int> ByMove);

partial class Review
{
    const int LevelRepeats = 32, Top = 3; const double Held = 0.25, Fits = 0.5;
    /// <summary>Other redraws, to see how well the labels repeat (--seed).</summary>
    internal static int LevelSeed;
    static readonly string[] Kinds = { "attack", "reversal", "throw", "dodge", "block" };

    /// <summary>
    /// Level 0 is the card that does best with no read, against every kind of card the opponent may hold, each as likely as they are to hold it. Level 1 is the best card against the opponent's level 0,
    /// level 2 the best against their level 1, up to 3. The table behind it scores each of the player's cards against each kind of answer by playing this combat out (hidden cards redrawn, the net in
    /// the combo and defence that follow). A card belongs to the level at which it does relatively best, if it gets at
    /// least halfway there from the average card to the best one.
    /// </summary>
    Levels LevelsOf(YRulesGame root, int me, List<(string Move, double Prob)> odds, string chosen, string answer)
    {
        int n = odds.Count, k = Kinds.Length; if (n < 2) return null;
        var v = new double[n, k, LevelRepeats];
        Spread(root, n * k * LevelRepeats, (mine, cell) =>
        {
            int r = cell / (n * k), i = cell % n, j = cell / n % k;
            try { v[i, j, r] = One(mine, me, odds[i].Move, true, false, r + LevelSeed, out _, Kinds[j], 1); } catch { v[i, j, r] = double.NaN; }
        });
        var held = new double[k]; var t = new double[n, k];
        for (int j = 0; j < k; j++)
        {
            var full = Enumerable.Range(0, LevelRepeats).Where(r => Enumerable.Range(0, n).All(i => !double.IsNaN(v[i, j, r]))).ToArray(); held[j] = full.Length / (double)LevelRepeats;
            for (int i = 0; i < n; i++) t[i, j] = full.Length > 0 ? full.Average(r => v[i, j, r]) : 0;
        }
        var open = Enumerable.Range(0, k).Where(j => held[j] >= Held).ToArray(); if (open.Length < 2) return null;
        double w = open.Sum(j => held[j]);
        var plain = Enumerable.Range(0, n).Select(i => open.Sum(j => held[j] * t[i, j]) / w).ToArray();   // no read
        var theirs = open.Select(j => Enumerable.Range(0, n).Average(i => t[i, j])).ToArray();               // the opponent's side of it: low is good for them
        int Best(Func<int, double> f) => Enumerable.Range(0, n).MaxBy(f);
        var mineAt = new int[Top + 1]; var theirsAt = new int[Top + 1];
        mineAt[0] = Best(i => plain[i]); theirsAt[0] = open[Array.IndexOf(theirs, theirs.Min())];
        for (int l = 1; l <= Top; l++) { int o = theirsAt[l - 1], p = mineAt[l - 1]; mineAt[l] = Best(i => t[i, o]); theirsAt[l] = open.MinBy(j => t[p, j]); }
        // how far a card gets from the average card (0) to the best one (1) of a level; the level is the one it does relatively best at, the lowest of equals
        static double Share(double x, double mean, double best) => Math.Abs(best - mean) < 1 ? 0 : (x - mean) / (best - mean);
        static int? Pick(IEnumerable<double> shares)
        {
            int at = -1, l = 0; double top = 0; foreach (double x in shares) { if (x >= Fits && x > top + 0.05) (at, top) = (l, x); l++; }
            return at >= 0 ? at : null;
        }
        int? Mine(int i) => Pick(Enumerable.Range(0, Top + 1).Select(l =>
        {
            Func<int, double> f = l == 0 ? x => plain[x] : x => t[x, theirsAt[l - 1]]; return Share(f(i), Enumerable.Range(0, n).Average(f), f(mineAt[l]));
        }));
        int? Theirs(int j) => !open.Contains(j) ? null : Pick(Enumerable.Range(0, Top + 1).Select(l =>
        {
            Func<int, double> f = l == 0 ? x => theirs[Array.IndexOf(open, x)] : x => t[mineAt[l - 1], x]; return Share(f(j), open.Average(f), f(theirsAt[l]));
        }));
        var by = new Dictionary<string, int>(); var net = new Dictionary<int, double>();
        for (int i = 0; i < n; i++) if (Mine(i) is int l) { by[odds[i].Move] = l; net[l] = Math.Round(net.GetValueOrDefault(l) + odds[i].Prob, 3); }
        int at = odds.FindIndex(x => bot.Encoder.ActionOf(x.Move) == bot.Encoder.ActionOf(chosen)), a = Array.IndexOf(Kinds, answer);
        var ladder = Enumerable.Range(0, Top + 1).Select(l => new Level(l, odds[mineAt[l]].Move, l > 0 ? Kinds[theirsAt[l - 1]] : null, Kinds[theirsAt[l]])).ToList();
        return new Levels(ladder, at >= 0 ? Mine(at) : null, a >= 0 ? Theirs(a) : null, answer, net, by);
    }
}
