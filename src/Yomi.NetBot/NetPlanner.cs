using System;
using System.Diagnostics;
using System.Threading;
using Yomi.Headless;

namespace Yomi.NetBot;

/// <summary>
/// The bot's planner mode (2026-12-23, Cale; off by default): at a choice between combats (what to draw, discard, power up or trigger; not the combat cards, not combos) every legal move is
/// played on in copies of the game through the next two combats, and the network's own move is replaced when another one ends clearly better (by Z standard errors over the repeats). The same
/// planner as in jobs 0409c to 0414a (src/Yomi.Headless/PlanCore.cs). In the copies the cards the bot cannot see are redrawn, and the network itself plays both seats: it does not know how its
/// opponent plays. Headless that gained 5 points against a net from another league and 11 to 17 against one closer to it (docs/results/2026-12-22-main-planner-own-net.md).
/// Works until Repeats copies of every move are played or the time is up; a repeat that is not finished for every move is left out, so all moves are judged on the same redraws.
/// </summary>
public sealed class NetPlanner
{
    public int Combats = 2, Repeats = 16, Threads = DefaultThreads;
    public double Z = 2, Seconds = 4;
    const int MinRepeats = 6, MaxMoves = 400;   // fewer repeats than that decide nothing; a copy that long has no score
    /// <summary>Half the processor's threads, at most 8: the game has to stay smooth while the bot thinks.</summary>
    public static int DefaultThreads => Math.Max(1, Math.Min(8, Environment.ProcessorCount / 2));

    public sealed class Result { public string Move; public int Repeats, Moves, Failed; public bool Changed; public double Ms; public string Error; }

    /// <summary>The move to play instead of the network's pick, or null when this is no choice the planner looks at. g is only read.</summary>
    public Result Plan(NetBot bot, YRulesGame g, NetBot.Pick pick, int seed)
    {
        var d = pick.Decision;
        if (pick.Rescue || d == null || !MainAgent.Plans(d, pick.Move)) return null;
        var clock = Stopwatch.StartNew();
        int n = d.Moves.Count, own = d.Moves.IndexOf(pick.Move), next = -1, steps = 0, failed = 0;
        var v = new double[n, Repeats]; var left = new int[Repeats]; string error = null;
        for (int r = 0; r < Repeats; r++) { left[r] = n; for (int i = 0; i < n; i++) v[i, r] = double.NaN; }
        bool Late() => clock.Elapsed.TotalSeconds > Seconds;
        void Work(YRulesGame root)
        {
            while (!Late())
            {
                int cell = Interlocked.Increment(ref next);   // all moves of a repeat before the next repeat
                if (cell >= n * Repeats) return;
                int r = cell / n, i = cell % n;
                if (i == own || !MainAgent.BackOut(d.Moves[i]))
                    try
                    {
                        if (!Play(bot, root, d, d.Moves[i], pick.Rules.Clone(), unchecked(seed + r * 7919), Late, ref steps, out double x)) return;
                        v[i, r] = x;
                    }
                    catch (Exception e) { Interlocked.Increment(ref failed); error = e.GetType().Name + ": " + e.Message; }
                Interlocked.Decrement(ref left[r]);
            }
        }
        var ts = new Thread[Math.Max(1, Threads) - 1];
        for (int t = 0; t < ts.Length; t++)
        {
            var root = g.Clone();   // one each: nothing is shared but the network
            ts[t] = new Thread(() => Work(root), 16 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal };
        }
        var mine = g.Clone();
        foreach (var t in ts) t.Start();
        Work(mine);
        foreach (var t in ts) t.Join();
        int full = 0;
        for (int r = 0; r < Repeats; r++) if (left[r] == 0) full++;
        var res = new Result { Move = pick.Move, Repeats = full, Moves = steps, Failed = failed, Error = error };
        if (full >= Math.Min(MinRepeats, Repeats))
        {
            var w = new double[n, full];
            for (int r = 0, k = 0; r < Repeats; r++) if (left[r] == 0) { for (int i = 0; i < n; i++) w[i, k] = v[i, r]; k++; }
            res.Move = MainAgent.Pick(d, pick.Move, w, Z);
            res.Changed = res.Move != pick.Move;
        }
        res.Ms = clock.Elapsed.TotalMilliseconds;
        return res;
    }

    /// <summary>One copy: the move, then the network on both seats to the first decision after the next combats. False when the time ran out; x is NaN when the copy has no score.</summary>
    bool Play(NetBot bot, YRulesGame root, Actions.Decision d, string move, NetBot.Rules st, int seed, Func<bool> late, ref int steps, out double x)
    {
        int me = d.Actor, openers = 0;
        x = double.NaN;
        st.Observe(d.Phase, move, me, root.turnNumber);
        var c = MainAgent.Copy(root, me, move, new Random(seed));
        var rng = new Random(unchecked(seed * 31 + 17));
        for (int k = 0; k < MaxMoves; k++)
        {
            if (late()) return false;
            var e = Actions.Legal(c);
            if (e == null) { x = StatePrices.Ledger.Score(c, me, true, 100); return true; }
            if (e.Moves.Count == 0) return true;
            if (openers >= 2 * Combats && !ComboAgent.IsCombo(e)) { x = StatePrices.Ledger.Score(c, me, false); return true; }
            st.Enter(e, c.turnNumber);
            string m = e.Moves[0];
            if (e.Moves.Count > 1)
            {
                var p = bot.Choose(c, e, st, rng);
                if (p.Rescue) return true;   // the built-in AI would finish the turn; not worth a score
                m = p.Move;
            }
            st.Observe(e.Phase, m, e.Actor, c.turnNumber);
            c.HandleMove(m, e.Actor, false, out _);
            Interlocked.Increment(ref steps);
            if (MainAgent.Opener(e.Phase)) openers++;
        }
        return true;
    }
}
