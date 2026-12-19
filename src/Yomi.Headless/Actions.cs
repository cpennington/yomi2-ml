namespace Yomi.Headless;

/// <summary>
/// Legal-action enumeration. Every decision point is the top phase of the stack; its legal moves are
/// the union of: playable cards (GetLegalFor), target cards (GetTargetCardsFor) and buttons (GetChoices).
/// Card moves are "&lt;play|click&gt; &lt;RankSuit&gt;" with the verb from the phase's AIMoveCommand.
/// Under Mistress Command the controlling opponent submits the target player's moves with an "opp_" prefix.
/// The main-phase lists (GetMainPhaseLegalFor*) are only UI previews of what a sub-phase will allow
/// (c_exchange / c_ability / c_powerup open that sub-phase), so they are not actions.
/// </summary>
public static class Actions
{
    public sealed record Decision(int Actor, int Target, string Phase, List<string> Moves);

    // Choices the client only uses to lay out buttons; the rules ignore them as moves.
    static readonly HashSet<string> UiOnlyChoices = ["c_opendiscard", "c_done_item"];

    public static Decision Legal(YRulesGame g)
    {
        if (g.phaseStack.Count == 0 || g.IsInPhase(YPhase_GameOver.Id_())) return null;
        int target = g.GetPlayerIndexToMove();
        if (target < 0) return null;
        bool mc = g.IsControlledByOpponentMistressCommand(target);
        int actor = mc ? 1 - target : target;
        string prefix = mc ? "opp_" : "";
        var phase = g.phaseStack[^1];
        string verb = phase.AIMoveCommand(g);

        var moves = new List<string>();
        var seen = new HashSet<string>();
        void Add(string m) { if (seen.Add(m)) moves.Add(m); }

        foreach (var c in phase.GetLegalFor(g, target)) Add($"{prefix}{verb} {c.RankSuit()}");
        // Target cards (fetch/select from discard, deck, etc.) are always clicked; some phases
        // (Growth Surge, Healing Touch fetch) keep the default "play" AIMoveCommand but only accept clicks.
        // amount 0 marks a target already chosen (e.g. Future Sight, Bare Your Soul).
        foreach (var c in phase.GetTargetCardsFor(g, target))
            if (c.amount > 0) Add($"{prefix}click {c.card.RankSuit()}");
        foreach (var ch in phase.GetChoices(g, target))
            if (!UiOnlyChoices.Contains(ch)) Add(ch.StartsWith("opp_") ? ch : prefix + ch);
        // Openers are chosen by both players; a Mistress Command controller can also commit its own opener.
        if (mc && phase.IsOpenerPhase())
            foreach (var c in phase.GetLegalFor(g, actor)) Add($"{verb} {c.RankSuit()}");
        return new Decision(actor, target, phase.Id(), moves);
    }
}
