namespace Yomi.Headless;

/// <summary>
/// What one player may know: their own hand, both players' public zones, counts of hidden zones,
/// and the opponent cards this player has seen (opponent.revealedHandCards).
/// Hidden from the viewer: the opponent's hand (except revealed cards), both deck orders, the opponent's
/// face-down table card(s) while IsOppTableFaceDown, the opponent's face-down Shenanigans cards, and
/// every "AI*" effect (the built-in AI's private plans, e.g. "AIO" = planned opener).
/// Conservative: while the opponent's table is face down their combat effects are hidden too.
/// </summary>
public static class Observation
{
    public static Dictionary<string, object> For(YRulesGame g, int me)
    {
        var d = Actions.Legal(g);
        bool oppTableHidden = g.IsOppTableFaceDown();
        return new Dictionary<string, object>
        {
            ["me"] = me,
            ["turn"] = g.turnNumber,
            ["activePlayer"] = g.activePlayerIdx,
            ["phase"] = g.phaseStack.Count > 0 ? g.phaseStack[^1].Id() : "",
            ["phaseStack"] = g.phaseStack.Select(p => p.Id()).ToList(),
            ["toMove"] = d?.Actor ?? -1,
            ["gameOver"] = d == null,
            ["winner"] = d == null ? g.GetWinnerPlayerIdx() : -1,
            ["gemStorm"] = new Dictionary<string, object>
            {
                ["turns"] = g.gemStormActiveTurns, ["player"] = g.gemStormActivePlayerIdx, ["color"] = g.gemStormActiveColor.ToString(),
            },
            ["comboContinuer"] = g.comboContinuer,
            ["comboHits"] = g.comboHits.Count,
            ["self"] = PlayerView(g.players[me], full: true, tableHidden: false),
            ["opp"] = PlayerView(g.players[1 - me], full: false, tableHidden: oppTableHidden),
            ["legal"] = d != null && d.Actor == me ? d.Moves : new List<string>(),
        };
    }

    static Dictionary<string, object> PlayerView(YPlayer p, bool full, bool tableHidden)
    {
        var v = new Dictionary<string, object>
        {
            ["character"] = p.character.ToString(),
            ["gem"] = p.gemColor.ToString(),
            ["life"] = p.life,
            ["meter"] = p.superMeter,
            ["edge"] = p.hasTheEdgeForCombats,
            ["knockedDown"] = p.isKnockedDown,
            ["usedGemStorm"] = p.usedGemStorm,
            ["reshuffles"] = p.reshuffledDeckTimes,
            ["effects"] = p.effects.Where(e => !e.StartsWith("AI")).Select(e => full && !e.StartsWith("HD") ? e : FullEncoder.Tag(e)).ToList(),   // Dragon Midori's kept hand (HH) and deck in its order (HD)
            ["handCount"] = p.Hand.Count,
            ["deckCount"] = p.Deck.Count,
            ["discard"] = Cards(p.Discard),
            ["ongoing"] = Cards(p.Ongoing),
            ["destroyed"] = Cards(p.DestroyedCards),
            ["items"] = Cards(p.ItemCards),
            ["riverStance"] = Cards(full ? p.RiverStanceCards : StanceSeen(p)),
        };
        if (full)
        {
            v["hand"] = Cards(p.Hand);
            v["table"] = Cards(p.Table);
            v["shenanigans"] = Cards(p.ShenanigansCards);
            v["combatEffects"] = p.combatEffects.ToList();
            v["knownToOpp"] = Cards(p.revealedHandCards);
        }
        else
        {
            v["knownHand"] = Cards(p.revealedHandCards);
            v["tableCount"] = p.Table.Count;
            v["table"] = tableHidden ? new List<string>() : Cards(p.Table);
            v["shenanigansCount"] = p.ShenanigansCards.Count;
            v["combatEffects"] = tableHidden ? new List<string>() : p.combatEffects.ToList();
        }
        return v;
    }

    /// <summary>What the opponent may see of River's stance zone: the stance cards and the hand cards shown before the stance (the effect BK), not the rest of the hand set aside there.</summary>
    static IEnumerable<CardInstance> StanceSeen(YPlayer p)
    {
        string shown = p.effects.FirstOrDefault(e => e.StartsWith("BK")) ?? "BK"; var known = Enumerable.Range(1, shown.Length / 2 - 1).Select(i => shown.Substring(2 * i, 2)).ToHashSet();
        return p.RiverStanceCards.Where(c => c.data.rank.IsRiverStanceCard() || known.Contains(c.RankSuit())).OrderBy(c => c.RankSuit(), StringComparer.Ordinal);
    }

    /// <summary>Card as "RankSuit:Owner-Rank", e.g. "A1:Grave-Normal_A". RankSuit is what moves refer to.</summary>
    public static List<string> Cards(IEnumerable<CardInstance> cards) =>
        cards.Select(c => $"{c.RankSuit()}:{c.data}").ToList();
}
