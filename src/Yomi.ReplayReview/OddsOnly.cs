// The net's odds at every choice of both players of a recorded game, without play-outs (Program.cs --odds): one JSON line a choice. python/human_odds.py reads them.
using System.Text.Json;
using Yomi.Headless;

namespace Yomi.ReplayReview;

static class OddsOnly
{
    /// <summary>The kinds of python/card_habits.py, by Cale's speed terms (higher is faster): slow below 7, fast 7 to 10, reversal above 10.</summary>
    static string Fine(CardData d) => d == null ? "other" : d.type switch
    {
        CardType.Attack => d.speed > 10 ? "reversal attack" : d.speed >= 7 ? "fast attack" : "slow attack",
        CardType.Throw => d.speed >= 7 ? "fast throw" : "slow throw",
        CardType.Dodge => "dodge", CardType.LowBlock => "low block", CardType.HighBlock => "high block", CardType.FullBlock => "full block", _ => "ability",
    };

    public static int Write(TextWriter o, string game, string[] names, List<Made> moves, NetBot.NetBot bot, bool unknownGem)
    {
        int n = 0;
        for (int player = 0; player < 2; player++)
            foreach (var (m, _, answer) in Review.Choices(moves, player))
            {
                var g = m.Before; var d = Actions.Legal(g);
                if (d == null || d.Actor != player || d.Target != player || d.Moves.Count < 2) continue;
                var odds = bot.Odds(g, d); int act = bot.Encoder.ActionOf(m.Move), at = odds.FindIndex(x => bot.Encoder.ActionOf(x.Move) == act);
                if (odds.Count < 2 || at < 0) continue;
                bool combat = MainAgent.Opener(d.Phase); var me = g.players[player]; var opp = g.players[1 - player];
                string Kind(string move)
                {
                    int sp = move.IndexOf(' '); if (!combat || sp < 0) return move.Split(' ')[0];
                    return Fine(me.Hand.Concat(me.Table).Concat(me.Discard).FirstOrDefault(x => x.RankSuit() == move[(sp + 1)..])?.data);
                }
                o.WriteLine(JsonSerializer.Serialize(new
                {
                    game, player, name = names[player], step = m.Step - 1, turn = g.turnNumber, phase = d.Phase, combat, second = d.Phase == OpenerSearch.SecondOpener, unknownGem, at,
                    character = me.character.ToString(), opponent = opp.character.ToString(), active = g.activePlayerIdx == player,
                    life = me.life, oppLife = opp.life, hand = me.Hand.Count, oppHand = opp.Hand.Count, super = me.superMeter, answer,
                    options = odds.Select(x => new object[] { x.Move, Kind(x.Move), Math.Round(x.Prob, 5) }),
                })); n++;
            }
        return n;
    }
}
