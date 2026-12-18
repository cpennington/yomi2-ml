// Spare game objects for the AI's lookahead copies. With the source engine (RULES_SRC) a rented copy is a reused
// object refilled by YRulesGame.CopyAsNewFrom, which leaves it as a new copy would be; with the game's DLL it is a new
// copy. Each thread has its own pool. Nested lookahead is safe: a rented object is out of the pool until returned,
// and one that is never returned only costs a new object later.
using System;
using System.Collections.Generic;

namespace Yomi.Headless.FastAI;

internal static class GamePool
{
    [ThreadStatic] static Stack<YRulesGame> free;

    /// <summary>Same as new YRulesGame(game, false, doUpdateCachedLegalCards, isHypothetical).</summary>
    public static YRulesGame Rent(YRulesGame game, bool doUpdateCachedLegalCards, bool isHypothetical)
    {
#if RULES_SRC
        free ??= new Stack<YRulesGame>();
        if (free.Count > 0)
        {
            var g = free.Pop();
            g.CopyAsNewFrom(game, doUpdateCachedLegalCards, isHypothetical);
            return g;
        }
#endif
        return new YRulesGame(game, includingPreviousComboGameStates: false, doUpdateCachedLegalCards, isHypothetical);
    }

    /// <summary>Gives back a rented copy that nothing uses any more.</summary>
    public static void Return(YRulesGame g)
    {
#if RULES_SRC
        free ??= new Stack<YRulesGame>();
        if (g != null && free.Count < 64) free.Push(g);
#endif
    }
}
