// Stand-in for the game's Assembly-CSharp in the Mac loader test: no game code.
using System.Runtime.CompilerServices;

public class YRulesGame
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public string AIMove(int player) => "built-in";
    [MethodImpl(MethodImplOptions.NoInlining)]
    public int MaxLife() => 100;
    /// <summary>Called by host.c after the patches: 1 if both are in effect.</summary>
    public static int Check()
    {
        var g = new YRulesGame();
        return g.AIMove(1) == "network" && g.MaxLife() == 80 ? 1 : 0;
    }
}
