#if NO_FASTAI
namespace Yomi.Headless.FastAI;

// Built when the AI port (OpenerAI.cs, ComboAI.cs, ComboMoveAI.cs) isn't there: setup_game.py rebuilds it from the
// user's own decompile only for a game build the patches were made for. Without it the built-in agent is the DLL's
// own AI (the same moves, slower), and aicheck / aiprof, which compare or time the port, say what's missing.

public static class OpenerAI
{
    public static string AIMoveOnCopy(YRulesGame g, int p) => Match.AIMove(g, p);
    public static string AIMove(YRulesGame g, int p) => g.AIMove(p);   // on the game itself, like the port: its random numbers move on
}

public static class AICheck
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup) => NoPort.Missing("aicheck");
}

public static class AIProf
{
    public static int Run(IReadOnlyDictionary<string, string> opts, Func<int, MatchSetup> setup) => NoPort.Missing("aiprof");
}

static class NoPort
{
    public static int Missing(string cmd)
    {
        Console.Error.WriteLine($"{cmd} needs the AI port, which this build doesn't have: run python python/setup_game.py "
                                + "(it is rebuilt only for a game version the patches support).");
        return 1;
    }
}
#endif
