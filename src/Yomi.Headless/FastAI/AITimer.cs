namespace Yomi.Headless.FastAI;

/// <summary>A stopwatch for the AI's profile (aicheck) that does nothing unless <see cref="On"/> is set, so the
/// hot loops don't pay for timestamps in training.</summary>
public sealed class AITimer
{
    public static bool On;
    /// <summary>Build the AI's display description (lastAIDesc) for the game client; nothing reads it in headless play.</summary>
    public static bool Desc = System.Environment.GetEnvironmentVariable("YOMI_CLIENT_OUTPUT") != null;
    readonly System.Diagnostics.Stopwatch sw = new();
    public void Start() { if (On) sw.Start(); }
    public void Stop() { if (On) sw.Stop(); }
    public System.TimeSpan Elapsed => sw.Elapsed;
}
