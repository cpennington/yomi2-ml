using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.CompilerServices;
using Yomi.NetBot;

namespace Yomi.DropIn;

/// <summary>
/// Started by the drop-in winhttp.dll (native/dropin/loader.c) once the game's Mono runtime has loaded
/// Assembly-CSharp: loads the embedded network, applies the patches in BotHost, and logs to YomiBot.log next to
/// Yomi2.exe. Optional settings in YomiBot.ini next to Yomi2.exe (name = value lines, same names as the BepInEx config):
/// Enabled, ReplaceLevel, UnfairLifeBonus, AllowCareer, Temperature, LogMoves, Planner, PlannerSeconds, PlannerThreads.
/// </summary>
public static class Entry
{
    static string logPath;
    static readonly object logGate = new();
    static bool started;

    public static void Init()
    {
        if (started) return;
        started = true;
        string root = ".";
        try
        {
            // The Mac loader (native/dropin/mac) says where its files are; on Windows it is the game's folder.
            root = Environment.GetEnvironmentVariable("YOMIBOT_DIR") is { Length: > 0 } dir ? dir : Path.GetDirectoryName(Process.GetCurrentProcess().MainModule.FileName);
            logPath = Path.Combine(root, "YomiBot.log");   // started fresh by the loader at each launch
        }
        catch { }
        try
        {
            var me = typeof(Entry).Assembly;
            Log("info", $"YomiBot {me.GetName().Version} starting in {root}");
            AppDomain.CurrentDomain.AssemblyResolve += Resolve;
            BotHost.Info = m => Log("info", m); BotHost.Warn = m => Log("warn", m); BotHost.Error = m => Log("error", m);
            ReadSettings(Path.Combine(root, "YomiBot.ini"));
            Log("info", $"settings: Enabled={BotHost.Enabled} ReplaceLevel={BotHost.ReplaceLevel} UnfairLifeBonus={BotHost.UnfairLifeBonus} " +
                        $"AllowCareer={BotHost.AllowCareer} Temperature={BotHost.Temperature} LogMoves={BotHost.LogMoves} " +
                        (BotHost.Planner is { } p ? $"Planner=true ({p.Seconds} s, {p.Threads} threads)" : "Planner=false"));
            var bot = new NetBot.NetBot(name => me.GetManifestResourceStream("bot/" + name) ?? throw new FileNotFoundException("embedded " + name));
            Log("info", "network: " + bot.Summary);
#if SELFTEST
            SelfTest.Run(bot, m => Log("info", m));
#endif
            BotHost.Bot = bot;
            Patch();
            Log("info", "patched; the network plays the CPU seat in offline single matches at " + BotHost.ReplaceLevel);
        }
        catch (Exception e)
        {
            BotHost.Bot = null;
            Log("error", "not started, the game's own AI plays: " + e);
        }
    }

    // Its own method: Harmony's types are resolved from the embedded copies only after AssemblyResolve is hooked.
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Patch() => BotHost.Patch("local.yomi2.dropin");

    static Assembly Resolve(object sender, ResolveEventArgs args)
    {
        string name = new AssemblyName(args.Name).Name;
        foreach (var a in AppDomain.CurrentDomain.GetAssemblies())
            if (a.GetName().Name == name) return a;
        using var s = typeof(Entry).Assembly.GetManifestResourceStream("lib/" + name + ".dll");
        if (s == null)
        {
            // Harmony and MonoMod (netstandard2.0 builds) reference the System.Reflection.Emit* facades, which Unity's
            // Managed folder does not ship; the types themselves are in the game's mscorlib.
            if (name.StartsWith("System.Reflection.Emit"))
            {
                Log("info", $"{name} -> mscorlib");
                return typeof(object).Assembly;
            }
            return null;   // not ours (the game probes for optional assemblies too); the normal lookup goes on
        }
        var bytes = new byte[s.Length];
        int off = 0; while (off < bytes.Length) { int n = s.Read(bytes, off, bytes.Length - off); if (n <= 0) break; off += n; }
        Log("info", "loading embedded " + name);
        return Assembly.Load(bytes);
    }

    static void ReadSettings(string path)
    {
        if (!File.Exists(path)) return;
        bool plan = false; double seconds = 4; int threads = 0;
        foreach (var raw in File.ReadAllLines(path))
        {
            string line = raw.Trim();
            if (line.Length == 0 || line[0] == '#' || line[0] == ';' || line[0] == '[') continue;
            int eq = line.IndexOf('=');
            if (eq < 0) continue;
            string k = line.Substring(0, eq).Trim(), v = line.Substring(eq + 1).Trim();
            bool B() => v.Equals("true", StringComparison.OrdinalIgnoreCase) || v == "1";
            switch (k.ToLowerInvariant())
            {
                case "enabled": BotHost.Enabled = B(); break;
                case "replacelevel": BotHost.ReplaceLevel = v; break;
                case "unfairlifebonus": BotHost.UnfairLifeBonus = B(); break;
                case "allowcareer": BotHost.AllowCareer = B(); break;
                case "temperature": BotHost.Temperature = float.Parse(v, CultureInfo.InvariantCulture); break;
                case "logmoves": BotHost.LogMoves = B(); break;
                case "planner": plan = B(); break;
                case "plannerseconds": seconds = double.Parse(v, CultureInfo.InvariantCulture); break;
                case "plannerthreads": threads = int.Parse(v, CultureInfo.InvariantCulture); break;
                default: Log("warn", $"YomiBot.ini: unknown setting {k}"); break;
            }
        }
        BotHost.SetPlanner(plan, seconds, threads);
    }

    static void Log(string level, string msg)
    {
        if (logPath == null) return;
        try { lock (logGate) File.AppendAllText(logPath, $"{DateTime.Now:HH:mm:ss.fff} [{level}] {msg}\n"); } catch (Exception e) { try { Console.Error.WriteLine($"YomiBot: {msg} (no log: {e.GetType().Name} {e.Message})"); } catch { } }
    }
}
