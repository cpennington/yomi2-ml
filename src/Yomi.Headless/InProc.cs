using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace Yomi.Headless;

/// <summary>
/// The hub inside another process (2026-12-27, speed): python/hub.py with YOMI_HUB_INPROC=1 loads this assembly through
/// hostfxr and calls Start with two pipe handles, so the hub's GPU work shares the trainer's CUDA context. There, with
/// YOMI_HUB_STREAM_PRIORITY=top, its kernels can run ahead of the update's instead of waiting for Windows to switch
/// between two processes. The protocol is the same lines as on stdin and stdout. Worker processes are this folder's
/// Yomi.Headless.exe (Exe), since the host process is python.
/// </summary>
public static class InProc
{
    /// <summary>The folder of this assembly (AppContext.BaseDirectory is the host's, or empty, when hosted).</summary>
    public static readonly string Dir = Path.GetDirectoryName(typeof(InProc).Assembly.Location) ?? AppContext.BaseDirectory;

    /// <summary>The executable that runs the hub's workers: this folder's Yomi.Headless.exe, else this process.</summary>
    public static string Exe
    {
        get
        {
            string exe = Path.Combine(Dir, OperatingSystem.IsWindows() ? "Yomi.Headless.exe" : "Yomi.Headless");
            return File.Exists(exe) ? exe : Environment.ProcessPath;
        }
    }

    static Thread thread;

    /// <summary>Starts the hub on its own thread: requests from the pipe handle input, replies to output, repoRoot a
    /// NUL-terminated UTF-16 path. Returns 0 at once; the hub ends on "quit" (no reply) or when input closes. Returns 2
    /// if a hub was started in this process before: the hub's state is static, so there is one per process.</summary>
    [UnmanagedCallersOnly]
    public static int Start(IntPtr input, IntPtr output, IntPtr repoRoot)
    {
        if (thread != null) return 2;
        try
        {
            string root = Marshal.PtrToStringUni(repoRoot);
            var reader = new StreamReader(new FileStream(new SafeFileHandle(input, true), FileAccess.Read, 1 << 16), new UTF8Encoding(false));
            var writer = new StreamWriter(new FileStream(new SafeFileHandle(output, true), FileAccess.Write, 1 << 16), new UTF8Encoding(false)) { AutoFlush = false };
            Cuda.ShareContext();
            thread = new Thread(() =>
            {
                try { SelfPlayHub.Run(new Dictionary<string, string>(), root, reader, writer); }
                // An error ends the hub; closing both pipes makes python/hub.py's next call raise EOFError, so the trainer
                // ends with an error and its stage is run again, as when a hub process exits.
                catch (Exception e) { Console.Error.WriteLine("selfplay-hub (in process): " + e); }
                finally { try { writer.Dispose(); } catch { } try { reader.Dispose(); } catch { } }
            }) { IsBackground = true, Name = "selfplay-hub" };
            thread.Start();
            return 0;
        }
        catch (Exception e) { Console.Error.WriteLine("selfplay-hub (in process): " + e); return 1; }
    }
}
