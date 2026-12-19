using System.IO.Compression;
using System.Net.Sockets;
using System.Text;

namespace Yomi.Headless;

/// <summary>
/// The hub's listening port also answers plain HTTP GETs, so the laptop's launcher (scripts/yomi-worker-launcher.ps1,
/// docs/remote-workers.md) can fetch the worker build that matches this hub:
///   GET /build?token=T        this hub's build id (16 hex digits, as remote-workers logs it)
///   GET /worker.zip?token=T   the laptop worker zip whose yomi-worker/buildid.txt is this hub's build id
///                             (data/laptop-worker/yomi-worker-ID.zip, else yomi-worker.zip; 404 if neither matches)
///   GET /launcher.ps1?token=T the launcher: from that zip, else from scripts/ in the repo
///   GET /cuda?token=T         the id of the CUDA DLL package (the newest cuda-ID.zip; 404 if none), which a PC
///   GET /cuda.zip?token=T     with an NVIDIA GPU downloads once to play whole jobs on it (GpuHost)
///   GET /check.zip?token=T    the engine check package for this build (data/laptop-worker/yomi-check-ID.zip: the
///                             same source built against the game's own rules DLL, for the launcher's -Role check)
///   POST /report?token=T      a check report (JSON, at most 1 MB) from a launcher in -Role check: appended as one
///                             line to data/laptop-checks/reports.jsonl (YOMI_CHECKS_DIR replaces the folder); one
///                             whose "mismatches" list is not empty is also kept whole as mismatch-TIME-BUILD.json and
///                             logged loudly in the hub's log
/// A wrong or missing token gets 403, any other path 404. Each request runs on its connection's own thread (the
/// listener's), never on the play loop's, and the zip is streamed from an open handle, so a publish that replaces
/// files meanwhile changes nothing for a download under way. YOMI_LAPTOP_DIR (tests) replaces data/laptop-worker.
/// </summary>
static class HubHttp
{
    public static string Hex(byte[] id) => Convert.ToHexString(id)[..16];

    public static void Serve(TcpClient c, NetworkStream ns, string who, byte[] id, string token, string repoRoot, Action<string> log, bool post = false)
    {
        try
        {
            // the rest of the request line and the headers (the "GET " or "POST" is read); small, so byte by byte is fine
            var sb = new StringBuilder(post ? "POST" : "GET ");
            int b;
            while (sb.Length < 8192 && (b = ns.ReadByte()) >= 0)
            {
                sb.Append((char)b);
                if (sb.Length >= 4 && sb[^1] == '\n' && sb[^2] == '\r' && sb[^3] == '\n' && sb[^4] == '\r') break;
            }
            var head = sb.ToString().Split("\r\n");
            string line = head[0];   // GET /path?query HTTP/1.1
            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            string target = parts.Length > 1 ? parts[1] : "/";
            int q = target.IndexOf('?');
            string path = q >= 0 ? target[..q] : target, query = q >= 0 ? target[(q + 1)..] : "";
            string tok = null;
            foreach (var kv in query.Split('&'))
                if (kv.StartsWith("token=")) tok = Uri.UnescapeDataString(kv[6..].Replace('+', ' '));
            ns.WriteTimeout = 120_000;
            string hex = Hex(id);
            if (post ? path != "/report" : path is not ("/build" or "/worker.zip" or "/launcher.ps1" or "/cuda" or "/cuda.zip" or "/check.zip"))
            { Reply(ns, 404, "not found\n"); return; }
            if (tok == null || token == "" || !System.Security.Cryptography.CryptographicOperations.FixedTimeEquals(
                    System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(tok)),
                    System.Security.Cryptography.SHA256.HashData(Encoding.UTF8.GetBytes(token))))
            {
                log($"http {who}: {path}: wrong or missing token (403)");
                Reply(ns, 403, "forbidden\n"); return;
            }
            if (path == "/build") { Reply(ns, 200, hex + "\n"); return; }
            if (post) { Report(ns, head, who, hex, repoRoot, log); return; }
            string dir = Environment.GetEnvironmentVariable("YOMI_LAPTOP_DIR") is { Length: > 0 } d ? d : Path.Combine(repoRoot, "data", "laptop-worker");
            if (path is "/cuda" or "/cuda.zip")
            {
                var cz = Directory.Exists(dir) ? new DirectoryInfo(dir).GetFiles("cuda-*.zip").OrderByDescending(f => f.LastWriteTimeUtc).FirstOrDefault() : null;
                if (cz == null) { log($"http {who}: no CUDA package in {dir} (404)"); Reply(ns, 404, "no CUDA package\n"); return; }
                string cid = Path.GetFileNameWithoutExtension(cz.Name)[5..];
                if (path == "/cuda") { Reply(ns, 200, cid + "\n"); return; }
                using var cf = new FileStream(cz.FullName, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 1 << 16);
                var ct = DateTime.UtcNow;
                Header(ns, 200, cf.Length, "application/zip", cid);
                cf.CopyTo(ns, 1 << 16); ns.Flush();
                log($"http {who}: sent {cz.Name} ({cf.Length / 1e6:F0} MB) in {(DateTime.UtcNow - ct).TotalSeconds:F1} s");
                return;
            }
            if (path == "/check.zip")
            {
                using var cz = OpenMatching(dir, hex, out var czPath, "yomi-check");
                if (cz == null) { log($"http {who}: no engine check package in {dir} has build {hex} (404): publish_engine.py makes it"); Reply(ns, 404, $"no check package for build {hex}\n"); return; }
                var ct = DateTime.UtcNow;
                cz.Position = 0;
                Header(ns, 200, cz.Length, "application/zip", hex);
                cz.CopyTo(ns, 1 << 16); ns.Flush();
                log($"http {who}: sent {Path.GetFileName(czPath)} ({cz.Length / 1e6:F0} MB, build {hex}) in {(DateTime.UtcNow - ct).TotalSeconds:F1} s");
                return;
            }
            using var zip = OpenMatching(dir, hex, out var zipPath);
            if (path == "/launcher.ps1")
            {
                byte[] text = null;
                if (zip != null)
                    using (var a = new ZipArchive(zip, ZipArchiveMode.Read, true))
                        if (a.GetEntry("yomi-worker/launcher.ps1") is { } e) { using var s = e.Open(); var m = new MemoryStream(); s.CopyTo(m); text = m.ToArray(); }
                var repoCopy = Path.Combine(repoRoot, "scripts", "yomi-worker-launcher.ps1");
                if (text == null && File.Exists(repoCopy)) text = File.ReadAllBytes(repoCopy);
                if (text == null) { log($"http {who}: no launcher to serve (404)"); Reply(ns, 404, "no launcher\n"); return; }
                Reply(ns, 200, text, "text/plain; charset=utf-8", hex); return;
            }
            if (zip == null)
            {
                log($"http {who}: no laptop worker zip in {dir} has build {hex} (404): publish_engine.py makes it");
                Reply(ns, 404, $"no worker zip for build {hex}\n"); return;
            }
            var t0 = DateTime.UtcNow;
            zip.Position = 0;
            Header(ns, 200, zip.Length, "application/zip", hex);
            zip.CopyTo(ns, 1 << 16);
            ns.Flush();
            log($"http {who}: sent {Path.GetFileName(zipPath)} ({zip.Length / 1e6:F0} MB, build {hex}) in {(DateTime.UtcNow - t0).TotalSeconds:F1} s");
        }
        catch (Exception e) { log($"http {who}: {e.GetType().Name}: {e.Message}"); }
        finally
        {
            try { c.Client.Shutdown(SocketShutdown.Send); } catch { }
            try { c.Close(); } catch { }
        }
    }

    static readonly object reportLock = new();
    /// <summary>JSON as written by hand: a move's quotes stay as they are, not \u0027.</summary>
    static readonly System.Text.Json.JsonSerializerOptions Plain = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    static int reportsLogged;

    /// <summary>POST /report: a check report from a launcher in -Role check (scripts/yomi-worker-launcher.ps1).</summary>
    static void Report(NetworkStream ns, string[] head, string who, string hex, string repoRoot, Action<string> log)
    {
        long len = -1;
        foreach (var h in head.Skip(1))
        {
            int colon = h.IndexOf(':');
            if (colon > 0 && h[..colon].Trim().Equals("Content-Length", StringComparison.OrdinalIgnoreCase)) long.TryParse(h[(colon + 1)..].Trim(), out len);
        }
        if (len < 0 || len > 1 << 20) { log($"http {who}: /report of {len} bytes refused"); Reply(ns, 413, "a report is 1 MB at most, with Content-Length\n"); return; }
        ns.ReadTimeout = 30_000;
        var body = new byte[len]; ns.ReadExactly(body);
        System.Text.Json.Nodes.JsonObject o;
        try { o = System.Text.Json.Nodes.JsonNode.Parse(body) as System.Text.Json.Nodes.JsonObject ?? throw new FormatException("not a JSON object"); }
        catch (Exception e) { log($"http {who}: /report is not JSON: {e.Message}"); Reply(ns, 400, "not a JSON object\n"); return; }
        o["received"] = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"); o["from"] = who; o["hub_build"] = hex;
        string dir = Environment.GetEnvironmentVariable("YOMI_CHECKS_DIR") is { Length: > 0 } d ? d : Path.Combine(repoRoot, "data", "laptop-checks");
        int bad = o["mismatches"] is System.Text.Json.Nodes.JsonArray m ? m.Count : 0;
        int errors = o["errors"] is System.Text.Json.Nodes.JsonArray er ? er.Count : 0;
        string build = o["build"]?.ToString() ?? "unknown";
        if (build.Any(ch => !char.IsAsciiLetterOrDigit(ch))) build = "unknown";
        lock (reportLock)
        {
            Directory.CreateDirectory(dir);
            File.AppendAllText(Path.Combine(dir, "reports.jsonl"), o.ToJsonString(Plain) +"\n");
            if (bad > 0)
                File.WriteAllText(Path.Combine(dir, $"mismatch-{DateTime.Now:yyyyMMdd-HHmmss}-{build}.json"),
                    o.ToJsonString(new System.Text.Json.JsonSerializerOptions(Plain) { WriteIndented = true }));
        }
        string seeds = o["seeds_checked"]?.ToString() ?? "?";
        if (bad > 0)
        {
            var first = ((System.Text.Json.Nodes.JsonArray)o["mismatches"])[0];
            log($"ENGINE CHECK MISMATCH from {who}: build {build}, {bad} mismatches in {seeds} seeds; first: {first?.ToJsonString(Plain)} (see {dir})");
        }
        else if (errors > 0) log($"engine check from {who}: build {build}, {errors} checks failed to run: {o["errors"]![0]?.ToJsonString(Plain)}");
        else if (Interlocked.Increment(ref reportsLogged) <= 3) log($"engine check from {who}: build {build}, {seeds} seeds, all the same");
        Reply(ns, 200, "ok\n");
    }

    /// <summary>An open handle on the zip in dir whose PREFIX/buildid.txt says build hex, or null.</summary>
    static FileStream OpenMatching(string dir, string hex, out string path, string prefix = "yomi-worker")
    {
        foreach (var name in prefix == "yomi-worker" ? new[] { $"yomi-worker-{hex}.zip", "yomi-worker.zip" } : new[] { $"{prefix}-{hex}.zip" })
        {
            path = Path.Combine(dir, name);
            FileStream f = null;
            try
            {
                f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 1 << 16);
                using var a = new ZipArchive(f, ZipArchiveMode.Read, true);
                var e = a.GetEntry($"{prefix}/buildid.txt");
                if (e != null)
                {
                    using var r = new StreamReader(e.Open());
                    if (r.ReadToEnd().Trim().Equals(hex, StringComparison.OrdinalIgnoreCase)) return f;
                }
            }
            catch { }
            f?.Dispose();
        }
        path = null; return null;
    }

    static void Reply(Stream s, int status, string body) => Reply(s, status, Encoding.UTF8.GetBytes(body), "text/plain; charset=utf-8", null);

    static void Reply(Stream s, int status, byte[] body, string type, string build)
    {
        Header(s, status, body.Length, type, build); s.Write(body); s.Flush();
    }

    static void Header(Stream s, int status, long length, string type, string build)
    {
        string reason = status switch { 200 => "OK", 400 => "Bad Request", 403 => "Forbidden", 413 => "Payload Too Large", _ => "Not Found" };
        var h = $"HTTP/1.1 {status} {reason}\r\nContent-Type: {type}\r\nContent-Length: {length}\r\n"
                + (build != null ? $"X-Yomi-Build: {build}\r\n" : "") + "Connection: close\r\n\r\n";
        s.Write(Encoding.ASCII.GetBytes(h));
    }
}
