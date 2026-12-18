// Read-only helpers for pulling the data the rules engine needs out of the game's
// Unity serialized files. Output goes to dumps/ (git-ignored); never commit it.
using System.Text;

static class Program
{
    static int Main(string[] args)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("usage: hex <file> <offset> <len> | find <file> <ascii> | textasset <file> <needle> <out>");
            return 1;
        }
        switch (args[0])
        {
            case "hex": Hex(File.ReadAllBytes(args[1]), long.Parse(args[2]), int.Parse(args[3])); return 0;
            case "find":
                foreach (var o in FindAll(File.ReadAllBytes(args[1]), Encoding.UTF8.GetBytes(args[2]))) Console.WriteLine(o);
                return 0;
            case "textasset": return ExtractTextAsset(File.ReadAllBytes(args[1]), args[2], args[3]);
            case "charinfo": return ExtractCharacterInfos(File.ReadAllBytes(args[1]), args[2]);
            default: Console.Error.WriteLine("unknown command"); return 1;
        }
    }

    static IEnumerable<int> FindAll(byte[] data, byte[] needle)
    {
        for (int i = data.AsSpan().IndexOf(needle); i >= 0;)
        {
            yield return i;
            int next = data.AsSpan(i + 1).IndexOf(needle);
            i = next < 0 ? -1 : i + 1 + next;
        }
    }

    static void Hex(byte[] d, long off, int len)
    {
        for (long p = off; p < off + len && p < d.Length; p += 16)
        {
            var sb = new StringBuilder($"{p,10}: ");
            var asc = new StringBuilder();
            for (int i = 0; i < 16 && p + i < d.Length; i++)
            {
                byte b = d[p + i];
                sb.Append(b.ToString("x2")).Append(' ');
                asc.Append(b is >= 32 and < 127 ? (char)b : '.');
            }
            Console.WriteLine(sb.ToString().PadRight(62) + asc);
        }
    }

    // MainConfig.characterInfos: int32 count, then per element the CharacterInfo fields in
    // declaration order (Unity serialization: strings = int32 len + bytes + align 4, bools and
    // enums take 4 bytes, PPtr = int32 fileID + int64 pathID, Color = 4 floats).
    static int ExtractCharacterInfos(byte[] d, string outPath)
    {
        byte[] grave = [5, 0, 0, 0, (byte)'G', (byte)'r', (byte)'a', (byte)'v', (byte)'e', 0, 0, 0];
        foreach (int hit in FindAll(d, grave))
        {
            if (hit < 8 || BitConverter.ToInt32(d, hit - 4) != 0) continue;
            int count = BitConverter.ToInt32(d, hit - 8);
            if (count < 20 || count > 40) continue;
            try
            {
                int pos = hit - 4;
                var list = new List<Dictionary<string, object>>();
                for (int i = 0; i < count; i++) list.Add(ReadCharacterInfo(d, ref pos));
                if (!list.Select((c, i) => (int)c["yCharacter"] == i).All(x => x)) continue;
                File.WriteAllText(outPath, System.Text.Json.JsonSerializer.Serialize(list,
                    new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
                Console.WriteLine($"{count} CharacterInfo entries at {hit - 8} -> {outPath}");
                return 0;
            }
            catch (Exception) { }
        }
        Console.Error.WriteLine("CharacterInfo array not found");
        return 3;
    }

    static Dictionary<string, object> ReadCharacterInfo(byte[] d, ref int p)
    {
        int I(ref int p) { int v = BitConverter.ToInt32(d, p); p += 4; return v; }
        bool B(ref int p) { bool v = d[p] != 0; p += 4; return v; }
        string S(ref int p)
        {
            int n = I(ref p);
            if (n < 0 || n > 1000) throw new InvalidDataException("bad string");
            string s = Encoding.UTF8.GetString(d, p, n); p += (n + 3) & ~3; return s;
        }
        long PPtr(ref int p) { p += 4; long v = BitConverter.ToInt64(d, p); p += 8; return v; }
        float[] Col(ref int p) { var c = new float[4]; for (int i = 0; i < 4; i++) { c[i] = BitConverter.ToSingle(d, p); p += 4; } return c; }

        var r = new Dictionary<string, object>();
        r["yCharacter"] = I(ref p);
        r["name"] = S(ref p);
        r["namePhraseId"] = S(ref p);
        r["epithetPhraseId"] = S(ref p);
        r["category"] = I(ref p);
        r["availability"] = I(ref p);
        r["isExpansion"] = B(ref p);
        r["characterSelectOrder"] = I(ref p);
        r["innateNamePhraseId"] = S(ref p);
        r["innateDescPhraseId"] = S(ref p);
        r["difficultyStars"] = I(ref p);
        PPtr(ref p); // portrait
        r["hasExtraCard"] = B(ref p);
        r["hasExtraStrategyCard"] = B(ref p);
        r["maxLifePoints"] = I(ref p);
        r["comboPoints"] = I(ref p);
        r["normalBlocksCanFullPunish"] = B(ref p);
        r["super1HasMovie"] = B(ref p);
        r["super1MovieMustFlipX"] = B(ref p);
        r["super2HasMovie"] = B(ref p);
        r["super2MovieMustFlipX"] = B(ref p);
        PPtr(ref p); // tallPortrait
        Col(ref p); Col(ref p); // outline/fill colors (cosmetic)
        return r;
    }

    // A TextAsset is serialized as: name (int32 len, bytes, align 4), script (int32 len, bytes).
    // Walk back from the needle to a 4-aligned int32 length whose string covers the needle,
    // and check that a plausible name string ends right before it.
    static int ExtractTextAsset(byte[] d, string needle, string outPath)
    {
        int hit = d.AsSpan().IndexOf(Encoding.UTF8.GetBytes(needle));
        if (hit < 0) { Console.Error.WriteLine("needle not found"); return 2; }
        for (int p = hit - 4 - (hit % 4); p >= 0 && hit - p < 16_000_000; p -= 4)
        {
            int len = BitConverter.ToInt32(d, p);
            if (len <= hit - p - 4 || p + 4 + len > d.Length) continue;
            // name string must end (with padding) exactly at p
            for (int nameLen = 1; nameLen < 200; nameLen++)
            {
                int q = p - ((nameLen + 3) & ~3) - 4;
                if (q < 0) break;
                if (BitConverter.ToInt32(d, q) != nameLen) continue;
                string name = Encoding.UTF8.GetString(d, q + 4, nameLen);
                if (!name.All(c => c >= 32 && c < 127)) continue;
                File.WriteAllBytes(outPath, d.AsSpan(p + 4, len).ToArray());
                Console.WriteLine($"TextAsset '{name}' at {q}, {len} bytes -> {outPath}");
                return 0;
            }
        }
        Console.Error.WriteLine("no TextAsset header found");
        return 3;
    }
}
